import logging
import re
import tempfile
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from io import BytesIO
from pathlib import Path
from typing import Never
from urllib.parse import quote

import httpx
from anyio import Path as AsyncPath
from fastapi import APIRouter, BackgroundTasks, Body, File, Request, UploadFile
from fastapi.responses import RedirectResponse, Response, StreamingResponse
from fastapi_mongo_base.core.exceptions import BaseHTTPException
from fastapi_mongo_base.schemas import PaginatedResponse
from fastapi_mongo_base.utils import usso_routes
from usso import UserData
from usso.exceptions import PermissionDenied, USSOException
from usso.integrations.fastapi import USSOAuthentication

from server.config import Settings

from .errors import StorageNotReadyError
from .file_manager import file_manager
from .file_validator import FileValidator
from .models import FileMetaData
from .schemas import (
    FileMetaDataCreate,
    FileMetaDataSchema,
    FileMetaDataUpdate,
    FileStatus,
    MultiPartOut,
    PartUploadOut,
    PermissionEnum,
    StorageState,
    VolumeOut,
)

# Presigned storage URLs are short-lived credentials: never cache the redirect.
NO_STORE = {"Cache-Control": "no-store"}

_TRUTHY_FORM_VALUES = frozenset({"1", "true", "yes", "on"})


def form_flag(value: object) -> bool:
    """Parse a boolean multipart field the way FastAPI parses a bool query."""
    return isinstance(value, str) and value.strip().lower() in _TRUTHY_FORM_VALUES


def truncated_read(file: FileMetaData, expected_size: int) -> StorageNotReadyError:
    """Log and describe a storage read that returned fewer bytes than expected."""
    logging.warning(
        "storage read truncated uid=%s key=%s expected_size=%d",
        file.uid,
        file.key,
        expected_size,
    )
    return StorageNotReadyError(
        uid=file.uid, detail="Storage returned an incomplete file. Retry shortly."
    )


async def _buffer_stream_or_none(
    stream: AsyncIterator[bytes],
    *,
    expected_size: int,
) -> bytes | None:
    """Buffer a file stream; return None when storage yields too few bytes."""
    chunks: list[bytes] = []
    async for chunk in stream:
        chunks.append(chunk)
    body = b"".join(chunks)
    if len(body) < expected_size:
        return None
    return body


async def _guarded_stream(
    stream: AsyncIterator[bytes],
    *,
    file: FileMetaData,
    expected_size: int,
) -> AsyncIterator[bytes]:
    """
    Stream a whole file with a fixed Content-Length and bounded RAM.

    The first chunk is read before the response starts, so a missing or empty
    object still gets a proper error status. If storage ends early later, the
    connection is aborted: the client sees an incomplete body, never a short
    one that looks complete.
    """
    first = await anext(stream, None)
    if not first and expected_size:
        raise truncated_read(file, expected_size)
    return _chain_guarded(first, stream, file=file, expected_size=expected_size)


async def _chain_guarded(
    first: bytes | None,
    stream: AsyncIterator[bytes],
    *,
    file: FileMetaData,
    expected_size: int,
) -> AsyncIterator[bytes]:
    sent = 0
    if first:
        sent += len(first)
        yield first
    async for chunk in stream:
        sent += len(chunk)
        yield chunk
    if sent < expected_size:
        logging.error(
            "storage read truncated mid-stream uid=%s key=%s sent=%d expected_size=%d",
            file.uid,
            file.key,
            sent,
            expected_size,
        )
        raise OSError(f"storage read truncated: {sent} of {expected_size} bytes")


# Short on purpose: a deleted or un-shared public file must stop being served
# by the CDN within minutes, so no stale-while-revalidate either.
PUBLIC_MAX_AGE = 300


def cache_headers(file: FileMetaData) -> dict[str, str]:
    """
    Validators and caching policy for a successful file response.

    Only files explicitly made public may be kept by shared caches (CDN/edge)
    and revalidated with the ETag; the uid is stable but content can be
    replaced, so never immutable. Every upload gets public read by default
    (link sharing), so that default alone must not put user files on the CDN:
    they stay private to the browser, which revalidates with the ETag.
    """
    headers: dict[str, str] = {}
    if file.filehash:
        headers["ETag"] = f'"{file.filehash}"'
    if file.explicitly_public and file.public_permission.read:
        headers["Cache-Control"] = f"public, max-age={PUBLIC_MAX_AGE}"
    else:
        headers["Cache-Control"] = "private, no-cache"
    return headers


def etag_matches(request: Request, file: FileMetaData) -> bool:
    """Return True when If-None-Match already covers the current ETag."""
    header = request.headers.get("If-None-Match")
    if not header or not file.filehash:
        return False
    current = f'"{file.filehash}"'
    candidates = [part.strip().removeprefix("W/") for part in header.split(",")]
    return "*" in candidates or current in candidates


async def record_access(file: FileMetaData) -> None:
    """
    Save the read time alone.

    A whole-document save from a request would put back the storage state
    it loaded, over what the background storage write recorded meanwhile.
    """
    await file.set({"access_at": datetime.now()})


def is_service_request(request: Request) -> bool:
    """Return True when the already-authenticated request used an API key."""
    return bool(request.headers.get("x-api-key"))


def resolve_upload_identity(
    request: Request,
    user: UserData,
    user_id: str | None,
    workspace_id: str | None,
) -> tuple[str, str | None]:
    """
    Resolve the id/workspace an upload is attributed to.

    Service (API-key) callers -- e.g. mirza-bot uploading on behalf of a
    specific Telegram user -- may set an explicit user_id/workspace_id.
    JWT end-users can never claim a different identity this way: always
    uploaded as themselves.
    """
    if is_service_request(request):
        return user_id or user.uid, workspace_id or getattr(user, "workspace_id", None)
    return user.uid, getattr(user, "workspace_id", None)


class FilesRouter(usso_routes.AbstractTenantUSSORouter):
    model = FileMetaData
    schema = FileMetaDataSchema
    resource = "files"

    def __init__(self) -> None:
        super().__init__(
            user_dependency=USSOAuthentication(raise_exception=False),
            prefix="/f",
            tags=["files"],
        )

    def config_schemas(self, schema: type, **kwargs: object) -> None:
        super().config_schemas(
            schema,
            list_item_schema=FileMetaDataSchema,
            retrieve_response_schema=None,
        )

    def config_routes(self) -> None:
        super().config_routes(statistics_route=True)
        self.router.add_api_route(
            "/{uid}/{path:path}",
            self.retrieve_item,
            methods=["GET"],
            # response_model=FileMetaDataSignedUrl,
        )
        self.router.add_api_route(
            "/{uid}",
            self.head_item,
            methods=["HEAD"],
            response_class=Response,
            responses={
                200: {
                    "description": "File metadata headers",
                    "headers": {
                        "Content-Type": {"description": "File MIME type"},
                        "Content-Length": {"description": "File size in bytes"},
                        "Last-Modified": {"description": "Last modification date"},
                    },
                },
                404: {"description": "File not found"},
                403: {"description": "Permission denied"},
            },
        )
        self.router.add_api_route(
            "/{uid}/{path:path}",
            self.head_item,
            methods=["HEAD"],
            response_class=Response,
            status_code=200,
            summary="Get file headers",
            description="Returns file metadata in HTTP headers with no response body",
            responses={
                200: {
                    "description": "File metadata headers",
                    "headers": {
                        "Content-Type": {"description": "File MIME type"},
                        "Content-Length": {"description": "File size in bytes"},
                        "Last-Modified": {"description": "Last modification date"},
                    },
                },
                404: {"description": "File not found"},
                403: {"description": "Permission denied"},
            },
        )
        self.router.add_api_route(
            "/{uid}",
            self.change_item,
            methods=["PUT"],
            response_model=FileMetaDataSchema,
        )
        self.router.add_api_route(
            "/upload",
            self.upload_file,
            methods=["POST"],
            response_model=FileMetaDataSchema,
        )
        self.router.add_api_route(
            "/upload/base64",
            self.upload_file_base64,
            methods=["POST"],
            response_model=FileMetaDataSchema,
        )
        self.router.add_api_route(
            "/upload/url",
            self.upload_url,
            methods=["POST"],
            response_model=FileMetaDataSchema,
        )
        self.router.add_api_route(
            "/upload/multipart",
            self.start_multipart,
            methods=["POST"],
            response_model=MultiPartOut,
            include_in_schema=False,
        )
        self.router.add_api_route(
            "/upload/multipart/{upload_id:str}",
            self.upload_part,
            methods=["POST"],
            response_model=PartUploadOut,
            include_in_schema=False,
        )
        self.router.add_api_route(
            "/upload/multipart/{upload_id:str}/complete",
            self.finish_multipart,
            methods=["POST"],
            response_model=FileMetaDataSchema,
            include_in_schema=False,
        )

    async def list_items(
        self,
        request: Request,
        *,
        offset: int = 0,
        limit: int = 50,
        parent_id: str | None = None,
        filename: str | None = None,
        filehash: str | None = None,
        is_deleted: bool = False,
        is_directory: bool | None = None,
        user_id: str | None = None,
        content_type: str | None = None,
    ) -> PaginatedResponse[FileMetaDataSchema]:
        user: UserData | None = await self.get_user(request)

        params = dict(request.query_params)
        root_permission = False
        workspace_id = None
        if not user:
            raise BaseHTTPException(
                status_code=401, error="unauthorized", detail="Unauthorized"
            )
        # TODO: check if user is root
        elif await self.authorize(action="read", user=user, raise_exception=False):
            user_id = user.uid
            workspace_id = getattr(user, "workspace_id", None)
            root_permission = params.get("root_permission", False)

        params.pop("user_id", None)
        params.pop("root_permission", None)
        params.pop("offset", None)
        params.pop("limit", None)
        params.pop("is_deleted", None)
        params.pop("is_directory", None)

        return await self._list_items(
            request,
            user_id=user_id,
            workspace_id=workspace_id,
            root_permission=root_permission,
            offset=offset,
            limit=limit,
            is_deleted=is_deleted,
            is_directory=is_directory,
            **params,
        )

    async def statistics(
        self,
        request: Request,
    ) -> VolumeOut:
        user: UserData = await self.get_user(request)
        if not user:
            raise BaseHTTPException(
                status_code=401, error="unauthorized", detail="Unauthorized"
            )

        volume_data = await FileMetaData.get_volume(user.uid)
        return VolumeOut(**volume_data)

    async def get_file(
        self,
        request: Request,
        uid: str,
        user_id: str | None = None,
        **kwargs: object,
    ) -> FileMetaData:
        try:
            user: UserData = await self.get_user(request)
            root_permission = await self.authorize(
                action="read", user=user, raise_exception=False
            )
            if root_permission:
                logging.info("%s, scopes=%s", root_permission, user.scopes)
        except USSOException:
            user = None
            root_permission = False

        user_id = None
        workspace_id = None
        if user:
            user_id = user.user_id
            workspace_id = getattr(user, "workspace_id", None)

        file: FileMetaData = await FileMetaData.get_item(
            user_id=user_id,
            workspace_id=workspace_id,
            uid=uid,
            root_permission=root_permission,
            **kwargs,
        )

        if file is None:
            raise BaseHTTPException(
                status_code=404, error="file_not_found", detail="File not found"
            )

        if file.user_permission(user_id).read or await self.authorize(
            action="read",
            user=user,
            filter_data=file.model_dump(),
            raise_exception=False,
        ):
            return file

        raise BaseHTTPException(
            status_code=404, error="file_not_found", detail="File not found"
        )

    async def retrieve_item(  # noqa: ANN201
        self,
        request: Request,
        uid: str,
        signed_url: bool = False,
        details: bool = False,
    ):
        file: FileMetaData = await self.get_file(request, uid)

        if details:
            return file

        if file.is_directory:
            return await self.list_items(
                request=request,
                parent_id=file.uid,
                offset=0,
                limit=Settings.page_max_limit,
            )

        # 503 storage_not_ready while the write runs, 500 storage_write_failed
        # if it failed or was lost; never presign, stream or confirm (304) a
        # missing object.
        await file_manager.ensure_readable(file)

        if not signed_url and etag_matches(request, file):
            return Response(status_code=304, headers=cache_headers(file))

        await record_access(file)

        if signed_url:
            presigned_url = await file_manager.generate_presigned_url(file)
            return RedirectResponse(presigned_url, headers=NO_STORE)

        range_header = request.headers.get("Range")
        file_size = file.size

        if range_header:
            # Parse the Range header (e.g., "bytes=0-1023", "bytes=0-", "bytes=-1000")
            range_match = re.match(r"bytes=(\d+)-(\d*)", range_header)
            if not range_match:
                raise BaseHTTPException(
                    status_code=400,
                    error="invalid_range_header",
                    detail="Invalid Range header",
                )

            start_str, end_str = range_match.groups()

            # Handle different range formats
            if start_str and end_str:
                # bytes=0-1023
                start = int(start_str)
                end = int(end_str)
            elif start_str and not end_str:
                # bytes=1000- (from start to end of file)
                start = int(start_str)
                end = file_size - 1
            else:
                # Invalid range
                raise BaseHTTPException(
                    status_code=400,
                    error="invalid_range_header",
                    detail="Invalid Range header format",
                )

            # Validate range
            if start >= file_size or end >= file_size or start > end:
                return Response(
                    status_code=416,
                    headers={"Content-Range": f"bytes */{file_size}"},
                )

            # Ensure end doesn't exceed file size
            end = min(end, file_size - 1)

        else:
            start = None
            end = None

        stream = file_manager.stream_file(
            file,
            start=start,
            end=end,
            chunk_size=Settings.IO_CHUNK_BYTES,
        )

        # Prepare headers
        headers = {
            "Accept-Ranges": "bytes",
            "Content-Disposition": f"inline; filename*=UTF-8''{quote(file.filename)}'",
            "Content-Type": file.content_type,
            **cache_headers(file),
        }

        # Handle range requests vs full file requests
        if range_header and start is not None and end is not None:
            # Partial content response
            content_length = end - start + 1
            status_code = 206
            headers["Content-Range"] = f"bytes {start}-{end}/{file_size}"
            headers["Content-Length"] = str(content_length)
            # Buffer small ranges. Streaming a 1-byte Range with Content-Length
            # while S3 yields 0 bytes crashes Starlette mid-response and aborts
            # the client connection (RemoteProtocolError upstream).
            if content_length <= 64 * 1024:
                body = await _buffer_stream_or_none(
                    stream,
                    expected_size=content_length,
                )
                if body is None:
                    raise truncated_read(file, content_length)
                return Response(
                    content=body,
                    status_code=status_code,
                    headers=headers,
                )
        else:
            # Full file response, streamed: RAM stays at one chunk whatever the
            # file size. The first chunk is checked before the response starts.
            status_code = 200
            headers["Content-Length"] = str(file_size)
            if file_size <= Settings.SMALL_BODY_BUFFER_BYTES:
                # Small: buffer, so a truncated read becomes a retryable 503.
                body = await _buffer_stream_or_none(stream, expected_size=file_size)
                if body is None:
                    raise truncated_read(file, file_size)
                return Response(content=body, status_code=status_code, headers=headers)
            stream = await _guarded_stream(
                stream,
                file=file,
                expected_size=file_size,
            )

        return StreamingResponse(
            stream,
            status_code=status_code,
            headers=headers,
        )

    async def head_item(
        self,
        request: Request,
        uid: str,
        details: bool = False,
        signed_url: bool = False,
    ) -> Response:
        file: FileMetaData = await self.get_file(request, uid)
        # A HEAD 200 tells callers the file is readable, so it must answer
        # like GET while the object is not stored yet.
        await file_manager.ensure_readable(file)
        headers = {
            "Content-Disposition": f"inline; filename*=UTF-8''{quote(file.filename)}'",
            "Content-Length": str(file.size),
            "Content-Type": file.content_type,
            "Accept-Ranges": "bytes",
            **cache_headers(file),
        }
        if details:
            headers.update({
                "Last-Modified": file.updated_at.strftime("%a, %d %b %Y %H:%M:%S GMT"),
                "ETag": f'"{file.filehash}"',
            })
        return Response(headers=headers)

    async def create_item(
        self,
        request: Request,
        data: FileMetaDataCreate,
    ) -> FileMetaData:
        user: UserData = await self.get_user(request)
        item = FileMetaData(
            user_id=user.uid,
            workspace_id=data.workspace_id or user.workspace_id,
            access_at=datetime.now(),
            **data.model_dump(
                exclude_none=True, exclude_unset=True, exclude={"workspace_id"}
            ),
        )
        await item.save()
        return item

    async def change_item(
        self,
        request: Request,
        uid: str,
        blocking: bool = False,
        file: UploadFile = File(...),  # noqa: B008
        overwrite: bool = False,
    ) -> FileMetaData:
        user: UserData = await self.get_user(request)
        item: FileMetaData = await self.get_file(request, uid)
        # Accept ``blocking`` as a multipart field as well as a query param.
        blocking = blocking or form_flag((await request.form()).get("blocking"))

        # Service (API-key) callers -- e.g. mirza-bot -- are trusted
        # backend services acting on behalf of end users. A file they
        # just uploaded on behalf of a Telegram user is attributed to
        # that user, not the shared key, so the normal per-file
        # permission check would otherwise lock the key out of files it
        # legitimately administers.
        if not is_service_request(request) and (
            not item.user_permission(user.uid).write
            or not await self.authorize(
                action="update",
                user=user,
                filter_data=item.model_dump(),
                raise_exception=False,
            )
        ):
            raise PermissionDenied(
                detail="You don't have permission to update this file",
            )

        if item.is_deleted:
            raise BaseHTTPException(
                status_code=400,
                error="file_deleted",
                detail="File is deleted",
            )

        meta_data = await file_manager.change_file(
            file=file, file_metadata=item, blocking=blocking, overwrite=overwrite
        )
        return meta_data

    async def update_item(
        self,
        request: Request,
        uid: str,
        update: FileMetaDataUpdate,
        is_deleted: bool = False,
    ) -> FileMetaData:
        user: UserData = await self.get_user(request)
        item: FileMetaData = await self.get_file(request, uid, is_deleted=is_deleted)

        # See change_item: service (API-key) callers -- e.g. mirza-bot
        # setting public_permission right after uploading on behalf of a
        # Telegram user -- must be able to manage files attributed to
        # someone other than the shared key itself.
        if not is_service_request(request) and (
            (
                item.user_permission(user.uid).permission
                < (
                    PermissionEnum.MANAGE
                    if update.need_manage_permissions
                    else PermissionEnum.WRITE
                )
            )
            or (
                not await self.authorize(
                    action=("manage" if update.need_manage_permissions else "update"),
                    user=user,
                    filter_data=item.model_dump(),
                    raise_exception=False,
                )
            )
        ):
            raise PermissionDenied(
                detail="You don't have permission to update this file",
            )

        if update.is_deleted is not None:
            if item.is_deleted and not update.is_deleted:
                await item.restore(user.uid)
            elif not item.is_deleted and update.is_deleted:
                await item.delete(user.uid)
        # Save only what this PATCH changes: a whole-document save would put
        # back the storage_state loaded above over the outcome the background
        # storage write recorded meanwhile (e.g. a PATCH right after a
        # non-blocking upload).
        changes: dict[str, object] = {}
        if update.filename:
            item.filename = update.filename
            changes["filename"] = item.filename
        if update.parent_id:
            existing: list[FileMetaData] = await FileMetaData.list_items(
                user_id=user.uid,
                uid=update.parent_id,
            )
            if not existing or not existing[0].is_directory:
                raise BaseHTTPException(
                    status_code=404,
                    error="parent_not_found",
                    detail="Parent directory not found",
                )
            item.parent_id = update.parent_id
            changes["parent_id"] = item.parent_id
        if update.public_permission:
            item.public_permission.permission = update.public_permission.permission
            item.public_permission.updated_at = datetime.now()
            item.explicitly_public = item.public_permission.read
            changes["public_permission"] = item.public_permission
            changes["explicitly_public"] = item.explicitly_public
        for permission in update.permissions:
            await item.set_permission(permission)
            changes["permissions"] = item.permissions

        await item.set({**changes, "updated_at": datetime.now(UTC)})
        return item

    async def delete_item(
        self, request: Request, uid: str, is_deleted: bool = False
    ) -> FileMetaData:
        user: UserData = await self.get_user(request)
        file: FileMetaData = await self.get_file(request, uid, is_deleted=is_deleted)

        # See change_item: service (API-key) callers must be able to
        # manage files attributed to someone other than the shared key.
        if not is_service_request(request) and (
            not file.user_permission(user.uid).delete
            or not await self.authorize(
                action="delete",
                user=user,
                filter_data=file.model_dump(),
                raise_exception=False,
            )
        ):
            raise PermissionDenied(
                detail="You don't have permission to delete this file",
            )

        await file.delete(user_id=user.uid)
        return file

    async def upload_file(
        self,
        request: Request,
        user_id: str | None = Body(default=None),
        workspace_id: str | None = Body(default=None),
        blocking: bool = False,
        file: UploadFile = File(..., description="The file to upload"),  # noqa: B008
        parent_id: str | None = Body(default=None),
        filename: str | None = Body(default=None),
    ) -> FileMetaDataSchema:
        user: UserData | None = await self.get_user(request)

        if user is None:
            raise USSOException(status_code=401, error="unauthorized")

        upload_user_id, upload_workspace_id = resolve_upload_identity(
            request, user, user_id, workspace_id
        )

        form_data = dict(await request.form())
        form_data.pop("user_id", None)
        form_data.pop("workspace_id", None)
        form_data.pop("parent_id", None)
        form_data.pop("filename", None)
        # ``blocking`` may come as a query param or as a multipart field
        # (mirza-bot sends the latter); either one waits for the write.
        blocking = blocking or form_flag(form_data.pop("blocking", None))
        file = form_data.pop("file", file)

        file_metadata = await file_manager.process_file(
            file=file,
            user_id=upload_user_id,
            workspace_id=upload_workspace_id,
            blocking=blocking,
            parent_id=parent_id,
            filename=filename,
            **form_data,
        )

        return file_metadata

    async def upload_file_base64(
        self,
        request: Request,
        # user: UserData = Depends(jwt_access_security),
        #
        user_id: str | None = Body(default=None),
        blocking: bool = False,
        file: str = Body(default=None),
        parent_id: str | None = Body(default=None),
        filename: str | None = Body(default=None),
        mime_type: str | None = Body(default=None),
    ) -> FileMetaDataSchema:
        import base64
        from io import BytesIO

        if mime_type is None and not file.startswith("data:"):
            raise BaseHTTPException(
                status_code=400,
                error="mime_type_required",
                detail="Mime type is required",
            )
        if mime_type is None:
            mime_type = file.split(";")[0].split(":")[1]
            file = file.split(";")[1]
        if len(file) > Settings.MAX_UPLOAD_BASE64_MIB * 1024 * 1024 * 4 // 3 + 4:
            raise BaseHTTPException(
                status_code=413,
                error_code="file_too_large",
                error="file_too_large",
                detail=(
                    f"base64 uploads are limited to {Settings.MAX_UPLOAD_BASE64_MIB} "
                    "MiB; use the multipart /upload route"
                ),
            )
        file_bytes = BytesIO(base64.b64decode(file))
        uploading_file = UploadFile(file=file_bytes, filename=filename or "file")
        return await self.upload_file(
            request,
            user_id=user_id,
            workspace_id=None,
            blocking=blocking,
            file=uploading_file,
            parent_id=parent_id,
            filename=filename,
        )

    async def _download_to_temp_file(
        self,
        url: str,
        filename: str,
        max_memory_size: int = 16 * 1024 * 1024,  # 16MB
    ) -> tuple[UploadFile, bool]:
        """Download URL to temp file if large, otherwise keep in memory"""
        use_temp_file = False
        # Stop a download early once it passes the largest allowed upload.
        largest_upload = max(
            FileValidator.max_size_for(kind)
            for kind in ("video/", "audio/", "image/", "")
        )

        async with (
            httpx.AsyncClient() as client,
            client.stream("GET", url, follow_redirects=True) as response,
        ):
            response.raise_for_status()

            # Check content length to decide if we need temp file
            content_length = response.headers.get("content-length")
            if content_length and int(content_length) > max_memory_size:
                use_temp_file = True

            async def fill_temp_file(
                response: httpx.Response, initial_data: bytes | None = None
            ) -> UploadFile:
                with tempfile.NamedTemporaryFile(delete=False) as temp_file:
                    temp_file_path = temp_file.name
                    if initial_data:
                        temp_file.write(initial_data)
                    written = len(initial_data or b"")
                    async for chunk in response.aiter_bytes(
                        chunk_size=Settings.IO_CHUNK_BYTES,
                    ):
                        written += len(chunk)
                        if written > largest_upload:
                            Path(temp_file_path).unlink(missing_ok=True)
                            raise BaseHTTPException(
                                status_code=413,
                                error_code="file_too_large",
                                error="file_too_large",
                                detail="File size exceeds the maximum allowed size",
                            )
                        temp_file.write(chunk)

                # Create UploadFile from temp file
                return UploadFile(
                    file=open(temp_file_path, "rb"),  # noqa ASYNC230
                    filename=filename,
                )

            if use_temp_file:
                # Use temporary file for large downloads
                upload_file = await fill_temp_file(response)
            else:
                # Keep in memory for small files
                file_data = b""
                total_size = 0
                async for chunk in response.aiter_bytes(chunk_size=8192):
                    file_data += chunk
                    total_size += len(chunk)
                    # Switch to temp file if it grows too large
                    if total_size > max_memory_size:
                        use_temp_file = True
                        upload_file = await fill_temp_file(response, file_data)
                        break
                else:
                    # File was small enough for memory
                    upload_file = UploadFile(file=BytesIO(file_data), filename=filename)

        return upload_file, use_temp_file

    async def _cleanup_temp_file(
        self, upload_file: UploadFile, temp_file_used: bool
    ) -> None:
        """Clean up temporary file if it was used"""
        if not temp_file_used or not hasattr(upload_file.file, "name"):
            # no temp file or no name, upload_file created from BytesIO in memory
            return

        try:
            upload_file.file.close()
            AsyncPath(upload_file.file.name).unlink(missing_ok=True)
        except Exception as e:
            logging.warning("Failed to cleanup temp file: %s", e)

    async def _background_upload_task(
        self,
        url: str,
        user_id: str | None,
        parent_id: str | None,
        filename: str | None,
        file_metadata: FileMetaData,
    ) -> None:
        """Background task to complete file upload processing"""
        try:
            upload_file, temp_file_used = await self._download_to_temp_file(
                url, filename or url.split("/")[-1]
            )

            # Process the file
            completed_metadata = await file_manager.process_file(
                file=upload_file,
                user_id=user_id,
                blocking=True,  # Background processing is always blocking
                parent_id=parent_id,
                filename=filename,
            )

            # Update the original metadata with completed info
            file_metadata.key = completed_metadata.key
            # file_metadata.filename = completed_metadata.filename
            file_metadata.filehash = completed_metadata.filehash
            file_metadata.size = completed_metadata.size
            file_metadata.content_type = completed_metadata.content_type
            file_metadata.status = FileStatus.completed
            file_metadata.storage_state = completed_metadata.storage_state
            file_metadata.stored_at = completed_metadata.stored_at
            await file_metadata.save()

            completed_metadata.is_deleted = True
            await completed_metadata.delete(user_id=completed_metadata.user_id)

        except Exception as e:
            logging.exception("Background upload failed")
            file_metadata.status = FileStatus.failed
            file_metadata.error = str(e)
            file_metadata.storage_state = StorageState.failed
            file_metadata.storage_error = f"{type(e).__name__}: {e}"[:500]
            await file_metadata.save()
        finally:
            await self._cleanup_temp_file(upload_file, temp_file_used)

    async def upload_url(
        self,
        request: Request,
        background_task: BackgroundTasks,
        url: str = Body(),
        user_id: str | None = Body(default=None),
        blocking: bool = False,
        parent_id: str | None = Body(default=None),
        filename: str | None = Body(default=None),
    ) -> FileMetaDataSchema:
        user: UserData = await self.get_user(request)

        if user is None:
            raise USSOException(status_code=401, error="unauthorized")

        if not user_id:
            user_id = user.uid

        final_filename = filename or url.split("/")[-1]

        if blocking:
            # Blocking mode: download and process completely
            upload_file, temp_file_used = await self._download_to_temp_file(
                url, final_filename
            )

            logging.info("uploading file: %s", upload_file.size)

            try:
                result = await self.upload_file(
                    request=request,
                    user_id=user_id,
                    workspace_id=None,
                    blocking=True,
                    file=upload_file,
                    parent_id=parent_id,
                    filename=filename,
                )
                return result
            finally:
                await self._cleanup_temp_file(upload_file, temp_file_used)
        else:
            # Non-blocking mode: create placeholder and process in background
            # Create initial file metadata
            file_metadata = FileMetaData(
                user_id=user_id,
                filename=final_filename,
                parent_id=parent_id,
                # size=0,
                content_type="application/octet-stream",
                status="processing",
                storage_state=StorageState.pending,
                # access_at=datetime.now(),
            )
            await file_metadata.save()

            # Start background task
            background_task.add_task(
                self._background_upload_task,
                url,
                user_id,
                parent_id,
                filename,
                file_metadata,
            )
            return FileMetaDataSchema.model_validate(file_metadata)

    async def start_multipart(
        self,
        request: Request,
        parent_id: str | None = Body(default=None),
        filename: str | None = Body(default=None),
        filehash: str = Body(),
    ) -> Never:
        user: UserData = await self.get_user(request)
        if user is None:
            raise USSOException(status_code=401, error="unauthorized")

        raise NotImplementedError("Multipart upload is not implemented yet")

    async def upload_part(
        self,
        request: Request,
        upload_id: str,
        part: UploadFile = File(..., description="The part to upload"),  # noqa: B008
        part_number: int = Body(),
        blocking: bool = False,
    ) -> Never:
        user: UserData = await self.get_user(request)
        if user is None:
            raise USSOException(status_code=401, error="unauthorized")

        raise NotImplementedError("Multipart upload is not implemented yet")

    async def finish_multipart(
        self,
        request: Request,
        upload_id: str,
    ) -> Never:
        user: UserData = await self.get_user(request)
        if user is None:
            raise USSOException(status_code=401, error="unauthorized")

        raise NotImplementedError("Multipart upload is not implemented yet")


router = FilesRouter().router
download_router = APIRouter(prefix="/d", tags=["files"])


@download_router.get(
    "/{uid:uuid}/{path:path}",
    include_in_schema=False,
    response_class=RedirectResponse | StreamingResponse,
)
@download_router.get(
    "/{uid:uuid}",
    include_in_schema=False,
    response_class=RedirectResponse | StreamingResponse,
)
async def download_file_endpoint(
    request: Request,
    uid: str,
    signed_url: bool = False,
) -> object:  # -> StreamingResponse | RedirectResponse:
    file = await FilesRouter().get_file(request, uid)

    if file.is_directory:
        raise BaseHTTPException(
            status_code=400,
            error="directory_is_not_downloadable",
            detail="Directory is not downloadable",
        )

    await file_manager.ensure_readable(file)

    await record_access(file)

    if signed_url:
        presigned_url = await file_manager.generate_presigned_url(file)

        return RedirectResponse(presigned_url, headers=NO_STORE)

    stream = file_manager.stream_file(file, chunk_size=Settings.IO_CHUNK_BYTES)
    headers = {
        "Content-Disposition": f"attachment; filename*=UTF-8''{quote(file.filename)}",
        "Content-Length": str(file.size),
        **cache_headers(file),
    }
    if file.size <= Settings.SMALL_BODY_BUFFER_BYTES:
        # Small: buffer, so a truncated read becomes a retryable 503.
        body = await _buffer_stream_or_none(stream, expected_size=file.size)
        if body is None:
            raise truncated_read(file, file.size)
        return Response(content=body, media_type=file.content_type, headers=headers)

    stream = await _guarded_stream(stream, file=file, expected_size=file.size)
    return StreamingResponse(stream, media_type=file.content_type, headers=headers)
