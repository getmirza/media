"""Unified file manager using pluggable storage backends."""

import asyncio
import functools
import logging
import time
from collections.abc import AsyncGenerator
from datetime import UTC, datetime
from io import BytesIO
from pathlib import Path
from typing import BinaryIO

from fastapi import UploadFile
from fastapi_mongo_base.core.exceptions import BaseHTTPException
from fastapi_mongo_base.utils import basic
from singleton import Singleton

from server.config import Settings
from utils.tracing import get_trace_id

from .errors import StorageNotReadyError, StorageWriteError, StorageWriteFailedError
from .file_validator import FileValidator
from .models import FileMetaData, ObjectMetaData
from .schemas import (
    FileMetaDataHistory,
    FileStatus,
    PermissionEnum,
    PermissionSchema,
    StorageState,
)
from .storage_backend import StorageBackend
from .upload_spool import UploadSpool, spool_upload

# Storage writes still running in this process, by storage key. asyncio keeps
# only weak references to tasks, so this map is what keeps a background write
# alive; it also lets an upload of the same key join the running write
# instead of starting a second one.
_storage_writes: dict[str, asyncio.Task[datetime]] = {}

# Storage writes of large files that may run at once (a few part buffers each).
# One semaphore per event loop: a semaphore binds to the loop that first uses it.
_large_write_slots: tuple[asyncio.AbstractEventLoop, asyncio.Semaphore] | None = None


def _large_write_semaphore() -> asyncio.Semaphore:
    global _large_write_slots
    loop = asyncio.get_running_loop()
    if _large_write_slots is None or _large_write_slots[0] is not loop:
        _large_write_slots = (
            loop,
            asyncio.Semaphore(Settings.MAX_PARALLEL_LARGE_UPLOADS),
        )
    return _large_write_slots[1]


def _close_quietly(file_bytes: BinaryIO) -> None:
    try:
        file_bytes.close()
    except Exception:
        logging.exception("could not close an upload spool")


_LOST_WRITE_ERROR = (
    "storage object missing: the write never completed "
    "(lost on a restart, or failed before storage tracking)"
)
_LOST_DOWNLOAD_ERROR = (
    "upload/url download never completed (its task was lost, e.g. on a restart)"
)


def _forget_storage_write(key: str, task: asyncio.Task[datetime]) -> None:
    """Drop a finished write from the registry."""
    if _storage_writes.get(key) is task:
        del _storage_writes[key]
    if not task.cancelled():
        # A failure was already logged with its traceback and saved on the
        # records by _run_storage_write; this only marks it as retrieved.
        task.exception()


def _elapsed_ms(started: float) -> int:
    return int((time.monotonic() - started) * 1000)


def _age_seconds(moment: datetime | None) -> float:
    """Seconds since ``moment``; naive datetimes from MongoDB are UTC."""
    if moment is None:
        return float("inf")
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=UTC)
    return (datetime.now(UTC) - moment).total_seconds()


def _describe(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"[:500]


class FileManager(metaclass=Singleton):
    """Unified file manager that uses pluggable storage backends."""

    def __init__(self, storage_backend_name: str | None = None) -> None:
        """
        Initialize file manager with storage backend.

        Args:
            storage_backend_name: Name of storage backend to use, if None uses default
        """
        self.storage_backend_name = storage_backend_name or Settings.STORAGE_BACKEND
        self._storage_backend = None

    @property
    def storage_backend(self) -> StorageBackend:
        """Get storage backend instance."""
        if self._storage_backend is None:
            self._storage_backend = StorageBackend.create_storage_backend(
                backend_type=self.storage_backend_name
            )
        return self._storage_backend

    async def _get_filepath(
        self,
        *,
        user_id: str,
        filename: str | None = None,
        parent_id: str | None = None,
        file_filename: str | None = None,
    ) -> tuple[str, str]:
        """
        Get filepath and filename from filename or file.

        Args:
            user_id: User ID
            filename: Filename
            parent_id: Parent directory ID
            file_filename: File filename
        """
        if filename:
            filepath = filename
            if "/" in filename:
                if filename[-1] == "/":
                    raise BaseHTTPException(
                        status_code=400,
                        error_code="invalid_filename",
                        detail="Filename cannot end with a slash",
                    )
                parent_id, filename = await FileMetaData.get_path(
                    filepath=filepath,
                    user_id=user_id,
                    parent_id=parent_id,
                    create=True,
                )
            return filepath, filename

        return file_filename, file_filename

    @staticmethod
    def _upload_public_permission(raw: object) -> tuple[PermissionSchema, bool]:
        """Return the upload's public permission and whether it was explicit."""
        default = PermissionSchema(
            permission=(
                PermissionEnum.READ
                if Settings().pubilc_access_type
                else PermissionEnum.NONE
            )
        )
        if not raw:
            return default, False
        try:
            permission = PermissionSchema.model_validate_json(raw)
        except Exception as e:
            logging.warning("Invalid public_permission: %s\n%s", e, raw)
            return default, False
        return permission, permission.read

    async def process_file(
        self,
        file: UploadFile,
        *,
        user_id: str,
        workspace_id: str | None = None,
        parent_id: str | None = None,
        filename: str | None = None,
        blocking: bool = False,
        **kwargs: object,
    ) -> FileMetaData:
        """
        Process uploaded file and store in configured backend.

        Args:
            file: Uploaded file
            user_id: User ID
            workspace_id: Workspace ID, when the upload should be billed/
                visible to the whole workspace instead of just the user
            parent_id: Parent directory ID
            filename: Custom filename
            blocking: Return only once the object is durably stored (no
                record is created if the write fails). Otherwise the record
                is returned with storage_state=pending and reads answer 503
                storage_not_ready until the background write finishes.
            **kwargs: Additional parameters

        Returns:
            FileMetaData: File metadata record
        """
        # Stream to a spool: RAM stays at one chunk whatever the file size, and
        # the size limit, type, size and hash all come from that one pass.
        file_bytes = await spool_upload(
            file,
            limit_for_head=FileValidator.limit_for_head,
        )
        try:
            return await self._process_spooled(
                file_bytes,
                file_filename=file.filename,
                user_id=user_id,
                workspace_id=workspace_id,
                parent_id=parent_id,
                filename=filename,
                blocking=blocking,
                **kwargs,
            )
        finally:
            # A storage write that took the file closes it itself.
            if not file_bytes.handed_off:
                _close_quietly(file_bytes)

    async def _process_spooled(
        self,
        file_bytes: UploadSpool,
        *,
        file_filename: str | None,
        user_id: str,
        workspace_id: str | None,
        parent_id: str | None,
        filename: str | None,
        blocking: bool,
        **kwargs: object,
    ) -> FileMetaData:
        filepath, filename = await self._get_filepath(
            user_id=user_id,
            filename=filename,
            parent_id=parent_id,
            file_filename=file_filename,
        )

        file_metadata = {"file_dir": str(Path(filepath).parent) + "/"}

        mime = FileValidator.check_head_type(file_bytes.head)
        size = file_bytes.size
        FileValidator.validate_file_size(size, mime)
        filehash = file_bytes.sha256

        # Same user and content in the same directory: reuse that record, but
        # never one whose object failed or is missing.
        existing: list[FileMetaData] = await FileMetaData.list_items(
            filehash=filehash, user_id=user_id
        )
        for existed in existing:
            if existed.parent_id == parent_id:
                return await self._reuse_existing(
                    existed, file_bytes, blocking=blocking, **kwargs
                )

        # Generate storage key
        specific_dir = f"{Settings.specific_dir}/" if Settings.specific_dir else ""
        file_key = f"{Settings.project_name}/{specific_dir}{user_id}/{filehash}"

        public_permission, explicitly_public = self._upload_public_permission(
            kwargs.get("public_permission")
        )

        metadata = FileMetaData(
            user_id=user_id,
            workspace_id=workspace_id,
            meta_data=file_metadata,
            filehash=filehash,
            filename=filename,
            key=file_key,  # Keep field name for compatibility
            content_type=mime,
            size=size,
            parent_id=parent_id,
            public_permission=public_permission,
            explicitly_public=explicitly_public,
            storage_state=StorageState.pending,
        )
        write = functools.partial(
            self._start_storage_write,
            file_bytes,
            key=file_key,
            uid=metadata.uid,
            size=size,
            filehash=filehash,
            content_type=mime,
            upload_kwargs=kwargs,
        )

        if blocking:
            # Durable before visible: the record exists only once stored.
            metadata.stored_at = await self._await_storage_write(write(), uid=None)
            metadata.storage_state = StorageState.ready
            return await metadata.save()

        # Save first so the write's outcome is recorded on this record.
        await metadata.save()
        write()
        return metadata

    async def change_file(
        self,
        file_metadata: FileMetaData,
        file: UploadFile,
        blocking: bool = False,
        overwrite: bool = False,
        **kwargs: object,
    ) -> FileMetaData:
        """
        Change existing file content.

        Args:
            file_metadata: Existing file metadata
            file: New file content
            blocking: Wait until the new content is stored; on failure the
                record keeps serving the old content
            overwrite: Whether to overwrite or keep history
            **kwargs: Additional parameters

        Returns:
            FileMetaData: Updated file metadata
        """
        file_bytes = await spool_upload(
            file,
            limit_for_head=FileValidator.limit_for_head,
        )
        try:
            return await self._change_spooled(
                file_metadata,
                file_bytes,
                file_filename=file.filename,
                blocking=blocking,
                overwrite=overwrite,
            )
        finally:
            if not file_bytes.handed_off:
                _close_quietly(file_bytes)

    async def _change_spooled(
        self,
        file_metadata: FileMetaData,
        file_bytes: UploadSpool,
        *,
        file_filename: str | None,
        blocking: bool,
        overwrite: bool,
    ) -> FileMetaData:
        filehash = file_bytes.sha256
        mime = FileValidator.check_head_type(file_bytes.head)
        size = file_bytes.size
        FileValidator.validate_file_size(size, mime)
        _, filename = await self._get_filepath(
            user_id=file_metadata.user_id,
            # filename=file_metadata.filename,
            parent_id=file_metadata.parent_id,
            file_filename=file_filename,
        )

        # Check if file with this hash already exists
        existing = await FileMetaData.list_items(
            user_id=file_metadata.user_id,
            filehash=filehash,
        )
        if existing:
            for existed in existing:
                if existed.parent_id == file_metadata.parent_id:
                    return await self._reuse_existing(
                        existed, file_bytes, blocking=blocking
                    )

        # Generate new storage key
        file_key = f"{Settings().project_name}/{filehash}"
        write = functools.partial(
            self._start_storage_write,
            file_bytes,
            key=file_key,
            uid=file_metadata.uid,
            size=size,
            filehash=filehash,
            content_type=mime,
        )

        stored_at = None
        if blocking:
            stored_at = await self._await_storage_write(write(), uid=file_metadata.uid)

        # Handle old file
        if overwrite:
            await self.storage_backend.delete_file(file_metadata.key)
        else:
            file_metadata.history.append(
                FileMetaDataHistory.model_validate(file_metadata)
            )

        # Update metadata
        file_metadata.key = file_key
        file_metadata.size = size
        file_metadata.content_type = mime
        file_metadata.filehash = filehash
        file_metadata.filename = filename
        file_metadata.storage_state = (
            StorageState.ready if blocking else StorageState.pending
        )
        file_metadata.stored_at = stored_at
        file_metadata.storage_error = None

        await file_metadata.save()
        if not blocking:
            write()
        return file_metadata

    def running_storage_write(self, key: str | None) -> asyncio.Task | None:
        """Return the write of ``key`` still running in this event loop."""
        task = _storage_writes.get(key) if key else None
        if task is None or task.done():
            return None
        if task.get_loop() is not asyncio.get_running_loop():
            return None  # left over from an event loop that is gone (tests)
        return task

    def _start_storage_write(
        self,
        file_bytes: BinaryIO,
        *,
        key: str,
        uid: str,
        size: int,
        filehash: str,
        content_type: str,
        upload_kwargs: dict[str, object] | None = None,
    ) -> asyncio.Task[datetime]:
        """Start the background write of ``key``, or join the running one."""
        running = self.running_storage_write(key)
        if running is not None:
            # The running write has its own copy; this one is not needed.
            _close_quietly(file_bytes)
            return running
        file_bytes.handed_off = True  # the write closes it from here on
        task = asyncio.create_task(
            self._run_storage_write(
                file_bytes,
                key=key,
                uid=uid,
                size=size,
                filehash=filehash,
                content_type=content_type,
                upload_kwargs=upload_kwargs,
            ),
            name=f"storage-write uid={uid} key={key}",
        )
        _storage_writes[key] = task
        task.add_done_callback(functools.partial(_forget_storage_write, key))
        return task

    @staticmethod
    async def _await_storage_write(
        task: asyncio.Task[datetime], *, uid: str | None
    ) -> datetime:
        """Wait for a write; a cancelled request must not cancel the write."""
        try:
            return await asyncio.shield(task)
        except StorageWriteError as exc:
            raise StorageWriteFailedError(uid=uid) from exc

    async def _run_storage_write(
        self,
        file_bytes: BinaryIO,
        *,
        key: str,
        uid: str,
        size: int,
        filehash: str,
        content_type: str,
        upload_kwargs: dict[str, object] | None = None,
    ) -> datetime:
        """Write the object and record the outcome on every record of ``key``."""
        trace_id = get_trace_id() or "-"
        started = time.monotonic()
        logging.info(
            "storage write start uid=%s key=%s size=%d trace_id=%s",
            uid,
            key,
            size,
            trace_id,
        )
        try:
            if size > Settings.S3_MULTIPART_THRESHOLD_BYTES:
                # Large writes queue so only a few part buffers exist at once.
                async with _large_write_semaphore():
                    await self._manage_upload_to_storage(
                        file_bytes,
                        key,
                        filehash=filehash,
                        content_type=content_type,
                        size=size,
                        **(upload_kwargs or {}),
                    )
            else:
                await self._manage_upload_to_storage(
                    file_bytes,
                    key,
                    filehash=filehash,
                    content_type=content_type,
                    size=size,
                    **(upload_kwargs or {}),
                )
        except asyncio.CancelledError:
            logging.warning(
                "storage write cancelled uid=%s key=%s size=%d duration_ms=%d "
                "trace_id=%s; the record stays pending until reconciled",
                uid,
                key,
                size,
                _elapsed_ms(started),
                trace_id,
            )
            raise
        except Exception as exc:
            logging.exception(
                "storage write failed uid=%s key=%s size=%d duration_ms=%d trace_id=%s",
                uid,
                key,
                size,
                _elapsed_ms(started),
                trace_id,
            )
            try:
                await FileMetaData.mark_key_failed(key, _describe(exc))
            except Exception:
                logging.exception(
                    "could not record failed storage write uid=%s key=%s", uid, key
                )
            raise StorageWriteError(_describe(exc)) from exc
        finally:
            _close_quietly(file_bytes)

        stored_at = datetime.now(UTC)
        try:
            await FileMetaData.mark_key_stored(key, stored_at)
        except Exception:
            # The object is stored; a read settles the record from
            # ObjectMetaData later.
            logging.exception(
                "could not mark storage write ready uid=%s key=%s", uid, key
            )
        logging.info(
            "storage write finished uid=%s key=%s size=%d duration_ms=%d trace_id=%s",
            uid,
            key,
            size,
            _elapsed_ms(started),
            trace_id,
        )
        return stored_at

    async def _reuse_existing(
        self,
        existed: FileMetaData,
        file_bytes: BinaryIO,
        *,
        blocking: bool,
        **kwargs: object,
    ) -> FileMetaData:
        """Return a dedupe hit only once its object is stored (or storing)."""
        running = self.running_storage_write(existed.key)
        if running is not None:
            if not blocking:
                # Same contract as a fresh non-blocking upload: pending, and
                # reads answer 503 until the running write lands.
                return existed
            try:
                stored_at = await asyncio.wait_for(
                    asyncio.shield(running),
                    timeout=Settings.STORAGE_DEDUPE_WAIT_SECONDS,
                )
            except TimeoutError as exc:
                raise StorageNotReadyError(
                    uid=existed.uid,
                    detail="An earlier upload of this content is still being stored.",
                ) from exc
            except StorageWriteError:
                logging.warning(
                    "dedupe hit uid=%s key=%s: the running write failed; "
                    "writing the object again",
                    existed.uid,
                    existed.key,
                )
            else:
                return await self._settle_stored(existed, stored_at)

        state = await self.resolve_storage_state(existed)
        if state == StorageState.ready:
            return existed

        logging.warning(
            "dedupe hit uid=%s key=%s storage_state=%s: writing the object again",
            existed.uid,
            existed.key,
            state,
        )
        # Only the storage fields and the pending clock: a whole-document save
        # would undo a concurrent change to the record, such as a rename.
        await existed.set({
            "storage_state": StorageState.pending,
            "stored_at": None,
            "storage_error": None,
            "updated_at": datetime.now(UTC),
        })
        task = self._start_storage_write(
            file_bytes,
            key=existed.key,
            uid=existed.uid,
            size=existed.size,
            filehash=existed.filehash,
            content_type=existed.content_type,
            upload_kwargs=kwargs,
        )
        if not blocking:
            return existed
        stored_at = await self._await_storage_write(task, uid=existed.uid)
        return await self._settle_stored(existed, stored_at)

    @staticmethod
    async def _settle_stored(record: FileMetaData, stored_at: datetime) -> FileMetaData:
        """Mark ``record`` (and its key) ready after a finished write."""
        await FileMetaData.mark_key_stored(record.key, stored_at)
        record.storage_state = StorageState.ready
        record.stored_at = stored_at
        record.storage_error = None
        return record

    async def _stored_object_time(self, file: FileMetaData) -> datetime | None:
        """
        Return when ``file.key`` was stored, or None if storage lacks it.

        None means the backend definitely reported the object missing. A
        check that gets no answer (storage down or restarting, throttled,
        a Cloudflare 52x) raises StorageNotReadyError and changes nothing,
        so a transient error never marks a readable file as failed.
        """
        obj = await ObjectMetaData.get_key(file.key)
        if obj is not None:
            return obj.created_at
        try:
            exists = await self.storage_backend.file_exists(file.key)
        except Exception as exc:
            # Logged without a traceback: clients retry this every second
            # while storage is down, and failed writes report themselves.
            logging.warning(
                "storage existence check failed uid=%s key=%s: %s",
                file.uid,
                file.key,
                _describe(exc),
            )
            raise StorageNotReadyError(
                uid=file.uid, detail="Storage could not be checked. Retry shortly."
            ) from exc
        return datetime.now(UTC) if exists else None

    async def resolve_storage_state(self, file: FileMetaData) -> StorageState:
        """
        Return whether ``file``'s bytes can be served, settling stale records.

        A pending record with no write running in this process, or a record
        saved before storage tracking (ready without stored_at), is checked
        against ObjectMetaData and the backend. A stored object makes it
        ready. A missing one is a lost write -- at once for an unverified
        record, after STORAGE_PENDING_STALE_SECONDS for a pending one -- and
        makes it failed, so the next upload of that content writes it again.
        An upload/url placeholder still processing after that threshold lost
        its download task the same way.
        """
        if file.is_directory:
            return StorageState.ready
        if not file.key:
            # upload/url placeholder: the download has not produced a key yet
            if file.status != FileStatus.processing:
                return StorageState.failed
            if _age_seconds(file.updated_at) < Settings.STORAGE_PENDING_STALE_SECONDS:
                return StorageState.pending
            await self._fail_lost_placeholder(file)
            return StorageState.failed
        state = StorageState(file.storage_state)
        if state == StorageState.failed:
            return state
        if state == StorageState.ready and file.stored_at is not None:
            return state
        if self.running_storage_write(file.key) is not None:
            return StorageState.pending

        stored_at = await self._stored_object_time(file)
        if stored_at is not None:
            await self._settle_stored(file, stored_at)
            return StorageState.ready
        if (
            state == StorageState.pending
            and _age_seconds(file.updated_at) < Settings.STORAGE_PENDING_STALE_SECONDS
        ):
            return StorageState.pending

        logging.error(
            "storage write lost uid=%s key=%s storage_state=%s age_s=%.0f",
            file.uid,
            file.key,
            state,
            _age_seconds(file.updated_at),
        )
        await FileMetaData.mark_key_failed(
            file.key, _LOST_WRITE_ERROR, include_unverified=True
        )
        file.storage_state = StorageState.failed
        file.storage_error = _LOST_WRITE_ERROR
        return StorageState.failed

    @staticmethod
    async def _fail_lost_placeholder(file: FileMetaData) -> None:
        """Mark an upload/url placeholder whose download task is gone."""
        logging.error(
            "storage write lost uid=%s key=None (upload/url download) age_s=%.0f",
            file.uid,
            _age_seconds(file.updated_at),
        )
        # Only while still processing; a download that finishes after all
        # saves its result over this.
        await FileMetaData.find({
            "uid": file.uid,
            "status": FileStatus.processing.value,
        }).update({
            "$set": {
                "status": FileStatus.failed.value,
                "error": _LOST_DOWNLOAD_ERROR,
                "storage_state": StorageState.failed.value,
                "storage_error": _LOST_DOWNLOAD_ERROR,
            }
        })
        file.status = FileStatus.failed
        file.error = _LOST_DOWNLOAD_ERROR
        file.storage_state = StorageState.failed
        file.storage_error = _LOST_DOWNLOAD_ERROR

    async def ensure_readable(self, file: FileMetaData) -> None:
        """
        Raise unless ``file``'s bytes are durably stored.

        Raises:
            StorageNotReadyError: the write is still running (503).
            StorageWriteFailedError: the write failed or was lost (500).
        """
        state = await self.resolve_storage_state(file)
        if state == StorageState.pending:
            raise StorageNotReadyError(uid=file.uid)
        if state == StorageState.failed:
            raise StorageWriteFailedError(uid=file.uid)

    async def reconcile_pending_writes(self, *, limit: int = 500) -> dict[str, int]:
        """
        Settle pending records left behind by a previous process.

        Run at startup and once more after STORAGE_PENDING_STALE_SECONDS
        (see server.server.lifespan). Every pending record whose write is not
        running here is checked, whatever its age: it becomes ready when
        storage holds its object (e.g. a write the shutdown drain abandoned
        after its PUT landed). A missing object makes it failed (logged per
        record) once the record is older than STORAGE_PENDING_STALE_SECONDS,
        so dedupe writes it again instead of sharing it; younger records stay
        pending and are counted as still_pending.
        """
        counts = {state.value: 0 for state in StorageState}
        records = (
            await FileMetaData
            .find({"storage_state": StorageState.pending.value})
            .sort([("updated_at", 1)])
            .limit(limit)
            .to_list()
        )
        checked = 0
        for record in records:
            if self.running_storage_write(record.key) is not None:
                continue
            checked += 1
            try:
                state = await self.resolve_storage_state(record)
            except StorageNotReadyError:
                state = StorageState.pending
            counts[state.value] += 1
        if checked:
            logging.log(
                logging.WARNING if counts[StorageState.failed.value] else logging.INFO,
                "storage reconcile: checked=%d ready=%d failed=%d still_pending=%d",
                checked,
                counts[StorageState.ready.value],
                counts[StorageState.failed.value],
                counts[StorageState.pending.value],
            )
        if len(records) == limit:
            logging.warning(
                "storage reconcile: stopped at %d pending records; the rest "
                "are settled when read or uploaded again",
                limit,
            )
        return counts

    async def drain_storage_writes(self, wait_seconds: float) -> int:
        """
        Give running storage writes up to ``wait_seconds`` to finish.

        Returns how many were still running and got cancelled. Their records
        stay pending; the next start's reconcile marks them ready if the
        object landed, and failed once they are stale if it did not.
        """
        loop = asyncio.get_running_loop()
        running = [
            task
            for task in _storage_writes.values()
            if not task.done() and task.get_loop() is loop
        ]
        if not running:
            return 0
        logging.info(
            "shutdown: waiting up to %.1fs for %d storage writes",
            wait_seconds,
            len(running),
        )
        _, still_running = await asyncio.wait(running, timeout=wait_seconds)
        for task in still_running:
            logging.warning(
                "shutdown: abandoning %s; the next start reconciles it",
                task.get_name(),
            )
            task.cancel()
        if still_running:
            await asyncio.wait(still_running, timeout=1)
        return len(still_running)

    @basic.retry_execution(attempts=3, delay=1)
    async def _manage_upload_to_storage(
        self,
        file_bytes: BinaryIO,
        file_key: str,
        filehash: str,
        content_type: str,
        size: int,
        **kwargs: object,
    ) -> ObjectMetaData:
        """
        Manage upload to storage backend with metadata tracking.

        Args:
            file_bytes: File data
            file_key: Storage key
            filehash: File hash
            content_type: MIME type
            size: File size
            **kwargs: Additional parameters

        Returns:
            ObjectMetaData: Object metadata record
        """
        # Check if object already exists
        objects = await ObjectMetaData.find({"key": file_key}).to_list()
        if objects:
            return objects[0]

        # Upload to storage backend
        upload_result = await self.storage_backend.upload_file(
            file_bytes=file_bytes, key=file_key, content_type=content_type, **kwargs
        )

        # Verify upload
        if not await self.storage_backend.file_exists(file_key):
            raise BaseHTTPException(
                status_code=500,
                error_code="upload_failed",
                detail="Upload failed - file not found after upload",
            )

        # Create object metadata
        obj = await ObjectMetaData(
            key=file_key,
            size=size,
            object_hash=filehash,
            content_type=content_type,
            url=upload_result.get("url"),
        ).save()
        return obj

    async def download_file(self, file_metadata: FileMetaData) -> BytesIO:
        """
        Download file from storage backend.

        Args:
            file_metadata: File metadata

        Returns:
            BytesIO: File content
        """
        return await self.storage_backend.download_file(file_metadata.key)

    async def stream_file(
        self, file_metadata: FileMetaData, **kwargs: object
    ) -> AsyncGenerator[bytes]:
        """
        Stream file from storage backend.

        Args:
            file_metadata: File metadata
            **kwargs: Additional parameters (start, end, etc.)

        Yields:
            bytes: File content chunks
        """
        async for chunk in self.storage_backend.stream_file(
            file_metadata.key, **kwargs
        ):
            yield chunk

    async def delete_file(self, file_metadata: FileMetaData | str) -> bool:
        """
        Delete file from storage backend.

        Args:
            file_metadata: File metadata

        Returns:
            bool: True if deletion was successful
        """

        if isinstance(file_metadata, FileMetaData):
            key = file_metadata.key
        else:
            key = file_metadata
        return await self.storage_backend.delete_file(key)

    async def generate_presigned_url(
        self, file_metadata: FileMetaData, expires_in: int = 3600
    ) -> str | None:
        """
        Generate presigned URL for file access.

        Args:
            file_metadata: File metadata
            expires_in: URL expiration time in seconds

        Returns:
            str | None: Presigned URL or None if not supported
        """
        return await self.storage_backend.generate_presigned_url(
            file_metadata.key, expires_in=expires_in
        )


# Global file manager instance
file_manager = FileManager(storage_backend_name=Settings.STORAGE_BACKEND)
