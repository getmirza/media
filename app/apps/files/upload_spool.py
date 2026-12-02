"""Copy an upload to a bounded-memory spool, hashing and measuring on the way."""

import hashlib
import tempfile
from collections.abc import Callable
from typing import BinaryIO, Protocol

from fastapi_mongo_base.core.exceptions import BaseHTTPException
from starlette.concurrency import run_in_threadpool

from server.config import Settings

HEAD_BYTES = 2048


class _AsyncReader(Protocol):
    async def read(self, size: int = -1) -> bytes: ...


class UploadSpool(tempfile.SpooledTemporaryFile):
    """A spooled upload: RAM up to a small cap, then a temporary file."""

    #: Set once a storage write owns the file and closes it when done.
    handed_off: bool = False

    size: int = 0
    sha256: str = ""
    head: bytes = b""


async def spool_upload(
    source: _AsyncReader,
    *,
    limit_for_head: Callable[[bytes], int],
) -> UploadSpool:
    """
    Stream ``source`` into an ``UploadSpool``; RAM use is one chunk.

    ``limit_for_head`` gets the first bytes of the file and returns the
    maximum size for that kind of file, so an oversized upload stops as soon
    as it crosses its limit instead of after it has been stored.
    """
    spool = UploadSpool(max_size=Settings.UPLOAD_SPOOL_MEMORY_BYTES)
    digest = hashlib.sha256()
    size = 0
    limit = 0
    try:
        while chunk := await source.read(Settings.IO_CHUNK_BYTES):
            if not spool.head:
                spool.head = chunk[:HEAD_BYTES]
                limit = limit_for_head(spool.head)
            size += len(chunk)
            if limit and size > limit:
                raise BaseHTTPException(
                    status_code=413,
                    error_code="file_too_large",
                    error="file_too_large",
                    detail="File size exceeds the maximum allowed size",
                )
            await run_in_threadpool(_write, spool, digest, chunk)
        if not spool.head:  # empty upload: still a valid, empty file
            limit_for_head(b"")
        spool.seek(0)
    except BaseException:
        spool.close()
        raise
    spool.size = size
    spool.sha256 = digest.hexdigest()
    return spool


def _write(spool: BinaryIO, digest: "hashlib._Hash", chunk: bytes) -> None:
    digest.update(chunk)
    spool.write(chunk)
