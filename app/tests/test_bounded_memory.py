"""
Memory policy: a request holds a few chunks in RAM, whatever the file size.

The tests drive the real app over raw ASGI so neither the test client nor
httpx buffers the body, and measure the Python heap peak with tracemalloc.
On the old code both tests fail: an upload read the whole file with
``file.read()`` (twice more with ``getvalue()``), and a GET without Range
joined the whole body before answering.
"""

import asyncio
import os
import tracemalloc
from collections.abc import AsyncIterator
from pathlib import Path
from unittest.mock import patch

import pytest

from apps.files.file_manager import file_manager
from apps.files.file_validator import FileValidator
from apps.files.models import FileMetaData
from apps.files.storage_backend.local_storage import LocalStorageBackend
from server.config import Settings
from server.server import app as fastapi_app

MIB = 1024 * 1024
BIG = 192 * MIB  # far above the per-request RAM bound
RAM_BOUND = 48 * MIB  # the policy: a request never holds more than this
BOUNDARY = b"----bounded-memory"
BASE = Settings.base_path


def _multipart_receive(size: int):
    """An ASGI ``receive`` that makes a multipart body of ``size`` bytes."""
    head = (
        b"--" + BOUNDARY + b"\r\n"
        b'Content-Disposition: form-data; name="file"; filename="big.bin"\r\n'
        b"Content-Type: application/octet-stream\r\n\r\n"
    )
    tail = b"\r\n--" + BOUNDARY + b"--\r\n"
    chunk = os.urandom(MIB)

    async def parts() -> AsyncIterator[bytes]:
        yield head
        left = size
        while left > 0:
            yield chunk[: min(MIB, left)]
            left -= MIB
        yield tail

    it = parts()
    total = len(head) + size + len(tail)

    done = False

    async def receive() -> dict:
        nonlocal done
        if done:
            await asyncio.Event().wait()  # the client stays connected
        async for part in it:
            return {"type": "http.request", "body": part, "more_body": True}
        done = True
        return {"type": "http.request", "body": b"", "more_body": False}

    return receive, total


async def _asgi(
    method: str, path: str, *, receive=None, headers=(), on_body=None
) -> tuple[int, int]:
    """Call the app; return (status, response bytes). The body is discarded."""
    seen = {"status": 0, "bytes": 0}

    sent_request = False

    async def default_receive() -> dict:
        nonlocal sent_request
        if sent_request:
            await asyncio.Event().wait()  # the client stays connected
        sent_request = True
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message: dict) -> None:
        if message["type"] == "http.response.start":
            seen["status"] = message["status"]
        elif message["type"] == "http.response.body":
            seen["bytes"] += len(message.get("body", b""))
            if on_body:
                on_body()

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method,
        "scheme": "https",
        "path": f"{BASE}{path}",
        "raw_path": f"{BASE}{path}".encode(),
        "query_string": b"blocking=true",
        "headers": [
            (b"host", f"{Settings.root_url}".encode()),
            (b"x-api-key", os.environ["API_KEY"].encode()),
            *headers,
        ],
        "client": ("127.0.0.1", 1),
        "server": ("test", 443),
    }
    await fastapi_app(scope, receive or default_receive, send)
    return seen["status"], seen["bytes"]


@pytest.fixture
def local_storage(tmp_path: Path):
    backend = LocalStorageBackend({"base_path": str(tmp_path), "create_dirs": True})
    with patch.object(file_manager, "_storage_backend", backend):
        yield backend


@pytest.mark.asyncio
async def test_big_upload_and_plain_get_stay_under_the_ram_bound(
    local_storage: LocalStorageBackend,
) -> None:
    receive, total = _multipart_receive(BIG)
    headers = [
        (b"content-type", b"multipart/form-data; boundary=" + BOUNDARY),
        (b"content-length", str(total).encode()),
    ]

    tracemalloc.start()
    try:
        status, _ = await _asgi(
            "POST", "/f/upload", receive=receive, headers=headers
        )
        _, upload_peak = tracemalloc.get_traced_memory()
        assert status == 200

        stored = await FileMetaData.find_one({"filename": "big.bin"})
        assert stored is not None
        assert stored.size == BIG

        tracemalloc.reset_peak()
        status, sent = await _asgi("GET", f"/f/{stored.uid}")
        _, get_peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert status == 200
    assert sent == BIG
    assert upload_peak < RAM_BOUND, f"upload held {upload_peak / MIB:.0f} MiB"
    assert get_peak < RAM_BOUND, f"GET held {get_peak / MIB:.0f} MiB"
    await FileMetaData.find({"filename": "big.bin"}).delete()


@pytest.mark.asyncio
async def test_plain_get_streams_before_storage_finishes(
    local_storage: LocalStorageBackend,
) -> None:
    """The first bytes leave before the last chunk is read from storage."""
    size = 12 * MIB
    stored = await FileMetaData(
        user_id="test-user-1",
        filename="s.bin",
        filehash="h",
        key="media/s",
        content_type="application/octet-stream",
        size=size,
    ).save()
    events: list[str] = []

    async def stream_file(_file: object, **_kwargs: object) -> AsyncIterator[bytes]:
        for i in range(3):
            events.append(f"read{i}")
            yield b"x" * (4 * MIB)

    async def ready(_file: object) -> None:
        return None

    with (
        patch.object(file_manager, "stream_file", stream_file),
        patch.object(file_manager, "ensure_readable", ready),
    ):
        status, sent = await _asgi(
            "GET", f"/f/{stored.uid}", on_body=lambda: events.append("sent")
        )

    assert (status, sent) == (200, size)
    # Buffered code reads everything first and sends once at the end.
    assert events.index("sent") < events.index("read2"), events
    await FileMetaData.find({"uid": stored.uid}).delete()


def test_size_limit_depends_on_the_kind_of_file() -> None:
    assert FileValidator.max_size_for("video/mp4") == 2048 * MIB
    assert FileValidator.max_size_for("audio/mpeg") == 1024 * MIB
    assert FileValidator.max_size_for("image/png") == 100 * MIB
    assert FileValidator.max_size_for("application/pdf") == 2048 * MIB


@pytest.mark.asyncio
async def test_oversized_upload_is_refused_while_streaming(
    local_storage: LocalStorageBackend,
) -> None:
    receive, total = _multipart_receive(3 * MIB)
    headers = [
        (b"content-type", b"multipart/form-data; boundary=" + BOUNDARY),
        (b"content-length", str(total).encode()),
    ]
    with patch.object(Settings, "MAX_UPLOAD_OTHER_MIB", 1):
        status, _ = await _asgi("POST", "/f/upload", receive=receive, headers=headers)
    assert status == 413


@pytest.mark.asyncio
async def test_only_a_few_large_writes_run_at_once() -> None:
    """Large storage writes queue; each holds a part buffer while it runs."""
    running = 0
    peak = 0

    async def slow_upload(*_args: object, **_kwargs: object) -> dict:
        nonlocal running, peak
        running += 1
        peak = max(peak, running)
        await asyncio.sleep(0.05)
        running -= 1
        return {"url": None}

    async def always_exists(_key: str) -> bool:
        return True

    backend = type(
        "B",
        (),
        {"upload_file": staticmethod(slow_upload), "file_exists": staticmethod(always_exists)},
    )()
    size = Settings.S3_MULTIPART_THRESHOLD_BYTES + 1
    with (
        patch.object(file_manager, "_storage_backend", backend),
        patch.object(Settings, "MAX_PARALLEL_LARGE_UPLOADS", 2),
        patch("apps.files.file_manager._large_write_slots", None),
    ):
        from io import BytesIO

        await asyncio.gather(*[
            file_manager._run_storage_write(
                BytesIO(b"x"),
                key=f"media/limit-{i}",
                uid=f"u{i}",
                size=size,
                filehash=f"h{i}",
                content_type="video/mp4",
            )
            for i in range(5)
        ])
    assert peak == 2


@pytest.mark.asyncio
async def test_the_spool_is_closed_when_the_upload_is_a_duplicate_or_fails(
    local_storage: LocalStorageBackend,
) -> None:
    from io import BytesIO

    from fastapi import UploadFile

    from apps.files.upload_spool import UploadSpool

    closed: list[UploadSpool] = []
    original_close = UploadSpool.close

    def tracking_close(self: UploadSpool) -> None:
        closed.append(self)
        original_close(self)

    upload = UploadFile(file=BytesIO(b"spool me " * 10), filename="d.txt")
    with patch.object(UploadSpool, "close", tracking_close):
        first = await file_manager.process_file(
            upload, user_id="spool-user", blocking=True
        )
        upload2 = UploadFile(file=BytesIO(b"spool me " * 10), filename="d.txt")
        again = await file_manager.process_file(
            upload2, user_id="spool-user", blocking=True
        )
    assert again.uid == first.uid  # a duplicate reuses the record
    assert len({id(spool) for spool in closed}) == 2  # each spool closed


@pytest.mark.asyncio
async def test_streamed_get_reports_a_truncated_object() -> None:
    from apps.files.errors import StorageNotReadyError
    from apps.files.routes import _guarded_stream

    file = FileMetaData.model_construct(uid="u", filename="t", key="k", size=10)

    async def empty() -> AsyncIterator[bytes]:
        if False:
            yield b""

    with pytest.raises(StorageNotReadyError):  # nothing at all: a clean 503
        await _guarded_stream(empty(), file=file, expected_size=10)

    async def short() -> AsyncIterator[bytes]:
        yield b"12345"

    body = await _guarded_stream(short(), file=file, expected_size=10)
    with pytest.raises(OSError, match="truncated"):  # mid-stream: abort
        [chunk async for chunk in body]


class _FakeMultipartS3:
    def __init__(self) -> None:
        self.parts: list[int] = []
        self.completed = False
        self.aborted = False
        self.put_whole = False

    async def create_multipart_upload(self, **_k: object) -> dict:
        return {"UploadId": "u"}

    async def upload_part(self, *, Body: bytes, PartNumber: int, **_k: object) -> dict:  # noqa: N803
        self.parts.append(len(Body))
        return {"ETag": f"e{PartNumber}"}

    async def complete_multipart_upload(self, **_k: object) -> None:
        self.completed = True

    async def abort_multipart_upload(self, **_k: object) -> None:
        self.aborted = True

    async def upload_fileobj(self, *_a: object, **_k: object) -> None:
        self.put_whole = True


@pytest.mark.asyncio
async def test_s3_sends_everything_above_one_part_as_multipart() -> None:
    from contextlib import asynccontextmanager
    from io import BytesIO

    from tests.test_storage_backends import s3_backend

    client = _FakeMultipartS3()
    backend = s3_backend(client)

    @asynccontextmanager
    async def get_client() -> AsyncIterator[_FakeMultipartS3]:
        yield client

    backend.get_client = get_client
    size = Settings.S3_PART_BYTES * 2 + 5
    await backend.upload_file(BytesIO(b"\0" * size), "k", content_type="video/mp4")
    assert client.completed
    assert not client.put_whole
    assert max(client.parts) <= Settings.S3_PART_BYTES  # one part in RAM
    assert sum(client.parts) == size
