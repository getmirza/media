"""
Storage backends answer "missing" only when the object is really missing.

Media marks a record failed when ``file_exists`` is False, so an error that
says nothing about the object (403, throttling, a 5xx or a Cloudflare 52x
while storage restarts) must raise instead of reading as "missing".
"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import pytest
from botocore.exceptions import ClientError

from apps.files.storage_backend.nextcloud_storage import NextCloudStorageBackend
from apps.files.storage_backend.s3_storage import S3StorageBackend


def client_error(code: str, status: int) -> ClientError:
    return ClientError(
        {
            "Error": {"Code": code, "Message": "simulated"},
            "ResponseMetadata": {"HTTPStatusCode": status},
        },
        "HeadObject",
    )


class FakeS3Client:
    """head_object either succeeds or raises the given error."""

    def __init__(self, error: Exception | None = None) -> None:
        self.error = error
        self.calls = 0

    async def head_object(self, **_kwargs: object) -> dict[str, object]:  # noqa: RUF029
        self.calls += 1
        if self.error is not None:
            raise self.error
        return {}


def s3_backend(client: FakeS3Client) -> S3StorageBackend:
    backend = S3StorageBackend({
        "endpoint": "https://s3.invalid",
        "access_key": "test-access",
        "secret_key": "test-secret",
        "bucket_name": "test-bucket",
    })

    @asynccontextmanager
    async def get_client() -> AsyncIterator[FakeS3Client]:  # noqa: RUF029
        yield client

    backend.get_client = get_client
    return backend


@pytest.mark.asyncio
async def test_s3_existing_object() -> None:
    assert await s3_backend(FakeS3Client()).file_exists("media/k") is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("code", "status"), [("404", 404), ("NoSuchKey", 404), ("NotFound", 404)]
)
async def test_s3_missing_object(code: str, status: int) -> None:
    backend = s3_backend(FakeS3Client(client_error(code, status)))
    assert await backend.file_exists("media/k") is False


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("code", "status"),
    [
        ("403", 403),
        ("SlowDown", 503),
        ("InternalError", 500),
        ("502", 502),
        ("520", 520),  # Cloudflare in front of rustfs
    ],
)
async def test_s3_errors_are_not_missing(code: str, status: int) -> None:
    backend = s3_backend(FakeS3Client(client_error(code, status)))
    with pytest.raises(ClientError):
        await backend.file_exists("media/k")


class _DavError(Exception):
    def __init__(self, status_code: int) -> None:
        super().__init__(f"HTTP {status_code}")
        self.status_code = status_code


def nextcloud_backend(error: Exception) -> NextCloudStorageBackend:
    class Client:
        def file_info(self, _key: str) -> None:
            raise error

    backend = object.__new__(NextCloudStorageBackend)
    backend.get_client = Client
    return backend


@pytest.mark.asyncio
async def test_nextcloud_missing_object() -> None:
    assert await nextcloud_backend(_DavError(404)).file_exists("media/k") is False


@pytest.mark.asyncio
async def test_nextcloud_errors_are_not_missing() -> None:
    with pytest.raises(_DavError):
        await nextcloud_backend(_DavError(503)).file_exists("media/k")
