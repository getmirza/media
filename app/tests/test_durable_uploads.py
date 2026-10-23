"""
Durable-before-visible uploads (the read-after-write 404 race).

Media used to save the metadata and answer 200 while the storage write was
still running in an unreferenced background task, and it dropped the
``blocking`` multipart field. A caller that read the file right away got a
storage 404 (MIRZA-BOT-D/E/F/G/H, AI-TOOLKIT-B). These tests drive the real
routes over a local backend whose writes can be held back or made to fail.
"""

import asyncio
import base64
import logging
import uuid
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from io import BytesIO
from unittest.mock import AsyncMock, patch

import httpx
import pytest
import sentry_sdk
from sentry_sdk.integrations.fastapi import FastApiIntegration
from sentry_sdk.integrations.logging import LoggingIntegration
from sentry_sdk.integrations.starlette import StarletteIntegration
from sentry_sdk.transport import Transport
from starlette.applications import Starlette
from starlette.responses import PlainTextResponse
from starlette.routing import Route
from starlette.testclient import TestClient

from apps.files.errors import StorageNotReadyError
from apps.files.file_manager import file_manager
from apps.files.file_validator import FileHashCalculator
from apps.files.models import FileMetaData, ObjectMetaData
from apps.files.routes import FilesRouter, form_flag
from apps.files.schemas import FileStatus, StorageState
from server.config import Settings
from tests.conftest import TEST_USER_ID
from tests.test_storage_backends import FakeS3Client, client_error, s3_backend
from utils.error_cache import install_error_no_store


class GatedStorage:
    """The real local backend, but uploads wait for a gate and can fail."""

    def __init__(self, inner: object) -> None:
        self.inner = inner
        self.gate = asyncio.Event()
        self.failures = 0
        self.uploads = 0

    async def upload_file(
        self, file_bytes: BytesIO, key: str, **kwargs: object
    ) -> dict[str, object]:
        self.uploads += 1
        await self.gate.wait()
        if self.failures:
            self.failures -= 1
            raise OSError("simulated storage outage")
        return await self.inner.upload_file(file_bytes, key, **kwargs)

    def __getattr__(self, name: str) -> object:
        return getattr(self.inner, name)


@pytest.fixture
def storage() -> Iterator[GatedStorage]:
    gated = GatedStorage(file_manager.storage_backend)
    with patch.object(file_manager, "_storage_backend", gated):
        yield gated


def unique_content(label: str) -> bytes:
    return f"{label} {uuid.uuid4()}".encode()


def storage_key(content: bytes) -> str:
    filehash = FileHashCalculator.calculate_file_hash_from_bytes(BytesIO(content))
    return f"{Settings.project_name}/{TEST_USER_ID}/{filehash}"


async def upload(
    client: httpx.AsyncClient,
    content: bytes,
    *,
    params: dict | None = None,
    data: dict | None = None,
) -> httpx.Response:
    return await client.post(
        "/f/upload",
        files={"file": ("f.txt", content, "text/plain")},
        params=params or {},
        data=data or {},
    )


async def wait_for_write(key: str) -> None:
    task = file_manager.running_storage_write(key)
    if task is not None:
        await asyncio.wait({task}, timeout=15)


async def record(uid: str) -> FileMetaData:
    found = await FileMetaData.find_one({"uid": uid})
    assert found is not None
    return found


async def make_record(
    content: bytes, *, state: StorageState | None, age: timedelta
) -> FileMetaData:
    """Save a record for ``content`` without writing its object."""
    file = FileMetaData(
        user_id=TEST_USER_ID,
        filename="old.txt",
        filehash=FileHashCalculator.calculate_file_hash_from_bytes(BytesIO(content)),
        key=storage_key(content),
        content_type="text/plain",
        size=len(content),
        storage_state=state or StorageState.ready,
    )
    await file.save()
    changes: dict = {"$set": {"updated_at": datetime.now(UTC) - age}}
    if state is None:  # saved before storage tracking existed
        changes["$unset"] = {"storage_state": ""}
    await FileMetaData.find({"uid": file.uid}).update(changes)
    return await record(file.uid)


def test_form_flag_parses_like_a_bool_query() -> None:
    assert all(form_flag(v) for v in ("1", "true", "True", "yes", "on", " TRUE "))
    assert not any(form_flag(v) for v in ("0", "false", "", None, b"1", object()))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("params", "data"),
    [({}, {"blocking": "true"}), ({"blocking": "1"}, {})],
    ids=["form-field", "query-param"],
)
async def test_blocking_upload_returns_only_after_the_object_is_stored(
    authenticated_client: httpx.AsyncClient,
    storage: GatedStorage,
    params: dict,
    data: dict,
) -> None:
    asyncio.get_running_loop().call_later(0.2, storage.gate.set)

    response = await upload(
        authenticated_client, unique_content("blocking"), params=params, data=data
    )

    assert response.status_code == 200
    body = response.json()
    assert body["storage_state"] == "ready"
    assert body["stored_at"]
    assert await storage.inner.file_exists(body["key"])
    assert await ObjectMetaData.get_key(body["key"]) is not None


@pytest.mark.asyncio
async def test_reads_answer_503_until_the_write_lands(
    authenticated_client: httpx.AsyncClient, storage: GatedStorage
) -> None:
    content = unique_content("pending")
    body = (await upload(authenticated_client, content)).json()
    uid, key = body["uid"], body["key"]
    assert body["storage_state"] == "pending"

    for method, params in [
        ("GET", {}),
        ("GET", {"signed_url": 1}),  # never presign a missing object
        ("HEAD", {}),
    ]:
        response = await authenticated_client.request(
            method, f"/f/{uid}", params=params
        )
        assert response.status_code == 503, (method, params)
        assert response.headers["Retry-After"] == "1"
        assert response.headers["Cache-Control"] == "no-store"
        if method == "GET":
            assert response.json()["error"] == "storage_not_ready"
            assert response.json()["uid"] == uid

    storage.gate.set()
    await wait_for_write(key)

    response = await authenticated_client.get(f"/f/{uid}")
    assert response.status_code == 200
    assert response.content == content
    assert (await authenticated_client.head(f"/f/{uid}")).status_code == 200
    stored = await record(uid)
    assert stored.storage_state == StorageState.ready
    assert stored.stored_at is not None


@pytest.mark.asyncio
async def test_failed_write_is_recorded_once_and_reported(
    authenticated_client: httpx.AsyncClient,
    storage: GatedStorage,
    caplog: pytest.LogCaptureFixture,
) -> None:
    storage.failures = 3  # every retry attempt fails
    storage.gate.set()

    with caplog.at_level(logging.INFO):
        body = (await upload(authenticated_client, unique_content("fail"))).json()
        await wait_for_write(body["key"])

    failed = await record(body["uid"])
    assert failed.storage_state == StorageState.failed
    assert "simulated storage outage" in failed.storage_error

    response = await authenticated_client.get(f"/f/{body['uid']}")
    assert response.status_code == 500
    assert response.json()["error"] == "storage_write_failed"
    assert response.headers["Cache-Control"] == "no-store"
    assert "Retry-After" not in response.headers

    errors = [
        r for r in caplog.records if r.getMessage().startswith("storage write failed")
    ]
    assert len(errors) == 1
    assert errors[0].levelno == logging.ERROR
    assert errors[0].exc_info is not None
    message = errors[0].getMessage()
    assert f"uid={body['uid']}" in message
    assert f"key={body['key']}" in message
    assert "duration_ms=" in message
    assert "trace_id=" in message


@pytest.mark.asyncio
async def test_blocking_upload_with_a_failed_write_creates_no_record(
    authenticated_client: httpx.AsyncClient, storage: GatedStorage
) -> None:
    storage.failures = 3
    storage.gate.set()
    content = unique_content("blocking-fail")

    response = await upload(authenticated_client, content, params={"blocking": 1})

    assert response.status_code == 500
    assert response.json()["error"] == "storage_write_failed"
    assert response.headers["Cache-Control"] == "no-store"
    assert await FileMetaData.find_one({"key": storage_key(content)}) is None


@pytest.mark.asyncio
async def test_dedupe_waits_for_the_running_write(
    authenticated_client: httpx.AsyncClient, storage: GatedStorage
) -> None:
    content = unique_content("dedupe-wait")
    first = (await upload(authenticated_client, content)).json()

    second = asyncio.create_task(
        upload(authenticated_client, content, params={"blocking": 1})
    )
    await asyncio.sleep(0.3)
    assert not second.done(), "blocking dedupe returned a record still being written"

    storage.gate.set()
    response = await asyncio.wait_for(second, timeout=10)

    assert response.status_code == 200
    body = response.json()
    assert body["uid"] == first["uid"]
    assert body["storage_state"] == "ready"
    assert storage.uploads == 1  # joined the running write, no second PUT


@pytest.mark.asyncio
async def test_dedupe_times_out_with_503(
    authenticated_client: httpx.AsyncClient,
    storage: GatedStorage,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(Settings, "STORAGE_DEDUPE_WAIT_SECONDS", 0.1)
    content = unique_content("dedupe-timeout")
    first = (await upload(authenticated_client, content)).json()

    response = await upload(authenticated_client, content, params={"blocking": 1})

    assert response.status_code == 503
    assert response.json()["error"] == "storage_not_ready"
    assert response.headers["Retry-After"] == "1"
    # the timed-out wait must not have cancelled the shared write
    storage.gate.set()
    await wait_for_write(first["key"])
    assert (await record(first["uid"])).storage_state == StorageState.ready


@pytest.mark.asyncio
async def test_dedupe_writes_a_failed_record_again(
    authenticated_client: httpx.AsyncClient, storage: GatedStorage
) -> None:
    storage.failures = 3
    storage.gate.set()
    content = unique_content("dedupe-failed")
    first = (await upload(authenticated_client, content)).json()
    await wait_for_write(first["key"])
    assert (await record(first["uid"])).storage_state == StorageState.failed

    response = await upload(authenticated_client, content, params={"blocking": 1})

    body = response.json()
    assert response.status_code == 200
    assert body["uid"] == first["uid"]
    assert body["storage_state"] == "ready"
    assert (await authenticated_client.get(f"/f/{first['uid']}")).content == content


@pytest.mark.asyncio
async def test_dedupe_writes_a_write_lost_on_restart_again(
    authenticated_client: httpx.AsyncClient, storage: GatedStorage
) -> None:
    storage.gate.set()
    content = unique_content("lost")
    lost = await make_record(content, state=StorageState.pending, age=timedelta(days=2))

    response = await upload(authenticated_client, content, params={"blocking": 1})

    assert response.status_code == 200
    assert response.json()["uid"] == lost.uid
    assert response.json()["storage_state"] == "ready"
    assert (await authenticated_client.get(f"/f/{lost.uid}")).content == content


@pytest.mark.asyncio
async def test_read_settles_pending_records_without_a_running_write(
    authenticated_client: httpx.AsyncClient, storage: GatedStorage
) -> None:
    fresh = await make_record(
        unique_content("fresh"), state=StorageState.pending, age=timedelta(0)
    )
    stale = await make_record(
        unique_content("stale"), state=StorageState.pending, age=timedelta(days=2)
    )

    response = await authenticated_client.get(f"/f/{fresh.uid}")
    assert response.status_code == 503  # may still be written elsewhere

    response = await authenticated_client.get(f"/f/{stale.uid}")
    assert response.status_code == 500
    assert response.json()["error"] == "storage_write_failed"
    lost = await record(stale.uid)
    assert lost.storage_state == StorageState.failed
    assert "never completed" in lost.storage_error


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("object_meta", "object_in_storage", "expected"),
    [(True, True, 200), (False, True, 200), (False, False, 500)],
    ids=["tracked", "migrated", "lost"],
)
async def test_records_saved_before_tracking_are_verified_on_read(
    authenticated_client: httpx.AsyncClient,
    storage: GatedStorage,
    object_meta: bool,
    object_in_storage: bool,
    expected: int,
) -> None:
    content = unique_content("legacy")
    legacy = await make_record(content, state=None, age=timedelta(days=30))
    assert legacy.storage_state == StorageState.ready
    assert legacy.stored_at is None
    if object_in_storage:
        await storage.inner.upload_file(BytesIO(content), legacy.key)
    if object_meta:
        await ObjectMetaData(
            key=legacy.key,
            size=len(content),
            object_hash=legacy.filehash,
            content_type="text/plain",
        ).save()

    response = await authenticated_client.get(f"/f/{legacy.uid}")

    assert response.status_code == expected
    settled = await record(legacy.uid)
    if expected == 200:
        assert response.content == content
        assert settled.storage_state == StorageState.ready
        assert settled.stored_at is not None
    else:
        assert response.json()["error"] == "storage_write_failed"
        assert settled.storage_state == StorageState.failed
        # never a presigned URL for the missing object
        response = await authenticated_client.get(
            f"/f/{legacy.uid}", params={"signed_url": 1}
        )
        assert response.status_code == 500


@pytest.mark.asyncio
async def test_reconcile_settles_stale_pending_records(
    storage: GatedStorage, caplog: pytest.LogCaptureFixture
) -> None:
    lost = await make_record(
        unique_content("r-lost"), state=StorageState.pending, age=timedelta(hours=1)
    )
    stored_content = unique_content("r-stored")
    stored = await make_record(
        stored_content, state=StorageState.pending, age=timedelta(hours=1)
    )
    await storage.inner.upload_file(BytesIO(stored_content), stored.key)
    fresh = await make_record(
        unique_content("r-fresh"), state=StorageState.pending, age=timedelta(0)
    )

    with caplog.at_level(logging.INFO):
        counts = await file_manager.reconcile_pending_writes()

    assert counts["failed"] >= 1
    assert counts["ready"] >= 1
    assert (await record(lost.uid)).storage_state == StorageState.failed
    assert (await record(stored.uid)).storage_state == StorageState.ready
    assert (await record(fresh.uid)).storage_state == StorageState.pending
    assert any(
        r.levelno == logging.ERROR
        and r.getMessage().startswith("storage write lost")
        and lost.uid in r.getMessage()
        for r in caplog.records
    )


@pytest.mark.asyncio
async def test_shutdown_waits_for_running_writes(
    authenticated_client: httpx.AsyncClient, storage: GatedStorage
) -> None:
    from server.server import app, lifespan

    async with lifespan(app):
        body = (await upload(authenticated_client, unique_content("drain"))).json()
        asyncio.get_running_loop().call_later(0.2, storage.gate.set)

    assert (await record(body["uid"])).storage_state == StorageState.ready


@pytest.mark.asyncio
async def test_shutdown_drain_is_bounded(
    authenticated_client: httpx.AsyncClient,
    storage: GatedStorage,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    from server.server import app, lifespan

    monkeypatch.setattr(Settings, "STORAGE_SHUTDOWN_DRAIN_SECONDS", 0.2)
    with caplog.at_level(logging.INFO):
        async with lifespan(app):
            body = (await upload(authenticated_client, unique_content("stuck"))).json()

    assert file_manager.running_storage_write(body["key"]) is None
    assert (await record(body["uid"])).storage_state == StorageState.pending
    messages = [r.getMessage() for r in caplog.records]
    assert any(m.startswith("shutdown: abandoning") for m in messages)
    assert any(m.startswith("storage write cancelled") for m in messages)


@pytest.mark.asyncio
async def test_error_responses_are_never_cached(
    authenticated_client: httpx.AsyncClient,
) -> None:
    response = await authenticated_client.get(f"/f/{uuid.uuid4()}/report.docx")
    assert response.status_code == 404
    assert response.headers["Cache-Control"] == "no-store"


def test_unhandled_errors_are_never_cached() -> None:
    def boom(_request: object) -> PlainTextResponse:
        raise RuntimeError("boom")

    def fine(_request: object) -> PlainTextResponse:
        return PlainTextResponse("ok", headers={"Cache-Control": "max-age=60"})

    app = Starlette(routes=[Route("/boom", boom), Route("/fine", fine)])
    install_error_no_store(app)
    install_error_no_store(app)  # idempotent
    client = TestClient(app, raise_server_exceptions=False)

    assert client.get("/boom").headers["Cache-Control"] == "no-store"
    assert client.get("/missing").headers["Cache-Control"] == "no-store"
    assert client.get("/fine").headers["Cache-Control"] == "max-age=60"


@pytest.mark.asyncio
async def test_signed_url_redirect_is_not_cacheable(
    authenticated_client: httpx.AsyncClient, storage: GatedStorage
) -> None:
    storage.gate.set()
    body = (
        await upload(
            authenticated_client, unique_content("signed"), params={"blocking": 1}
        )
    ).json()
    presign = AsyncMock(return_value="https://storage.invalid/obj?X-Amz-Signature=s")

    with patch.object(file_manager, "generate_presigned_url", presign):
        response = await authenticated_client.get(
            f"/f/{body['uid']}", params={"signed_url": 1}
        )

    assert response.status_code == 307
    assert response.headers["Cache-Control"] == "no-store"


@pytest.mark.asyncio
async def test_only_explicitly_public_files_reach_shared_caches(
    authenticated_client: httpx.AsyncClient, storage: GatedStorage
) -> None:
    storage.gate.set()
    body = (
        await upload(
            authenticated_client, unique_content("cache"), params={"blocking": 1}
        )
    ).json()
    uid = body["uid"]
    assert body["public_permission"]["permission"] >= 10  # default link sharing
    assert body["explicitly_public"] is False

    response = await authenticated_client.get(f"/f/{uid}")
    assert response.headers["Cache-Control"] == "private, no-cache"
    head = await authenticated_client.head(f"/f/{uid}")
    assert head.headers["Cache-Control"] == "private, no-cache"

    response = await authenticated_client.patch(
        f"/f/{uid}", json={"public_permission": {"permission": 10}}
    )
    assert response.json()["explicitly_public"] is True
    response = await authenticated_client.get(f"/f/{uid}")
    assert response.headers["Cache-Control"].startswith("public, max-age=")

    response = await authenticated_client.patch(
        f"/f/{uid}", json={"public_permission": {"permission": 0}}
    )
    assert response.json()["explicitly_public"] is False


@pytest.mark.asyncio
async def test_upload_with_explicit_public_permission(
    authenticated_client: httpx.AsyncClient, storage: GatedStorage
) -> None:
    storage.gate.set()
    response = await upload(
        authenticated_client,
        unique_content("explicit"),
        params={"blocking": 1},
        data={"public_permission": '{"permission": 10}'},
    )
    assert response.json()["explicitly_public"] is True


@pytest.mark.asyncio
async def test_base64_upload_honours_blocking(
    authenticated_client: httpx.AsyncClient, storage: GatedStorage
) -> None:
    asyncio.get_running_loop().call_later(0.2, storage.gate.set)
    content = unique_content("base64")
    encoded = base64.b64encode(content).decode()

    response = await authenticated_client.post(
        "/f/upload/base64",
        params={"blocking": 1},
        json={"file": encoded, "mime_type": "text/plain", "filename": "b.txt"},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["storage_state"] == "ready"
    assert (await authenticated_client.get(f"/f/{body['uid']}")).content == content


class _NoNetwork(Transport):
    """Keep test events off the network."""

    def capture_envelope(self, envelope: object) -> None:
        pass


@pytest.fixture
def sentry_events() -> Iterator[list[dict]]:
    """Sentry with the production integrations, recording events."""
    from server.server import app

    events: list[dict] = []

    def before_send(event: dict, _hint: dict) -> None:
        events.append(event)

    sentry_sdk.init(
        dsn="https://public@sentry.invalid/1",
        transport=_NoNetwork,
        default_integrations=False,
        auto_enabling_integrations=False,
        integrations=[
            LoggingIntegration(),
            StarletteIntegration(),
            FastApiIntegration(),
        ],
        before_send=before_send,
        send_client_reports=False,
    )
    app.middleware_stack = None  # Sentry wraps handlers as the stack is built
    try:
        yield events
    finally:
        sentry_sdk.get_global_scope().set_client(None)
        app.middleware_stack = None


def exception_types(events: list[dict]) -> list[str]:
    return [
        value["type"]
        for event in events
        for value in event.get("exception", {}).get("values", [])
    ]


@pytest.mark.asyncio
async def test_storage_state_reads_are_not_reported_to_sentry(
    authenticated_client: httpx.AsyncClient,
    storage: GatedStorage,
    sentry_events: list[dict],
) -> None:
    pending = (await upload(authenticated_client, unique_content("s-pend"))).json()
    failed = await make_record(
        unique_content("s-failed"), state=StorageState.failed, age=timedelta(0)
    )

    for _ in range(3):  # clients poll with Retry-After: 1
        response = await authenticated_client.get(f"/f/{pending['uid']}")
        assert response.status_code == 503
        response = await authenticated_client.get(f"/f/{failed.uid}")
        assert response.status_code == 500

    reported = exception_types(sentry_events)
    assert "StorageNotReadyError" not in reported
    assert "StorageWriteFailedError" not in reported

    # Control: Sentry reports any handled error with a 5xx int status_code,
    # so the same read is reported once the attribute is called that.
    with patch.object(StorageNotReadyError, "status_code", 503, create=True):
        response = await authenticated_client.get(f"/f/{pending['uid']}")
    assert response.status_code == 503
    assert "StorageNotReadyError" in exception_types(sentry_events)

    storage.gate.set()
    await wait_for_write(pending["key"])


@pytest.mark.asyncio
async def test_a_storage_outage_never_fails_a_readable_file(
    authenticated_client: httpx.AsyncClient, storage: GatedStorage
) -> None:
    content = unique_content("outage")
    legacy = await make_record(content, state=None, age=timedelta(days=30))
    await storage.inner.upload_file(BytesIO(content), legacy.key)
    outage = FakeS3Client(client_error("502", 502))  # Cloudflare, rustfs down

    with patch.object(file_manager, "_storage_backend", s3_backend(outage)):
        for _ in range(2):
            response = await authenticated_client.get(f"/f/{legacy.uid}")
            assert response.status_code == 503
            assert response.json()["error"] == "storage_not_ready"
            assert response.headers["Retry-After"] == "1"

    assert outage.calls == 2  # checked again on the next read, not cached
    unchanged = await record(legacy.uid)
    assert unchanged.storage_state == StorageState.ready
    assert unchanged.stored_at is None
    assert unchanged.storage_error is None

    # storage is back: the read verifies the object and serves it
    response = await authenticated_client.get(f"/f/{legacy.uid}")
    assert response.status_code == 200
    assert response.content == content
    assert (await record(legacy.uid)).stored_at is not None


@pytest.mark.asyncio
@pytest.mark.parametrize("if_none_match", ["*", "etag"])
async def test_conditional_get_never_confirms_an_unwritten_file(
    authenticated_client: httpx.AsyncClient,
    storage: GatedStorage,
    if_none_match: str,
) -> None:
    content = unique_content("etag")
    body = (await upload(authenticated_client, content)).json()
    filehash = FileHashCalculator.calculate_file_hash_from_bytes(BytesIO(content))
    headers = {"If-None-Match": "*" if if_none_match == "*" else f'"{filehash}"'}

    response = await authenticated_client.get(f"/f/{body['uid']}", headers=headers)
    assert response.status_code == 503

    storage.gate.set()
    await wait_for_write(body["key"])
    response = await authenticated_client.get(f"/f/{body['uid']}", headers=headers)
    assert response.status_code == 304


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", [StorageState.ready, StorageState.failed])
async def test_patch_keeps_the_storage_outcome_recorded_meanwhile(
    authenticated_client: httpx.AsyncClient,
    storage: GatedStorage,
    outcome: StorageState,
) -> None:
    pending = await make_record(
        unique_content(f"patch-{outcome}"),
        state=StorageState.pending,
        age=timedelta(0),
    )
    get_file = FilesRouter.get_file

    async def get_file_then_write_settles(
        self: FilesRouter, request: object, uid: str, **kwargs: object
    ) -> FileMetaData:
        item = await get_file(self, request, uid, **kwargs)
        # the background write finishes after this PATCH loaded the record
        if outcome == StorageState.ready:
            await FileMetaData.mark_key_stored(item.key, datetime.now(UTC))
        else:
            await FileMetaData.mark_key_failed(item.key, "OSError: simulated")
        return item

    with patch.object(FilesRouter, "get_file", get_file_then_write_settles):
        response = await authenticated_client.patch(
            f"/f/{pending.uid}", json={"filename": "renamed.txt"}
        )

    assert response.status_code == 200
    assert response.json()["storage_state"] == outcome.value
    saved = await record(pending.uid)
    assert saved.filename == "renamed.txt"
    assert saved.storage_state == outcome


async def make_placeholder(age: timedelta) -> FileMetaData:
    """An upload/url record whose background download has not finished."""
    placeholder = FileMetaData(
        user_id=TEST_USER_ID,
        filename="from-url.bin",
        content_type="application/octet-stream",
        status=FileStatus.processing,
        storage_state=StorageState.pending,
    )
    await placeholder.save()
    await FileMetaData.find({"uid": placeholder.uid}).update({
        "$set": {"updated_at": datetime.now(UTC) - age}
    })
    return await record(placeholder.uid)


@pytest.mark.asyncio
async def test_upload_url_placeholder_lost_on_restart_fails_once_stale(
    authenticated_client: httpx.AsyncClient,
    storage: GatedStorage,
    caplog: pytest.LogCaptureFixture,
) -> None:
    fresh = await make_placeholder(timedelta(0))
    stale = await make_placeholder(timedelta(hours=1))

    response = await authenticated_client.get(f"/f/{fresh.uid}")
    assert response.status_code == 503

    with caplog.at_level(logging.INFO):
        response = await authenticated_client.get(f"/f/{stale.uid}")
    assert response.status_code == 500
    assert response.json()["error"] == "storage_write_failed"
    lost = await record(stale.uid)
    assert lost.status == FileStatus.failed
    assert lost.storage_state == StorageState.failed
    assert "never completed" in lost.storage_error
    assert any(
        r.levelno == logging.ERROR
        and r.getMessage().startswith("storage write lost")
        and stale.uid in r.getMessage()
        for r in caplog.records
    )
    # no longer pending, so it cannot crowd out the startup reconcile
    still_pending = FileMetaData.find({
        "storage_state": StorageState.pending.value,
        "uid": stale.uid,
    })
    assert await still_pending.count() == 0


@pytest.mark.asyncio
async def test_startup_reconcile_settles_writes_abandoned_by_the_last_shutdown(
    storage: GatedStorage, monkeypatch: pytest.MonkeyPatch
) -> None:
    from server.server import _reconcile_storage

    monkeypatch.setattr(Settings, "STORAGE_PENDING_STALE_SECONDS", 1)
    landed_content = unique_content("abandoned-landed")
    landed = await make_record(
        landed_content, state=StorageState.pending, age=timedelta(0)
    )
    await storage.inner.upload_file(BytesIO(landed_content), landed.key)
    missing = await make_record(
        unique_content("abandoned-missing"),
        state=StorageState.pending,
        age=timedelta(0),
    )

    passes: list[tuple[StorageState, StorageState]] = []
    reconcile = file_manager.reconcile_pending_writes

    async def recording_reconcile(**kwargs: object) -> dict[str, int]:
        counts = await reconcile(**kwargs)
        passes.append((
            (await record(landed.uid)).storage_state,
            (await record(missing.uid)).storage_state,
        ))
        return counts

    monkeypatch.setattr(file_manager, "reconcile_pending_writes", recording_reconcile)
    await asyncio.wait_for(_reconcile_storage(), timeout=15)

    assert passes == [
        (StorageState.ready, StorageState.pending),  # at startup, whatever its age
        (StorageState.ready, StorageState.failed),  # once it is stale
    ]
