import logging
import os
from collections.abc import AsyncGenerator, Awaitable, Callable, Generator, Mapping
from io import BytesIO

# Local runs have no app/.env (pydantic-settings' env_file lookup is
# relative to CWD, not this file, and docker-compose sets these directly
# instead of via a checked-in file) -- without this, Settings.domain
# defaults to "http://localhost:8000" (with a scheme), which the client
# fixture below double-prefixes with "https://", breaking every route.
# Set *before* any project import triggers the Settings singleton.
os.environ.setdefault("DOMAIN", "test.uln.me")
os.environ.setdefault("API_KEY", "test-key")
# Storage keys are "<PROJECT_NAME>/<hash>"; match production (media).
os.environ.setdefault("PROJECT_NAME", "media")

import httpx
import pytest
import pytest_asyncio
from beanie import init_beanie

from apps.files.file_manager import FileManager
from apps.files.models import FileMetaData, ObjectMetaData
from server.config import Settings
from server.server import app as fastapi_app


@pytest.fixture(scope="session", autouse=True)
def setup_debugpy() -> None:
    if os.getenv("DEBUGPY", "False").lower() in ("true", "1", "yes"):
        import debugpy  # noqa: T100

        debugpy.listen(("127.0.0.1", 3020))  # noqa: T100
        logging.info("Waiting for debugpy client")
        debugpy.wait_for_client()  # noqa: T100


def _patch_mongomock_aggregate_to_be_awaitable() -> None:
    """
    Make mongomock_motor's aggregate() awaitable, matching beanie 2.1+.

    mongomock_motor.AsyncMongoMockCollection.aggregate() returns an async
    *iterable* cursor synchronously (old motor-style API), but beanie's
    AggregationQuery.get_cursor() does
    ``return await ...get_pymongo_collection().aggregate(...)`` -- it
    expects aggregate() itself to be a coroutine (pymongo's newer async
    driver semantics). Real MongoDB supports this already; only the mock
    doesn't. Wrap it so `await collection.aggregate(...)` returns the same
    cursor mongomock_motor already builds, without changing how the cursor
    is iterated afterwards.
    """
    from mongomock_motor import AsyncMongoMockCollection

    if getattr(AsyncMongoMockCollection.aggregate, "_workspace_patched", False):
        return  # idempotent: this fixture re-runs per test module (scope="module")

    original_aggregate = AsyncMongoMockCollection.aggregate

    async def aggregate(self: object, *args: object, **kwargs: object) -> object:  # noqa: RUF029
        return original_aggregate(self, *args, **kwargs)

    aggregate._workspace_patched = True
    AsyncMongoMockCollection.aggregate = aggregate


@pytest.fixture(scope="module")
def mongo_client() -> Generator[object]:
    from mongomock_motor import AsyncMongoMockClient

    _patch_mongomock_aggregate_to_be_awaitable()
    mongo_client = AsyncMongoMockClient()
    yield mongo_client


async def init_db(mongo_client: object) -> None:
    from fastapi_mongo_base.models import BaseEntity
    from fastapi_mongo_base.utils import basic

    database = mongo_client.get_database("test_db")

    original_list_collection_names = database.list_collection_names

    async def list_collection_names(
        session: object | None = None,
        comment: object | None = None,
        **kwargs: object,
    ) -> list[str]:
        """Compatibility wrapper for older mongomock_motor versions."""
        del comment  # mongomock_motor does not accept this kwarg
        filter_value = kwargs.pop("filter", None)
        filter_data = (
            {key: value for key, value in filter_value.items() if isinstance(key, str)}
            if isinstance(filter_value, Mapping)
            else None
        )
        kwargs.pop("authorizedCollections", None)
        kwargs.pop("nameOnly", None)
        call_kwargs: dict[str, object] = {}
        if session is not None:
            call_kwargs["session"] = session
        if filter_data is not None:
            call_kwargs["filter"] = filter_data
        return await original_list_collection_names(**call_kwargs)

    database.list_collection_names: Callable[..., Awaitable[list[str]]] = (
        list_collection_names
    )

    await init_beanie(
        database=database,
        document_models=basic.get_all_subclasses(BaseEntity),
    )


@pytest_asyncio.fixture(scope="module", autouse=True)
async def db(mongo_client: object) -> AsyncGenerator[None]:
    Settings.config_logger()
    logging.info("Initializing database")
    await init_db(mongo_client)
    logging.info("Database initialized")
    yield
    logging.info("Cleaning up database")


TEST_USER_ID = "test-user-1"
TEST_TENANT_ID = "test-tenant"


@pytest.fixture(scope="session", autouse=True)
def _fake_usso_user() -> Generator[None]:
    """
    Resolve the test API key locally instead of calling USSO.

    The router verifies ``x-api-key`` against the live USSO ``/apikeys/verify``
    endpoint, which unit tests cannot reach and which would reject the fake
    ``test-key`` anyway. Requests with the test key get a fixed user; anything
    else is unauthenticated, as in production.
    """
    from unittest.mock import patch

    from fastapi_mongo_base.utils import usso_routes
    from usso import UserData

    from fastapi_mongo_base.utils.usso_routes import UnauthorizedError

    async def get_user(self: object, request: object, **_kwargs: object) -> UserData:
        if request.headers.get("x-api-key") == os.environ["API_KEY"]:
            return UserData(sub=TEST_USER_ID, tenant_id=TEST_TENANT_ID)
        raise UnauthorizedError()

    with patch.object(usso_routes.AbstractTenantUSSORouter, "get_user", get_user):
        yield


@pytest_asyncio.fixture(scope="module")
async def client() -> AsyncGenerator[httpx.AsyncClient]:
    """Fixture to provide an AsyncClient for FastAPI app."""

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=fastapi_app),
        base_url=f"https://{Settings.root_url}{Settings.base_path}",
    ) as ac:
        yield ac


@pytest_asyncio.fixture(scope="module")
async def authenticated_client(
    client: httpx.AsyncClient,
) -> AsyncGenerator[httpx.AsyncClient]:
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=fastapi_app),
        base_url=client.base_url,
        headers={"x-api-key": os.getenv("API_KEY")},  # type: ignore
    ) as ac:
        yield ac


@pytest_asyncio.fixture
async def file_manager() -> AsyncGenerator[FileManager]:
    """Create a FileManager instance for testing."""
    file_manager = FileManager(storage_backend_name="local")
    yield file_manager
    await ObjectMetaData.delete_all()
    await FileMetaData.remove_no_key_files()
    await file_manager.storage_backend.cleanup()


@pytest.fixture
def sample_file() -> BytesIO:
    """Create a sample file for testing."""
    content = b"Hello, World! This is a test file content."
    file = BytesIO(content)
    file.name = "test.txt"
    return file
