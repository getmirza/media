import asyncio
import logging
import os
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from fastapi import APIRouter, FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi_mongo_base.core import app_factory

from apps.files.errors import StorageUnavailableError, storage_unavailable_handler
from apps.files.file_manager import file_manager
from apps.files.routes import router as files_router
from apps.files.schemas import StorageState
from utils.error_cache import install_error_no_store
from utils.tracing import install_tracing

from . import config


async def _reconcile_storage() -> None:
    """
    Settle pending records a previous process left behind.

    Writes abandoned by the last shutdown are usually younger than
    STORAGE_PENDING_STALE_SECONDS at startup, so the first pass can only
    mark those whose object landed as ready; a second pass, once they are
    stale, marks the missing ones failed.
    """
    try:
        counts = await file_manager.reconcile_pending_writes()
        if counts[StorageState.pending.value]:
            await asyncio.sleep(config.Settings.STORAGE_PENDING_STALE_SECONDS + 1)
            await file_manager.reconcile_pending_writes()
    except Exception:
        logging.exception("storage reconcile failed")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
    """
    Library lifespan (datasources) plus storage-write housekeeping.

    Startup settles pending records a previous process left behind (writes
    lost on restart). Shutdown, which uvicorn runs after draining requests,
    gives running storage writes a bounded time to finish before MongoDB is
    closed.
    """
    async with app_factory.lifespan(app=app, settings=config.Settings()):
        reconcile = asyncio.create_task(_reconcile_storage(), name="storage-reconcile")
        try:
            yield
        finally:
            reconcile.cancel()
            await asyncio.wait({reconcile}, timeout=1)
            await file_manager.drain_storage_writes(
                config.Settings.STORAGE_SHUTDOWN_DRAIN_SECONDS
            )


app = app_factory.create_app(
    settings=config.Settings(),
    origins=[],
    lifespan_func=lifespan,
)
app.add_exception_handler(StorageUnavailableError, storage_unavailable_handler)
install_tracing(app)
install_error_no_store(app)

_cors_regex = os.getenv("CORS_ORIGIN_REGEX", r"https://getmirza\.ir").strip() or None
_cors_origins = config.Settings().cors_origins or ["http://localhost:8000"]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_origin_regex=_cors_regex,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


server_router = APIRouter()

for router in [files_router]:
    server_router.include_router(router)

app.include_router(server_router, prefix=config.Settings.base_path)
