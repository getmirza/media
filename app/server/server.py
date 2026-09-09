import logging
import os
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from fastapi import APIRouter, FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi_mongo_base.core import app_factory

from apps.files.routes import router as files_router

from . import config, db


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
    """Initialize application services."""
    await db.init_mongo_db()
    logging.info("Startup complete")
    yield
    logging.info("Shutdown complete")


app = app_factory.create_app(
    settings=config.Settings(),
    # Install CORS ourselves so we can allow https://*.uln.me via regex.
    origins=[],
)

_cors_regex = os.getenv("CORS_ORIGIN_REGEX", r"https://.*\.uln\.me").strip() or None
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
