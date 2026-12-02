"""FastAPI server configuration."""

import dataclasses
import logging
import os
from pathlib import Path
from typing import ClassVar

from fastapi_mongo_base.core import config


def _env_seconds(name: str, default: float) -> float:
    """Read a non-negative number of seconds from the environment."""
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return max(float(raw), 0.0)
    except ValueError:
        logging.warning("Invalid %s=%r; using %ss", name, raw, default)
        return default


def _env_int(name: str, default: int, *, minimum: int = 1) -> int:
    """Read an integer from the environment; a bad value falls back."""
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return max(int(raw), minimum)
    except ValueError:
        logging.warning("Invalid %s=%r; using %s", name, raw, default)
        return default


MIB = 1024 * 1024


@dataclasses.dataclass
class Settings(config.Settings):
    """Server config settings."""

    base_dir: str = Path(__file__).resolve().parent.parent
    base_path: str = "/api/media/v1"

    update_time: int = 60 * 60 * 24
    specific_dir: str = os.getenv("SPECIFIC_DIR", "")

    # Storage backend configuration
    STORAGE_BACKEND: str = os.getenv("STORAGE_BACKEND", "local")  # s3, local, nextcloud

    # S3 Storage Configuration
    S3_BUCKET_NAME: str = os.getenv("S3_BUCKET_NAME")
    S3_DOMAIN: str | None = os.getenv("S3_DOMAIN")
    S3_ENDPOINT: str = os.getenv("S3_ENDPOINT")
    S3_ACCESS_KEY: str = os.getenv("S3_ACCESS_KEY")
    S3_SECRET_KEY: str = os.getenv("S3_SECRET_KEY")
    S3_REGION: str | None = os.getenv("S3_REGION")
    S3_SIGNATURE_TYPE: str = os.getenv("S3_SIGNATURE_TYPE", "v4")

    # Local Storage Configuration
    LOCAL_STORAGE_PATH: str = os.getenv("LOCAL_STORAGE_PATH", "./storage")
    LOCAL_STORAGE_BASE_URL: str = os.getenv("LOCAL_STORAGE_BASE_URL")

    # NextCloud/OwnCloud Configuration
    NEXTCLOUD_BASE_URL: str = os.getenv("NEXTCLOUD_BASE_URL")
    NEXTCLOUD_USERNAME: str = os.getenv("NEXTCLOUD_USERNAME")
    NEXTCLOUD_PASSWORD: str = os.getenv("NEXTCLOUD_PASSWORD")
    NEXTCLOUD_WEBDAV_PATH: str = os.getenv("NEXTCLOUD_WEBDAV_PATH", "/apps/files")

    # Storage write durability.
    # How long an upload that matches an in-flight write (same user and
    # content) waits for that write before answering 503 storage_not_ready.
    STORAGE_DEDUPE_WAIT_SECONDS: float = _env_seconds("STORAGE_DEDUPE_WAIT_SECONDS", 60)
    # A pending record with no write running in this process and no object
    # in storage is treated as a lost write after this long.
    STORAGE_PENDING_STALE_SECONDS: float = _env_seconds(
        "STORAGE_PENDING_STALE_SECONDS", 120
    )
    # How long the lifespan shutdown waits for running storage writes.
    STORAGE_SHUTDOWN_DRAIN_SECONDS: float = _env_seconds(
        "STORAGE_SHUTDOWN_DRAIN_SECONDS", 5
    )

    accepted_file_types: ClassVar[list[str]] = [
        # "image/png",
        # "image/jpeg",
        # "image/jpg",
        # "image/webp",
    ]
    size_limits: int = 0

    # Memory policy: one request holds at most a few chunks in RAM, whatever
    # the file size (see README "Memory policy"). Limits are in MiB.
    MAX_UPLOAD_VIDEO_MIB: int = _env_int("MAX_UPLOAD_VIDEO_MIB", 2048)
    MAX_UPLOAD_AUDIO_MIB: int = _env_int("MAX_UPLOAD_AUDIO_MIB", 1024)
    MAX_UPLOAD_IMAGE_MIB: int = _env_int("MAX_UPLOAD_IMAGE_MIB", 100)
    MAX_UPLOAD_OTHER_MIB: int = _env_int("MAX_UPLOAD_OTHER_MIB", 2048)
    # The base64 route carries the whole file inside a JSON body.
    MAX_UPLOAD_BASE64_MIB: int = _env_int("MAX_UPLOAD_BASE64_MIB", 32)
    # Chunk for every read, write and streamed response body.
    IO_CHUNK_BYTES: int = _env_int("IO_CHUNK_BYTES", MIB)
    # An upload stays in RAM up to this size before it spills to disk.
    UPLOAD_SPOOL_MEMORY_BYTES: int = _env_int("UPLOAD_SPOOL_MEMORY_BYTES", 8 * MIB)
    # Files above this size go to S3 as a multipart upload, one part in RAM.
    S3_MULTIPART_THRESHOLD_BYTES: int = _env_int(
        "S3_MULTIPART_THRESHOLD_BYTES",
        16 * MIB,
    )
    S3_PART_BYTES: int = _env_int("S3_PART_BYTES", 16 * MIB, minimum=5 * MIB)
    # Storage writes of files above the threshold that may run at once.
    SMALL_BODY_BUFFER_BYTES: int = _env_int("SMALL_BODY_BUFFER_BYTES", 8 * MIB)
    MAX_PARALLEL_LARGE_UPLOADS: int = _env_int("MAX_PARALLEL_LARGE_UPLOADS", 2)
    pubilc_access_type: bool = True

    @property
    def storage_config(self) -> dict[str, str]:
        """Get storage configuration based on selected backend."""
        backend = self.STORAGE_BACKEND.lower()

        if backend == "s3":
            return {
                "aws_access_key_id": self.S3_ACCESS_KEY,
                "aws_secret_access_key": self.S3_SECRET_KEY,
                "region_name": self.S3_REGION,
                "endpoint_url": self.S3_ENDPOINT,
                "bucket_name": self.S3_BUCKET_NAME,
                "domain": self.S3_DOMAIN,
            }
        elif backend == "local":
            return {
                "base_path": self.LOCAL_STORAGE_PATH,
                "base_url": self.LOCAL_STORAGE_BASE_URL,
                "create_dirs": True,
            }
        elif backend in ("nextcloud", "owncloud"):
            return {
                "base_url": self.NEXTCLOUD_BASE_URL,
                "username": self.NEXTCLOUD_USERNAME,
                "password": self.NEXTCLOUD_PASSWORD,
                "webdav_path": self.NEXTCLOUD_WEBDAV_PATH,
            }
        else:
            raise ValueError(f"Unsupported storage backend: {backend}")

    @classmethod
    def get_log_config(cls, console_level: str = "INFO", **kwargs: object) -> dict:
        log_config = {
            "formatters": {
                "standard": {
                    "format": "[{levelname} : {filename}:{lineno} : {asctime} -> {funcName:10}] [trace={trace_id}] {message}",  # noqa: E501
                    "style": "{",
                    "defaults": {"trace_id": "-"},
                }
            },
            "handlers": {
                "console": {
                    "class": "logging.StreamHandler",
                    "level": console_level,
                    "formatter": "standard",
                },
                "file": {
                    "class": "logging.FileHandler",
                    "level": "INFO",
                    "formatter": "standard",
                    "filename": "logs/app.log",
                },
            },
            "loggers": {
                "": {
                    "handlers": [
                        "console",
                        "file",
                    ],
                    "level": "INFO",
                    "propagate": True,
                },
            },
            "version": 1,
        }
        return log_config
