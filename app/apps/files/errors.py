"""
Storage-state errors and their HTTP responses.

These are deliberately not ``HTTPException`` subclasses: Sentry's Starlette
integration reports every 5xx ``HTTPException`` as an event, but a pending
write (503) is normal flow control and a failed write is already reported
once, with its traceback, when the write fails.
"""

from fastapi import Request
from fastapi.responses import JSONResponse


class StorageWriteError(Exception):
    """A storage write task failed; raised to everyone awaiting it."""


class StorageUnavailableError(Exception):
    """The file's metadata exists but its bytes cannot be served."""

    status_code: int = 500
    error_code: str = "storage_unavailable"
    retry_after: int | None = None
    message_en: str = "The file content is not available."
    message_fa: str = "محتوای فایل در دسترس نیست."

    def __init__(self, *, uid: str | None, detail: str | None = None) -> None:
        """Describe the unavailable file by uid (never by storage key)."""
        self.uid = uid
        self.detail = detail or self.message_en
        super().__init__(f"{self.error_code}: uid={uid}: {self.detail}")


class StorageNotReadyError(StorageUnavailableError):
    """The storage write is still running; the client should retry."""

    status_code = 503
    error_code = "storage_not_ready"
    retry_after = 1
    message_en = "The file is still being stored. Retry in a moment."
    message_fa = "فایل هنوز در حال ذخیره‌سازی است. چند لحظه بعد دوباره تلاش کنید."


class StorageWriteFailedError(StorageUnavailableError):
    """The storage write failed or was lost; the file must be uploaded again."""

    status_code = 500
    error_code = "storage_write_failed"
    message_en = "Storing the file failed. Upload it again."
    message_fa = "ذخیره‌سازی فایل ناموفق بود. لطفاً دوباره بارگذاری کنید."


def storage_unavailable_response(exc: StorageUnavailableError) -> JSONResponse:
    """Build the uncacheable JSON response for a storage-state error."""
    headers = {"Cache-Control": "no-store"}
    if exc.retry_after is not None:
        headers["Retry-After"] = str(exc.retry_after)
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "message": {"en": exc.message_en, "fa": exc.message_fa},
            "error_code": exc.error_code,
            "error": exc.error_code,
            "detail": exc.detail,
            "uid": exc.uid,
        },
        headers=headers,
    )


async def storage_unavailable_handler(  # noqa: RUF029
    _request: Request, exc: StorageUnavailableError
) -> JSONResponse:
    """FastAPI exception handler for ``StorageUnavailableError``."""
    return storage_unavailable_response(exc)
