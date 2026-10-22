"""
Storage-state errors and their HTTP responses.

A pending write (503) is normal flow control, and a failed write is already
reported once, with its traceback, when the write fails; reading such a file
must not report it again. Sentry's Starlette integration captures every
handled exception that has an int ``status_code`` in 500-599, whether or not
it is an ``HTTPException``. So these errors are not ``HTTPException``
subclasses and carry their status as ``http_status``, never ``status_code``.
"""

from fastapi import Request
from fastapi.responses import JSONResponse


class StorageWriteError(Exception):
    """A storage write task failed; raised to everyone awaiting it."""


class StorageUnavailableError(Exception):
    """The file's metadata exists but its bytes cannot be served."""

    http_status: int = 500  # not "status_code": see the module docstring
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

    http_status = 503
    error_code = "storage_not_ready"
    retry_after = 1
    message_en = "The file is still being stored. Retry in a moment."
    message_fa = "فایل هنوز در حال ذخیره‌سازی است. چند لحظه بعد دوباره تلاش کنید."


class StorageWriteFailedError(StorageUnavailableError):
    """The storage write failed or was lost; the file must be uploaded again."""

    http_status = 500
    error_code = "storage_write_failed"
    message_en = "Storing the file failed. Upload it again."
    message_fa = "ذخیره‌سازی فایل ناموفق بود. لطفاً دوباره بارگذاری کنید."


def storage_unavailable_response(exc: StorageUnavailableError) -> JSONResponse:
    """Build the uncacheable JSON response for a storage-state error."""
    headers = {"Cache-Control": "no-store"}
    if exc.retry_after is not None:
        headers["Retry-After"] = str(exc.retry_after)
    return JSONResponse(
        status_code=exc.http_status,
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
