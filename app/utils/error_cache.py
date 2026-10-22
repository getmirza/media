"""
Keep error responses out of every cache (browser, proxy, CDN).

Media sits behind Cloudflare, which caches paths with a file extension and
stamps responses that carry no Cache-Control with ``max-age=14400``. A 404 or
503 seen while an upload is still being stored would then be replayed for
hours after the file became readable. Every response with status >= 400 is
therefore sent with ``Cache-Control: no-store``.
"""

from collections.abc import Awaitable, Callable, MutableMapping
from typing import Any

from starlette.applications import Starlette

Scope = MutableMapping[str, Any]
Message = MutableMapping[str, Any]
Receive = Callable[[], Awaitable[Message]]
Send = Callable[[Message], Awaitable[None]]
ASGIApp = Callable[[Scope, Receive, Send], Awaitable[None]]

_CACHE_CONTROL = b"cache-control"
_NO_STORE = b"no-store"
_SENTINEL = "_mirza_error_no_store_installed"


class ErrorNoStoreMiddleware:
    """Pure ASGI middleware: ``Cache-Control: no-store`` on 4xx/5xx."""

    def __init__(self, app: ASGIApp) -> None:
        """Wrap ``app``."""
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Rewrite the response start of error responses."""
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        async def send_no_store(message: Message) -> None:
            if message["type"] == "http.response.start" and message["status"] >= 400:
                headers = [
                    (key, value)
                    for key, value in message.get("headers") or ()
                    if bytes(key).lower() != _CACHE_CONTROL
                ]
                headers.append((_CACHE_CONTROL, _NO_STORE))
                message = {**message, "headers": headers}
            await send(message)

        await self.app(scope, receive, send_no_store)


def install_error_no_store(app: Starlette) -> None:
    """
    Make ``ErrorNoStoreMiddleware`` an outer layer of a Starlette app.

    Wrapping ``build_middleware_stack`` (instead of ``add_middleware``) keeps
    it outside Starlette's ``ServerErrorMiddleware``, so unhandled-exception
    500s are covered too. Idempotent.
    """
    if getattr(app, _SENTINEL, False):
        return
    build = app.build_middleware_stack
    app.build_middleware_stack = lambda: ErrorNoStoreMiddleware(build())
    setattr(app, _SENTINEL, True)
