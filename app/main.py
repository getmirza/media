"""
Application entry point with graceful shutdown.

Uvicorn owns SIGINT/SIGTERM: on a stop signal it stops accepting connections,
waits up to ``GRACEFUL_SHUTDOWN_SECONDS`` for in-flight requests, runs the
lifespan shutdown (which waits up to ``STORAGE_SHUTDOWN_DRAIN_SECONDS`` for
running storage writes) and only then returns from ``serve()``. Docker's
``stop_grace_period`` must cover both waits plus the cancel waits, MongoDB
close and Sentry flush (>= 40s with the defaults).
"""

import asyncio
import logging
import os
import signal
import sys
from pathlib import Path

import uvicorn
from starlette.types import ASGIApp

from server.server import app

__all__ = ["app"]

DEFAULT_GRACEFUL_SHUTDOWN_SECONDS = 25


def graceful_shutdown_seconds() -> int:
    """Seconds uvicorn waits for in-flight requests after a stop signal."""
    raw = os.environ.get("GRACEFUL_SHUTDOWN_SECONDS", "").strip()
    if not raw:
        return DEFAULT_GRACEFUL_SHUTDOWN_SECONDS
    try:
        return max(int(raw), 0)
    except ValueError:
        logging.warning(
            "Invalid GRACEFUL_SHUTDOWN_SECONDS=%r; using %ss",
            raw,
            DEFAULT_GRACEFUL_SHUTDOWN_SECONDS,
        )
        return DEFAULT_GRACEFUL_SHUTDOWN_SECONDS


def build_server(
    target: str | ASGIApp | None = None, *, port: int = 8000
) -> uvicorn.Server:
    """Return the uvicorn server for ``target`` (default ``main:app``)."""
    config = uvicorn.Config(
        target or f"{Path(__file__).stem}:app",
        host="0.0.0.0",  # noqa: S104
        port=port,
        access_log=True,
        workers=1,
        timeout_graceful_shutdown=graceful_shutdown_seconds(),
    )
    return uvicorn.Server(config)


def route_stop_signals_to(server: uvicorn.Server) -> None:
    """
    Make ``server.handle_exit`` the stop-signal handler outside ``serve()``.

    While serving, uvicorn installs ``handle_exit`` itself (once per signal).
    Afterwards it restores the previous handler and re-raises the signal;
    with the default disposition that kills the process before "Shutdown
    complete." is logged and before Sentry flushes.
    """
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, server.handle_exit)


async def main(server: uvicorn.Server | None = None) -> None:
    server = server or build_server()
    route_stop_signals_to(server)
    await server.serve()
    logging.info("Shutdown complete.")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except Exception:
        logging.exception("Unexpected exception occurred")
        sys.exit(1)
