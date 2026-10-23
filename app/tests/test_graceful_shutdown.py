"""
SIGTERM drains in-flight requests instead of cancelling the server.

main.py used to add its own SIGTERM handler, log "Shutdown complete." and
cancel ``server.serve()`` right away: in-flight requests were cut and Starlette
logged a lifespan ``CancelledError``. This runs main.py's real server in a
subprocess, stops it mid-request and checks the request still completes.
"""

import os
import signal
import socket
import subprocess  # noqa: S404
import sys
import textwrap
import threading
import time
from collections.abc import Callable
from pathlib import Path

import httpx
import pytest

APP_DIR = Path(__file__).resolve().parent.parent

SERVER = textwrap.dedent(
    """
    import asyncio
    import pathlib
    import sys

    from fastapi import FastAPI

    import main

    port, marker = int(sys.argv[1]), pathlib.Path(sys.argv[2])
    slow = FastAPI()


    @slow.get("/slow")
    async def slow_route() -> dict:
        marker.write_text("started")
        await asyncio.sleep(1.5)
        return {"done": True}


    asyncio.run(main.main(main.build_server(slow, port=port)))
    """
)


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _wait_for(condition: Callable[[], bool], timeout: float) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return
        time.sleep(0.05)
    pytest.fail("timed out waiting for the test server")


def _listening(port: int) -> bool:
    with socket.socket() as sock:
        return sock.connect_ex(("127.0.0.1", port)) == 0


@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGINT])
def test_stop_signal_lets_the_in_flight_request_finish(
    tmp_path: Path, sig: signal.Signals
) -> None:
    port, marker = _free_port(), tmp_path / "started"
    proc = subprocess.Popen(  # noqa: S603
        [sys.executable, "-c", SERVER, str(port), str(marker)],
        cwd=APP_DIR,
        env={**os.environ, "GRACEFUL_SHUTDOWN_SECONDS": "10"},
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    result: dict[str, httpx.Response] = {}
    try:
        _wait_for(lambda: _listening(port), timeout=30)
        client = threading.Thread(
            target=lambda: result.update(
                response=httpx.get(f"http://127.0.0.1:{port}/slow", timeout=15)
            )
        )
        client.start()
        _wait_for(marker.exists, timeout=10)

        proc.send_signal(sig)

        client.join(timeout=15)
        output, _ = proc.communicate(timeout=30)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.communicate()

    log = output.decode(errors="replace")
    assert result["response"].status_code == 200, log
    assert result["response"].json() == {"done": True}
    assert proc.returncode == 0, log
    assert "CancelledError" not in log
    assert "Traceback" not in log
    assert "Shutdown complete." in log
    assert log.index('"GET /slow HTTP/1.1" 200') < log.index("Shutdown complete.")


def test_graceful_shutdown_seconds_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    import main

    monkeypatch.delenv("GRACEFUL_SHUTDOWN_SECONDS", raising=False)
    assert main.graceful_shutdown_seconds() == main.DEFAULT_GRACEFUL_SHUTDOWN_SECONDS
    monkeypatch.setenv("GRACEFUL_SHUTDOWN_SECONDS", "7")
    assert main.graceful_shutdown_seconds() == 7
    assert main.build_server(port=0).config.timeout_graceful_shutdown == 7
    monkeypatch.setenv("GRACEFUL_SHUTDOWN_SECONDS", "soon")
    assert main.graceful_shutdown_seconds() == main.DEFAULT_GRACEFUL_SHUTDOWN_SECONDS
