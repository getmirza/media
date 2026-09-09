"""Tests for file-stream buffering guards against truncated storage reads."""

import pytest

from apps.files.routes import _buffer_stream_or_none


@pytest.mark.asyncio
async def test_buffer_stream_or_none_returns_none_when_stream_is_empty() -> None:
    async def empty_stream():
        if False:
            yield b""

    body = await _buffer_stream_or_none(empty_stream(), expected_size=100)
    assert body is None


@pytest.mark.asyncio
async def test_buffer_stream_or_none_returns_none_when_stream_is_truncated() -> None:
    async def truncated_stream():
        yield b"partial"

    body = await _buffer_stream_or_none(truncated_stream(), expected_size=100)
    assert body is None


@pytest.mark.asyncio
async def test_buffer_stream_or_none_returns_body_when_complete() -> None:
    async def complete_stream():
        yield b"hello"

    body = await _buffer_stream_or_none(complete_stream(), expected_size=5)
    assert body == b"hello"
