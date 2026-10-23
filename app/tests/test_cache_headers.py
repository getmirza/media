import pytest
from starlette.requests import Request

from apps.files.routes import PUBLIC_MAX_AGE, cache_headers, etag_matches
from apps.files.schemas import PermissionEnum, PermissionSchema


def make_file(
    *,
    public: bool,
    explicit: bool = True,
    filehash: str | None = "abc123",
) -> object:
    from apps.files.models import FileMetaData

    return FileMetaData(
        user_id="u1",
        filename="a.png",
        filehash=filehash,
        content_type="image/png",
        size=3,
        public_permission=PermissionSchema(
            permission=PermissionEnum.READ if public else PermissionEnum.NONE
        ),
        explicitly_public=explicit and public,
    )


def make_request(if_none_match: str | None = None) -> Request:
    headers = []
    if if_none_match is not None:
        headers.append((b"if-none-match", if_none_match.encode()))
    return Request({"type": "http", "headers": headers})


def test_explicitly_public_file_is_shared_cacheable() -> None:
    headers = cache_headers(make_file(public=True))
    assert headers["ETag"] == '"abc123"'
    assert headers["Cache-Control"] == f"public, max-age={PUBLIC_MAX_AGE}"
    assert "immutable" not in headers["Cache-Control"]


def test_public_cache_is_short_and_never_serves_stale() -> None:
    """A deleted or un-shared public file must drop off the CDN within minutes."""
    headers = cache_headers(make_file(public=True))
    assert PUBLIC_MAX_AGE <= 300
    assert "stale-while-revalidate" not in headers["Cache-Control"]
    assert "stale-if-error" not in headers["Cache-Control"]


def test_default_public_read_is_not_shared_cacheable() -> None:
    """Every upload is link-readable by default; that must not reach the CDN."""
    headers = cache_headers(make_file(public=True, explicit=False))
    assert headers["Cache-Control"] == "private, no-cache"
    assert headers["ETag"] == '"abc123"'


def test_private_file_is_not_shared_cacheable() -> None:
    headers = cache_headers(make_file(public=False))
    assert headers["Cache-Control"] == "private, no-cache"
    assert "public" not in headers["Cache-Control"]


def test_revoked_public_read_is_not_shared_cacheable() -> None:
    file = make_file(public=True)
    file.public_permission.permission = PermissionEnum.NONE
    assert cache_headers(file)["Cache-Control"] == "private, no-cache"


def test_missing_hash_omits_etag() -> None:
    assert "ETag" not in cache_headers(make_file(public=True, filehash=None))


@pytest.mark.parametrize(
    ("header", "expected"),
    [
        ('"abc123"', True),
        ('W/"abc123"', True),
        ('"zzz", "abc123"', True),
        ("*", True),
        ('"other"', False),
        ("", False),
        (None, False),
    ],
)
def test_etag_matches(header: str | None, expected: bool) -> None:
    assert etag_matches(make_request(header), make_file(public=True)) is expected


def test_etag_never_matches_without_hash() -> None:
    request = make_request("*")
    assert etag_matches(request, make_file(public=True, filehash=None)) is False
