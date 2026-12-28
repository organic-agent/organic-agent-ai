"""일시 오류 가르기 — SDK 가 스스로 재시도하는 오류만 참이다."""

from __future__ import annotations

from types import SimpleNamespace

import anthropic
import psycopg
import pytest
from botocore.exceptions import ClientError, EndpointConnectionError, ReadTimeoutError

from categorize.infrastructure.transient import is_transient


def _status(cls, code: int):
    return cls(f"HTTP {code}", response=SimpleNamespace(status_code=code, headers={}, request=None), body=None)


def _client_error(code: str, status: int) -> ClientError:
    return ClientError({"Error": {"Code": code}, "ResponseMetadata": {"HTTPStatusCode": status}}, "GetObject")


@pytest.mark.parametrize("exc", [
    _status(anthropic.RateLimitError, 429),                 # Bedrock ThrottlingException
    _status(anthropic.InternalServerError, 500),
    _status(anthropic.APIStatusError, 503),                 # ServiceUnavailable
    _status(anthropic.APIStatusError, 529),                 # overloaded
    _status(anthropic.APIStatusError, 408),                 # ModelTimeout
    anthropic.APIConnectionError(request=None),
    anthropic.APITimeoutError(request=None),
    _client_error("SlowDown", 503),
    _client_error("ThrottlingException", 400),
    _client_error("InternalError", 500),
    EndpointConnectionError(endpoint_url="https://s3"),
    ReadTimeoutError(endpoint_url="https://s3"),
    psycopg.OperationalError("server closed the connection unexpectedly"),
], ids=lambda e: type(e).__name__)
def test_transient(exc):
    assert is_transient(exc)


@pytest.mark.parametrize("exc", [
    _status(anthropic.BadRequestError, 400),                # ValidationException — 다시 보내도 같다
    _status(anthropic.PermissionDeniedError, 403),
    _status(anthropic.NotFoundError, 404),
    _client_error("NoSuchKey", 404),
    _client_error("AccessDenied", 403),
    psycopg.errors.UndefinedColumn("no column"),
    RuntimeError("LLM refusal"),
    ValueError("bad json"),
    SystemExit(1),
], ids=lambda e: type(e).__name__)
def test_not_transient(exc):
    assert not is_transient(exc)


def test_follows_explicit_cause_chain():
    try:
        try:
            raise _status(anthropic.RateLimitError, 429)
        except anthropic.RateLimitError as inner:
            raise RuntimeError("이름 짓기 실패") from inner
    except RuntimeError as outer:
        assert is_transient(outer)


def test_ignores_implicit_context():
    """처리 중에 난 다른 오류(`__context__`)는 그 오류의 성격대로 본다 — 버그를 일시 오류로 다시 돌리지 않게."""
    try:
        try:
            raise _status(anthropic.RateLimitError, 429)
        except anthropic.RateLimitError:
            raise KeyError("버그")
    except KeyError as outer:
        assert not is_transient(outer)
