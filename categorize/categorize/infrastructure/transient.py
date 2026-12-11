"""일시 오류 가르기 — 같은 입력으로 잠시 뒤 다시 돌리면 될 수 있는 실패인가.

참이면 [categorize.service.job] 이 잡에 `error` 를 쓰지 않고 예외만 올린다. 그러면 Lambda 실패 → 실패 큐 → wes 가
0초 · 1분 뒤 categorize 를 다시 보낸다(wes `AiFailureService` · `FolderStep`, 시도 상한 3). `error` 를 쓰면 wes 의
`FolderStep` 이 1초 안에 잡을 `CATEGORIZE_FAILED` 로 닫아, 그 재전송이 분류 단계에는 한 번도 쓰이지 못했다.

기준은 새로 정하지 않고 SDK 가 스스로 재시도하는 기준을 따른다. 여기 오는 오류는 SDK 재시도(초 단위)를 다 쓰고도 남은 것이다.
- anthropic(Bedrock 이름 짓기): 연결 끊김 · 시간 초과, HTTP 408 · 409 · 429 · 5xx — SDK `_should_retry` 와 같다
- botocore(S3 미리보기): 연결 오류, throttling · 시간 초과 코드, HTTP 500 · 502 · 503 · 504 — standard 재시도 모드와 같다
- psycopg: `OperationalError`(연결 끊김 · DB 재시작)
그 밖(코드 버그 · 입력 문제 · 400 대 · refusal)은 다시 돌려도 같으므로 지금처럼 잡에 남겨 곧바로 실패로 닫히게 한다.
"""

from __future__ import annotations

import anthropic
import psycopg
from botocore.exceptions import ClientError, HTTPClientError
from botocore.exceptions import ConnectionError as BotoConnectionError

_ANTHROPIC_RETRY_STATUS = frozenset({408, 409, 429})

# botocore/retries/standard.py 의 ThrottledRetryableChecker · TransientRetryableChecker 목록
_BOTO_RETRY_CODES = frozenset({
    "Throttling", "ThrottlingException", "ThrottledException", "RequestThrottledException",
    "TooManyRequestsException", "ProvisionedThroughputExceededException", "TransactionInProgressException",
    "RequestLimitExceeded", "BandwidthLimitExceeded", "LimitExceededException", "RequestThrottled",
    "SlowDown", "PriorRequestNotComplete", "EC2ThrottledException",
    "RequestTimeout", "RequestTimeoutException",
})
_BOTO_RETRY_STATUS = frozenset({500, 502, 503, 504})


def is_transient(exc: BaseException) -> bool:
    """`raise … from err` 로 감싼 경우도 본다(`__cause__` 사슬, SDK 와 같은 방식)."""
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if _transient_one(current):
            return True
        current = current.__cause__
    return False


def _transient_one(exc: BaseException) -> bool:
    if isinstance(exc, anthropic.APIConnectionError):            # APITimeoutError 포함
        return True
    if isinstance(exc, anthropic.APIStatusError):
        return exc.status_code in _ANTHROPIC_RETRY_STATUS or exc.status_code >= 500
    if isinstance(exc, (BotoConnectionError, HTTPClientError)):
        return True
    if isinstance(exc, ClientError):
        code = exc.response.get("Error", {}).get("Code")
        status = exc.response.get("ResponseMetadata", {}).get("HTTPStatusCode")
        return code in _BOTO_RETRY_CODES or status in _BOTO_RETRY_STATUS
    return isinstance(exc, psycopg.OperationalError)
