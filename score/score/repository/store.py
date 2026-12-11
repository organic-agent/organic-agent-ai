"""저장소 — `photo_analysis` 중 SCORE 가 읽고 쓰는 부분.

쓰기는 `write_scores`(1단계 또는 한 번에 — subjects · sub_scores · pipeline_version, 2단계까지 담았으면 quality_scored_at),
GPU 워커가 집은 사진의 `write_claimed_scores`(같은 컬럼, 잠긴 행은 건너뛰고 다시), `write_quality`(2단계 화질 점수만 —
sub_scores · quality_scored_at, wes #274 2물결)다. CLIP 벡터(`clip_embedding`)는 DB 에 쓰지 않는다(wes V54) — 읽는 기능이 없고,
1단계 끝 표시는 `pipeline_version` 이 맡는다. 로컬 저장소(LocalStore)만 실험용으로 벡터 파일을 남긴다. 백분위·연사·그룹은
categorize 의 컬럼, embedding·embedding_model 은 embedder 의 컬럼이라 **건드리지 않는다**(UPSERT 의 SET 절이
그 경계다). `sub_scores` 는 categorize 와 키를 나눠 쓰므로 통째로 덮지 않고 병합한다(`||`) — 덮으면 단계 사이에 서로의 키를
지운다. photo_ratings · photo_selection_items 는 읽지도 않는다(CLAUDE.md).

읽기는 재개 판정용이다 — 같은 PIPELINE_VERSION 이 저장된 사진은 건너뛴다.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
import logging
import math
import time
from dataclasses import asdict
from pathlib import Path
from typing import Protocol

import numpy as np

from score.domain.photo import PhotoAnalysis, PhotoRef
from score.repository import connection

log = logging.getLogger(__name__)

#: 워커 쓰기(1단계 `write_claimed_scores` · 2단계 `write_quality`)에서 잠긴 행(categorize 가 폴더 묶음을 쓰는 중)을 다시 시도하는
#: 횟수와 간격. 7천 장 폴더 적재는 16초 안팎이다.
WRITE_QUALITY_RETRIES = 5
WRITE_QUALITY_RETRY_SECONDS = 3.0


class Store(Protocol):
    def read_analysis(self, gallery: str) -> list[PhotoAnalysis]: ...
    def write_scores(self, gallery: str, rows: list[PhotoAnalysis],
                     clip_embeddings: tuple[list[str], np.ndarray]) -> None: ...
    def write_claimed_scores(self, gallery: str, rows: list[PhotoAnalysis],
                             clip_embeddings: tuple[list[str], np.ndarray]) -> set[str]: ...
    def write_quality(self, gallery: str, scores: dict[str, dict]) -> set[str]: ...


# ── 로컬 구현 ────────────────────────────────────────────────────────────────
#: 분석 필드 → analysis.jsonl 키. 키는 photo_analysis 컬럼 이름 그대로 — categorize 의 LocalStore 와 같은 파일 규약.
# [GLOSSARY-1 2026-09-27] 필드 이름만 용어집으로 바꾸고 파일 키는 유지한다(기존 out/ 파일 호환).
# [GLOSSARY-2 2026-09-27] 캐시 파일 키 = 필드 이름 = DB 컬럼 이름(wes V23). 이 표는 그 전에 쓴 out/ 파일을 읽을 때만 쓴다
#: (categorize 의 LocalStore 와 같은 규칙).
_OLD_ANALYSIS_KEY = {"cluster_id": "burst_id", "cluster_rank": "burst_rank", "model_version": "pipeline_version"}


def _analysis_from_cache(d: dict) -> dict:
    return {_OLD_ANALYSIS_KEY.get(k, k): v for k, v in d.items()}


class LocalStore:
    """out/v3/<갤러리 slug>/ 아래 파일. categorize 의 LocalStore 와 같은 파일 규약이라 두 CLI 를 이어 돌릴 수 있다."""

    def __init__(self, root: Path, dataset_root: Path | None = None) -> None:
        self.root = Path(root)
        self.dataset_root = Path(dataset_root) if dataset_root else None

    def preview_path(self, gallery: str, photo_id: str) -> str | None:
        if self.dataset_root is None:
            return None
        p = self.dataset_root / photo_id
        return str(p) if p.is_file() else None

    def _dir(self, gallery: str) -> Path:
        d = self.root / "v3" / gallery.replace("/", "__")
        d.mkdir(parents=True, exist_ok=True)
        return d

    def read_analysis(self, gallery: str) -> list[PhotoAnalysis]:
        p = self._dir(gallery) / "analysis.jsonl"
        if not p.exists():
            return []
        with p.open(encoding="utf-8") as f:
            return [PhotoAnalysis(**_analysis_from_cache(json.loads(line))) for line in f if line.strip()]

    def read_clip_embeddings(self, gallery: str) -> tuple[list[str], np.ndarray]:
        d = self._dir(gallery)
        ids_p, emb_p = d / "clip_embeddings_ids.json", d / "clip_embeddings.npy"
        if not (ids_p.exists() and emb_p.exists()):
            return [], np.zeros((0, 0))
        return json.loads(ids_p.read_text(encoding="utf-8")), np.load(emb_p)

    def write_scores(self, gallery: str, rows: list[PhotoAnalysis],
                     clip_embeddings: tuple[list[str], np.ndarray]) -> None:
        """score 의 필드만 덮는다 — 기존 행의 백분위·연사·임베딩 그룹은 그대로, 없던 사진은 새 행."""
        by_id = {r.photo_id: r for r in self.read_analysis(gallery)}
        stamp = datetime.now(timezone.utc).isoformat()
        for r in rows:
            r.analyzed_at = stamp
            cur = by_id.get(r.photo_id)
            if cur is None:
                by_id[r.photo_id] = r
                continue
            for f in ("subjects", "pipeline_version", "analyzed_at", "quality_scored"):
                setattr(cur, f, getattr(r, f))
            cur.sub_scores = {**cur.sub_scores, **r.sub_scores}
        self._write_rows(gallery, list(by_id.values()))

        ids, emb = clip_embeddings
        if len(ids):
            prev_ids, prev = self.read_clip_embeddings(gallery)
            merged = dict(zip(prev_ids, prev)) if len(prev_ids) else {}
            merged.update(zip(ids, emb))
            all_ids = list(merged)
            d = self._dir(gallery)
            (d / "clip_embeddings_ids.json").write_text(json.dumps(all_ids, ensure_ascii=False), encoding="utf-8")
            np.save(d / "clip_embeddings.npy", np.stack([merged[i] for i in all_ids]))

    def write_claimed_scores(self, gallery: str, rows: list[PhotoAnalysis],
                             clip_embeddings: tuple[list[str], np.ndarray]) -> set[str]:
        """로컬에는 잠금도 찜도 없다 — [write_scores] 와 같다. 쓴 사진 id 를 돌려준다."""
        self.write_scores(gallery, rows, clip_embeddings)
        return {r.photo_id for r in rows}

    def write_quality(self, gallery: str, scores: dict[str, dict]) -> set[str]:
        """2단계 화질 점수를 sub_scores 에 더하고 끝 표시를 남긴다. 없는 사진은 건너뛴다. 쓴 사진 id 를 돌려준다."""
        rows = self.read_analysis(gallery)
        for r in rows:
            if r.photo_id in scores:
                r.sub_scores = {**r.sub_scores, **scores[r.photo_id]}
                r.quality_scored = True
        self._write_rows(gallery, rows)
        return {r.photo_id for r in rows if r.photo_id in scores}

    def _write_rows(self, gallery: str, rows: list[PhotoAnalysis]) -> None:
        with (self._dir(gallery) / "analysis.jsonl").open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(asdict(r), ensure_ascii=False) + "\n")


def _jsonb(value) -> str:
    """jsonb 컬럼용 — NaN/Inf 는 JSON 표준에 없어 null 로 보낸다."""
    def clean(v):
        if isinstance(v, dict):
            return {k: clean(x) for k, x in v.items()}
        if isinstance(v, (list, tuple)):
            return [clean(x) for x in v]
        if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
            return None
        return v
    return json.dumps(clean(value), ensure_ascii=False)


# ── DB 구현 ─────────────────────────────────────────────────────────────────
class DbStore:
    """wes 공유 Postgres. id 규약: 읽을 때 str(), 쓸 때 int(). 트랜잭션은 쓰기 메서드가 배치마다 commit."""

    def __init__(self, settings, conn=None) -> None:
        self.conn = conn or connection.connect(settings)

    def read_analysis(self, gallery: str) -> list[PhotoAnalysis]:
        """재개 판정에 필요한 것만 — photo_id · pipeline_version · analyzed_at."""
        with self.conn.cursor() as cur:
            cur.execute(
                "SELECT a.photo_id, a.pipeline_version, a.analyzed_at FROM photo_analysis a JOIN photos p ON p.id = a.photo_id "
                "WHERE p.gallery_id = %s AND p.deleted_at IS NULL AND a.pipeline_version IS NOT NULL",
                (int(gallery),),
            )
            rows = cur.fetchall()
        return [PhotoAnalysis(photo_id=str(r[0]), pipeline_version=str(r[1]), analyzed_at=r[2]) for r in rows]

    def claim_batch(self, n: int, exclude: list[int] | None = None, lease_seconds: int = 120) -> list:
        """GPU 워커의 1단계 집기(#75): 임베딩은 있고 1단계 점수(`pipeline_version`)는 없는 사진 n장에 찜(`clip_claimed_at`, wes V54)을
        찍고 **곧바로 commit** 한다 — 2단계 집기([claim_quality_batch])와 같은 방식이다.

        예전에는 `FOR UPDATE` 로 잠근 채 내려받고 계산한 뒤 쓰면서 풀었다. 폴더가 1단계 끝을 기다릴 때는 괜찮았지만, 폴더를 DINOv3 뒤
        바로 만들면(wes `categorize-waits-for-score=false`) categorize 가 같은 행에 폴더 묶음을 쓰다 그 잠금을 기다렸다 — dev GPU 1대 ·
        갤러리 5개 동시에서 7,189행 적재가 1~2초 → 5~40초(wes PIPE 측정, 2026-12-03). 이제 잠금은 찜을 찍는 한 문장 동안만 쥐고 계산은
        잠금 없이 한다. 찜이 [lease_seconds] 보다 오래되면(워커가 죽음) 다시 집힌다. 결과는 [write_claimed_scores] 가 쓴다.

        여러 대가 같은 사진을 집지 않는 것은 찜 문장의 `SKIP LOCKED` 와 찜 시각 조건이 지킨다. 갤러리는 가리지 않는다(여러 대가 한
        갤러리를 나눠 먹어도 된다). photos 가 아니라 photo_analysis 에 찍는 이유: photoselect 유저에게 photos UPDATE 권한이 없다.
        `exclude` 는 이 프로세스에서 계속 실패하는 사진(독성)을 빼는 용도. `a.error IS NULL`(#85, wes V15): 실패 표시된 사진은 집지 않는다.

        출발점은 wes 의 부분 인덱스 `idx_photo_analysis_score_pending`(V54 — `pipeline_version IS NULL AND error IS NULL`)이다(wes #274 D-3).
        점수 대기 행을 사진 id 순(= 올라온 순)으로 걸으며 사진·갤러리 조건을 한 장씩 찔러 본다 — `LATERAL (… OFFSET 0)` 이 플래너가
        사진 표를 통째로 훑는 계획(merge·hash join)으로 바꾸지 못하게 막는 울타리다. 예전 `ORDER BY p.gallery_id, p.id` 는 사진 표를
        (갤러리, id) 순으로 처음부터 걸어 이미 끝난 사진을 매번 지났다 — dev 흉내에서 호출당 27,302버퍼 → 197버퍼. 비용은 점수 대기 행
        수에만 걸린다. 지워진 사진·갤러리의 대기 행은 집히지 않고 매번 지나가므로, 그런 행이 많이 남으면 그만큼 다시 느려진다."""
        with self.conn.cursor() as cur:
            cur.execute(
                """
                WITH picked AS (
                    SELECT a.photo_id
                    FROM photo_analysis a
                    CROSS JOIN LATERAL (
                        SELECT 1
                        FROM photos p
                        JOIN galleries g ON g.id = p.gallery_id
                        WHERE p.id = a.photo_id
                          AND p.preview_key IS NOT NULL AND p.deleted_at IS NULL AND g.deleted_at IS NULL
                        OFFSET 0
                    ) ok
                    WHERE a.embedding IS NOT NULL AND a.pipeline_version IS NULL AND a.error IS NULL
                      AND (a.clip_claimed_at IS NULL OR a.clip_claimed_at < now() - make_interval(secs => %s))
                      AND NOT (a.photo_id = ANY(%s))
                    ORDER BY a.photo_id
                    LIMIT %s
                    FOR UPDATE OF a SKIP LOCKED
                ), claimed AS (
                    UPDATE photo_analysis a SET clip_claimed_at = now()
                    FROM picked WHERE a.photo_id = picked.photo_id
                    RETURNING a.photo_id
                )
                SELECT p.id, p.preview_key, p.taken_at, p.camera_make, p.camera_model
                FROM claimed c JOIN photos p ON p.id = c.photo_id
                ORDER BY p.id
                """,
                (int(lease_seconds), list(exclude or []), int(n)),
            )
            rows = cur.fetchall()
        self.conn.commit()
        refs = []
        for photo_id, key, taken_at, make, model in rows:
            camera = " ".join(s.strip() for s in (make, model) if s and s.strip()) or None
            refs.append(PhotoRef(photo_id=str(photo_id), path=None, taken_at=taken_at, camera=camera, preview_key=key))
        return refs

    def rollback(self) -> None:
        self.conn.rollback()

    def commit(self) -> None:
        self.conn.commit()

    def write_errors(self, photo_ids: list[str], error: str) -> None:
        """사진 단위 결정적 실패 표시(#85, wes V15 `photo_analysis.error`) — 미리보기 없음·디코드 실패. wes 는 이 행을
        기대 장수에서 빼고, 집기는 다시 안 집는다. 행이 없을 수도 있어(폴백 Lambda 가 임베딩 전 사진을 받은 경우) UPSERT.
        commit 은 호출자가 — 워커는 배치 트랜잭션에 묶는다."""
        ids = [int(pid) for pid in photo_ids if str(pid).isdigit()]
        if not ids:
            return
        with self.conn.cursor() as cur:
            cur.executemany(
                """
                INSERT INTO photo_analysis (photo_id, error, created_at, updated_at)
                VALUES (%s, %s, now(), now())
                ON CONFLICT (photo_id) DO UPDATE SET
                    error = EXCLUDED.error, updated_at = now(), version = photo_analysis.version + 1
                """,
                [(pid, error[:80]) for pid in ids],
            )
        log.warning("photo_analysis.error=%s: %d장 %s", error, len(ids), ids[:10])

    def write_scores(self, gallery: str, rows: list[PhotoAnalysis],
                     clip_embeddings: tuple[list[str], np.ndarray]) -> None:
        """score 의 컬럼만 UPSERT — subjects · sub_scores(병합) · pipeline_version, 2단계까지 담은 행은 quality_scored_at 도
        (`PhotoAnalysis.quality_scored`). 1단계만 담은 행은 이전의 quality_scored_at 을 지우지 않는다. 찜(`clip_claimed_at`)은 지운다.
        백분위·클러스터·그룹은 categorize 의 것, embedding·embedding_model 은 embedder 의 것 — 건드리지 않는다.

        폴백 Lambda · 로컬 실행의 길이다 — 행이 아직 없을 수 있어(임베딩 전 사진) UPSERT 다. GPU 워커가 집은 사진은
        [write_claimed_scores] 로 쓴다. CLIP 벡터(`clip_embeddings`)는 받기만 하고 쓰지 않는다(wes V54 — 읽는 기능이 없다)."""
        params = [(int(r.photo_id), r.subjects, _jsonb(r.sub_scores), r.pipeline_version, bool(r.quality_scored))
                  for r in rows]
        if not params:
            return
        with self.conn.cursor() as cur:
            cur.executemany(
                """
                INSERT INTO photo_analysis
                    (photo_id, subjects, sub_scores, pipeline_version,
                     analyzed_at, quality_scored_at, created_at, updated_at)
                VALUES (%s, %s, %s::jsonb, %s, now(), CASE WHEN %s THEN now() END, now(), now())
                ON CONFLICT (photo_id) DO UPDATE SET
                    subjects = EXCLUDED.subjects, sub_scores = photo_analysis.sub_scores || EXCLUDED.sub_scores,
                    pipeline_version = EXCLUDED.pipeline_version, clip_claimed_at = NULL,
                    quality_scored_at = COALESCE(EXCLUDED.quality_scored_at, photo_analysis.quality_scored_at),
                    analyzed_at = now(), updated_at = now(), version = photo_analysis.version + 1
                """,
                params,
            )
        self.conn.commit()
        log.info("photo_analysis 점수 적재: gallery=%s %d행", gallery, len(params))

    def write_claimed_scores(self, gallery: str, rows: list[PhotoAnalysis],
                             clip_embeddings: tuple[list[str], np.ndarray] | None = None,
                             retries: int = WRITE_QUALITY_RETRIES, sleep=time.sleep) -> set[str]:
        """GPU 워커가 [claim_batch] 로 집은 사진의 1단계(또는 한 번에) 점수를 **한 문장 배치**로 쓴다 — 컬럼은 [write_scores] 와 같고,
        찜(`clip_claimed_at`)을 지운다.

        그 문장 안에서 `FOR UPDATE SKIP LOCKED` 로 지금 잠글 수 있는 행만 쓴다([write_quality] 와 같은 까닭). categorize 가 폴더 묶음을
        쓰느라 잡고 있는 행은 건너뛰고 잠시 뒤 다시 쓴다 — 기다리지 않으니 categorize 를 막지 않고, 서로를 기다리는 교착도 생기지 않는다.
        끝내 못 쓴 행은 찜이 만료된 뒤 다시 집혀 계산된다(로그로 남긴다). 행은 집기가 고른 것이라 늘 있다 — 없는 행을 만드는 일은
        [write_scores](폴백 Lambda)의 몫이다. CLIP 벡터는 받기만 하고 쓰지 않는다(wes V54). 쓴 사진 id 를 돌려준다."""
        pending = {str(r.photo_id): r for r in rows if str(r.photo_id).isdigit()}
        written: set[str] = set()
        for attempt in range(retries + 1):
            if not pending:
                break
            if attempt:
                sleep(WRITE_QUALITY_RETRY_SECONDS)
            batch = list(pending.values())
            with self.conn.cursor() as cur:
                cur.execute(
                    """
                    WITH v AS (
                        SELECT * FROM unnest(%s::bigint[], %s::text[], %s::text[], %s::text[], %s::boolean[])
                            AS v(photo_id, subjects, patch, pipeline_version, quality)
                    ), locked AS (
                        SELECT a.photo_id
                        FROM photo_analysis a JOIN v ON v.photo_id = a.photo_id
                        ORDER BY a.photo_id
                        FOR UPDATE OF a SKIP LOCKED
                    )
                    UPDATE photo_analysis a
                    SET subjects = v.subjects, sub_scores = a.sub_scores || v.patch::jsonb,
                        pipeline_version = v.pipeline_version, analyzed_at = now(),
                        quality_scored_at = CASE WHEN v.quality THEN now() ELSE a.quality_scored_at END,
                        clip_claimed_at = NULL, updated_at = now(), version = a.version + 1
                    FROM v JOIN locked l ON l.photo_id = v.photo_id
                    WHERE a.photo_id = v.photo_id
                    RETURNING a.photo_id
                    """,
                    ([int(r.photo_id) for r in batch], [r.subjects for r in batch], [_jsonb(r.sub_scores) for r in batch],
                     [r.pipeline_version for r in batch], [bool(r.quality_scored) for r in batch]),
                )
                done = {str(x[0]) for x in cur.fetchall()}
            self.conn.commit()
            written |= done
            pending = {pid: r for pid, r in pending.items() if pid not in done}
        if pending:
            log.warning("photo_analysis 점수: 잠긴 행 %d장을 쓰지 못함 — 찜 만료 뒤 다시 집힌다 %s", len(pending), list(pending)[:10])
        log.info("photo_analysis 점수 적재: gallery=%s %d행 (집은 사진)", gallery, len(written))
        return written

    def claim_quality_batch(self, n: int, exclude: list[int] | None = None, lease_seconds: int = 120) -> list:
        """2단계(화질 점수) 집기 — 찜 표시(wes V41 `quality_claimed_at`)를 찍고 **곧바로 commit** 한다(wes #274 R-2-2 방식 B).

        1단계 집기([claim_batch])는 잠근 채 계산하지만, 2단계는 그러면 안 된다: R-2-1에서 워커가 2단계 사진을 잠근 1~2초 동안
        categorize 가 같은 행에 폴더 묶음을 쓰다 기다려 7,189행 적재가 16초 → 95초(DB 시간 55%)였다. 그래서 잠금은 찜을 찍는
        한 문장 동안만 쥐고, 계산은 잠금 없이 한다. 찜이 [lease_seconds] 보다 오래되면(워커가 죽음) 다시 집힌다 — SQS 의 가시성
        시간 초과와 같은 일을 컬럼 하나로 한다. 출발은 wes 의 부분 인덱스 `idx_photo_analysis_quality_pending`(V54)이다."""
        with self.conn.cursor() as cur:
            cur.execute(
                """
                WITH picked AS (
                    SELECT a.photo_id
                    FROM photo_analysis a
                    CROSS JOIN LATERAL (
                        SELECT 1
                        FROM photos p
                        JOIN galleries g ON g.id = p.gallery_id
                        WHERE p.id = a.photo_id
                          AND p.preview_key IS NOT NULL AND p.deleted_at IS NULL AND g.deleted_at IS NULL
                        OFFSET 0
                    ) ok
                    WHERE a.pipeline_version IS NOT NULL AND a.quality_scored_at IS NULL AND a.error IS NULL
                      AND (a.quality_claimed_at IS NULL OR a.quality_claimed_at < now() - make_interval(secs => %s))
                      AND NOT (a.photo_id = ANY(%s))
                    ORDER BY a.photo_id
                    LIMIT %s
                    FOR UPDATE OF a SKIP LOCKED
                ), claimed AS (
                    UPDATE photo_analysis a SET quality_claimed_at = now()
                    FROM picked WHERE a.photo_id = picked.photo_id
                    RETURNING a.photo_id
                )
                SELECT p.id, p.preview_key, p.taken_at, p.camera_make, p.camera_model
                FROM claimed c JOIN photos p ON p.id = c.photo_id
                ORDER BY p.id
                """,
                (int(lease_seconds), list(exclude or []), int(n)),
            )
            rows = cur.fetchall()
        self.conn.commit()
        refs = []
        for photo_id, key, taken_at, make, model in rows:
            camera = " ".join(s.strip() for s in (make, model) if s and s.strip()) or None
            refs.append(PhotoRef(photo_id=str(photo_id), path=None, taken_at=taken_at, camera=camera, preview_key=key))
        return refs

    def write_quality(self, gallery: str, scores: dict[str, dict], retries: int = WRITE_QUALITY_RETRIES,
                      sleep=time.sleep) -> set[str]:
        """2단계 화질 점수를 **한 문장 배치**로 쓴다 — `sub_scores` 에 더하고(병합) quality_scored_at 을 찍고 찜을 지운다.

        그 문장 안에서 `FOR UPDATE SKIP LOCKED` 로 지금 잠글 수 있는 행만 쓴다. categorize 가 폴더 묶음을 쓰느라 잡고 있는 행은
        건너뛰고 잠시 뒤 다시 쓴다 — 기다리지 않으니 categorize 를 막지 않고, 서로를 기다리는 교착(deadlock)도 생기지 않는다.
        끝내 못 쓴 행은 찜이 만료된 뒤 다시 집혀 계산된다(로그로 남긴다). 계산에 실패한 사진은 빈 점수로 찍는다 — `error` 에 쓰면
        폴더 대상에서도 빠진다(화질 점수는 추천만 쓴다). 쓴 사진 id 를 돌려준다."""
        pending = {str(pid): patch for pid, patch in scores.items() if str(pid).isdigit()}
        written: set[str] = set()
        for attempt in range(retries + 1):
            if not pending:
                break
            if attempt:
                sleep(WRITE_QUALITY_RETRY_SECONDS)
            ids = [int(pid) for pid in pending]
            patches = [_jsonb(pending[str(pid)]) for pid in ids]
            with self.conn.cursor() as cur:
                cur.execute(
                    """
                    WITH v AS (
                        SELECT * FROM unnest(%s::bigint[], %s::text[]) AS v(photo_id, patch)
                    ), locked AS (
                        SELECT a.photo_id
                        FROM photo_analysis a JOIN v ON v.photo_id = a.photo_id
                        ORDER BY a.photo_id
                        FOR UPDATE OF a SKIP LOCKED
                    )
                    UPDATE photo_analysis a
                    SET sub_scores = a.sub_scores || v.patch::jsonb, quality_scored_at = now(), quality_claimed_at = NULL,
                        updated_at = now(), version = a.version + 1
                    FROM v JOIN locked l ON l.photo_id = v.photo_id
                    WHERE a.photo_id = v.photo_id
                    RETURNING a.photo_id
                    """,
                    (ids, patches),
                )
                done = {str(r[0]) for r in cur.fetchall()}
            self.conn.commit()
            written |= done
            pending = {pid: patch for pid, patch in pending.items() if pid not in done}
        if pending:
            log.warning("photo_analysis 화질 점수: 잠긴 행 %d장을 쓰지 못함 — 찜 만료 뒤 다시 집힌다 %s", len(pending), list(pending)[:10])
        log.info("photo_analysis 화질 점수 적재: gallery=%s %d행", gallery, len(written))
        return written
