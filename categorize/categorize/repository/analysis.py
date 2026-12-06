"""DB 저장소 — `photo_analysis` 와 `concept_assignments` 중 categorize 가 읽고 쓰는 부분.

읽기: `read_gallery` **한 쿼리** — score 의 원점수·subjects·CLIP 1층 라벨(sub_scores)과 embedder 의 embedding(DINOv3) 을 한 번에.
그룹화와 naming 이 같은 결과를 나눠 쓰므로 갤러리당 한 번만 읽는다(7천 장이면 벡터 22MB). CLIP 벡터(clip_embedding)는 읽지 않는다 —
폴더(1층 · 2층 · 연사)는 DINOv3 만 쓰고(#175), score 는 wes V54 부터 벡터를 저장하지 않는다.
쓰기: `write_groups`(technical_pct · aesthetic_pct · sub_scores · burst_id · burst_rank · embed_group_id — UPDATE,
행은 score 가 만들어 두었다), `write_ranks`(rank 모드 — 백분위·순위만)와 `write_assignments`(concept_assignments, job_id 에 매달림).
`sub_scores` 는 score 와 키를 나눠 쓰므로 통째로 덮지 않고 categorize 의 키(`sharpness_pct` · `rank_reason`)만 갈아 끼운다(wes #274 2물결) —
덮으면 화질 점수(score 2단계)가 그 사이에 쓴 `technical_score` 등이 지워진다.
subjects · pipeline_version 은 score 의 것, embedding · embedding_model 은 embedder 의 것 — 건드리지 않는다.
photo_ratings · photo_selection_items 는 읽지도 않는다(CLAUDE.md).

레코드와 `Store` 프로토콜은 domain/analysis.py, 로컬 파일 구현은 repository/local.py.
"""

from __future__ import annotations

import json
import logging
import math
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from categorize.domain.analysis import ConceptAssignment, GalleryRead, PhotoAnalysis

log = logging.getLogger(__name__)

#: 대표 사진 S3 다운로드 동시 수. Lambda 의 네트워크·/tmp 에 부담 없는 크기다.
PREVIEW_DOWNLOAD_WORKERS = 16

#: categorize 가 `sub_scores` 에 쓰는 키. 쓸 때 이 키들만 지우고 새 값을 병합한다 — 나머지 키는 score 의 것이다.
RANK_SUB_SCORE_KEYS = ("sharpness_pct", "rank_reason", "reco_base", "reco_cut")

#: 화질 점수(score 2단계)가 끝났나. 2단계를 나눈 뒤의 score 는 `quality_scored_at` 을 찍고, 그 전의 score 는 한 번에 계산해
#: `technical_score` 를 남겼다 — 둘 중 하나면 끝난 것이다(배포 순서가 섞여도 옛 점수를 "없음"으로 읽지 않는다).
_QUALITY_SCORED_SQL = "(a.quality_scored_at IS NOT NULL OR a.sub_scores->>'technical_score' IS NOT NULL)"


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


#: `sub_scores` 병합 — categorize 의 키만 지우고 새 값을 붙인다. 순위가 없는 행은 빈 객체가 붙어 옛 순위 키만 지워진다.
_MERGE_RANK_KEYS = "(sub_scores - " + " - ".join(f"'{k}'" for k in RANK_SUB_SCORE_KEYS) + ") || %s::jsonb"


def _pct(value: float | None) -> float | None:
    return None if value is None else float(value)


def _int_or_none(value: int | None) -> int | None:
    return None if value is None else int(value)


def _rank_patch(row: PhotoAnalysis) -> str:
    """categorize 가 쓰는 `sub_scores` 키만 담은 jsonb. 순위가 없으면 빈 객체."""
    if row.technical_pct is None:
        return "{}"
    return _jsonb({k: row.sub_scores[k] for k in RANK_SUB_SCORE_KEYS if k in row.sub_scores})


class DbStore:
    """wes 공유 Postgres. id 규약: 읽을 때 str(), 쓸 때 int()."""

    # [GLOSSARY-2 2026-09-27] wes V23 으로 컬럼 이름이 필드 이름과 같아져 1단계의 필드→컬럼 대응(_COLUMN)을 지웠다.
    ANALYSIS_FIELDS = (
        "subjects", "technical_pct", "aesthetic_pct", "sub_scores",
        "burst_id", "burst_rank", "embed_group_id", "pipeline_version",
    )

    def __init__(self, settings, connection=None) -> None:
        from categorize.repository import connection as connection_mod
        self.conn = connection or connection_mod.connect(settings)
        self._settings = settings
        self._storage = None

    def preview_paths(self, gallery: str, photo_ids: list[str]) -> dict[str, str]:
        """naming 대표 사진용 — work_dir 에 있으면 그것, 없으면 S3 에서 받는다(갤러리당 수십~수백 장).

        preview_key 는 SELECT 한 번으로 모아 받고, 다운로드는 스레드풀로 겹친다. 사진마다 SELECT + GET 을 직렬로 하면
        대표 240장에 10~25초가 들었다 — 왕복 지연이 곧 시간이라 병렬이 답이다. 실패한 사진은 결과에서 빠질 뿐이다."""
        return dict(self.iter_preview_paths(gallery, photo_ids))

    def iter_preview_paths(self, gallery: str, photo_ids: list[str]) -> Iterator[tuple[str, str]]:
        """preview_paths 와 같은 사진을 받는 대로 (사진, 경로) 하나씩 내놓는다 — 받기와 그 뒤 계산(1층 타일)을 겹치려고.
        이미 있는 파일이 먼저, 나머지는 다운로드가 끝난 순서. 실패한 사진은 나오지 않는다."""
        dest_dir = Path(self._settings.work_dir) / str(gallery)
        need: list[str] = []
        for pid in photo_ids:
            dest = dest_dir / f"{pid}.jpg"
            if dest.is_file() and dest.stat().st_size > 0:
                yield pid, str(dest)
            else:
                need.append(pid)
        if not need or not self._settings.s3_bucket:
            log.info("[timing] 미리보기: 요청 %d장 · 모두 이미 있음", len(photo_ids))
            return
        t_sel = time.monotonic()
        with self.conn.cursor() as cur:
            cur.execute(
                "SELECT id, preview_key FROM photos WHERE id = ANY(%s) AND deleted_at IS NULL AND preview_key IS NOT NULL",
                ([int(pid) for pid in need],),
            )
            keys = {str(photo_id): key for photo_id, key in cur.fetchall()}
        t_get = time.monotonic()
        if not keys:
            return
        if self._storage is None:
            from categorize.repository.storage import PreviewStorage
            self._storage = PreviewStorage(self._settings.s3_bucket, max_concurrency=PREVIEW_DOWNLOAD_WORKERS)
        storage = self._storage

        def fetch(pid: str) -> tuple[str, str | None]:
            try:
                return pid, str(storage.download(keys[pid], dest_dir / f"{pid}.jpg"))
            except Exception as exc:  # noqa: BLE001
                log.warning("미리보기 내려받기 실패 photo=%s: %s", pid, exc)
                return pid, None

        with ThreadPoolExecutor(max_workers=min(PREVIEW_DOWNLOAD_WORKERS, len(keys))) as pool:
            for done in as_completed([pool.submit(fetch, pid) for pid in keys]):
                pid, path = done.result()
                if path is not None:
                    yield pid, path
        log.info("[timing] 미리보기: 요청 %d장 · 이미 있음 %d · 경로 SELECT %.2fs · S3 받기 %d장 %.2fs",
                 len(photo_ids), len(photo_ids) - len(need), t_get - t_sel, len(keys), time.monotonic() - t_get)

    # ── analysis + vectors ──
    def read_gallery(self, gallery: str, require_score: bool = True) -> GalleryRead:
        """분석 행과 DINOv3 벡터를 **한 쿼리**로. embedding_model 이 섞여 있으면 실패한다 — 다른 공간의 코사인은 무의미."""
        cols = ", ".join(f"a.{f}" for f in self.ANALYSIS_FIELDS)
        # 바이너리로 받는다 — 텍스트면 7천 장 × 768차원(그때는 CLIP 까지 2종, ≈ 1,100만 개 수)을 문자열로 보내고 파이썬에서 다시 풀어
        # 읽기 8~11초의 대부분이 됐다(R-2-2). 바이너리는 같은 값을 ≈ 1/10 시간에(로컬 1.04 → 0.10초, #274).
        with self.conn.cursor(binary=True) as cur:
            cur.execute(
                f"SELECT a.photo_id, {cols}, a.embedding, a.embedding_model, {_QUALITY_SCORED_SQL} "
                "FROM photo_analysis a JOIN photos p ON p.id = a.photo_id "
                "WHERE p.gallery_id = %s AND p.deleted_at IS NULL "
                "ORDER BY p.display_order, p.id",
                (int(gallery),),
            )
            raw = cur.fetchall()
        rows: list[PhotoAnalysis] = []
        embeddings: dict[str, np.ndarray] = {}
        models: set[str] = set()
        n_cols = len(self.ANALYSIS_FIELDS)
        for r in raw:
            photo_id = str(r[0])
            embedding, embedding_model, quality_scored = r[1 + n_cols], r[2 + n_cols], r[3 + n_cols]
            if embedding is not None:
                embeddings[photo_id] = np.asarray(embedding, dtype=np.float32)
                models.add(str(embedding_model))
            d = dict(zip(("photo_id",) + self.ANALYSIS_FIELDS, r[:1 + n_cols]))
            if d["pipeline_version"] is None and require_score:   # 점수 없이 폴더를 만들 때(wes requireScore=false)는 벡터만 있어도 읽는다
                continue
            d["photo_id"] = photo_id
            d["sub_scores"] = dict(d["sub_scores"] or {})
            if d["embed_group_id"] is None:
                d["embed_group_id"] = -1
            if d["burst_id"] is None:
                d["burst_id"] = -1
            rows.append(PhotoAnalysis(**d, quality_scored=bool(quality_scored)))
        if len(models) > 1:
            raise RuntimeError(
                f"gallery {gallery}: embedding_model이 섞여 있다 {sorted(models)} — "
                "임베더 force 재실행으로 한 모델로 맞춘 뒤 분석하라")
        return GalleryRead(rows=rows, embeddings=embeddings, clip_embeddings={})

    def write_groups(self, gallery: str, rows: list[PhotoAnalysis]) -> None:
        """CATEGORIZE 의 컬럼만 UPDATE — 행은 score 가 만들어 두었다. 순위가 없으면(화질 점수가 덜 참) 백분위·순위는 NULL 로 둔다."""
        params = [(_pct(r.technical_pct), _pct(r.aesthetic_pct), _rank_patch(r),
                   int(r.burst_id), _int_or_none(r.burst_rank), int(r.embed_group_id), int(r.photo_id))
                  for r in rows]
        if not params:
            return
        with self.conn.cursor() as cur:
            cur.executemany(
                f"""
                UPDATE photo_analysis
                SET technical_pct = %s, aesthetic_pct = %s, sub_scores = {_MERGE_RANK_KEYS},
                    burst_id = %s, burst_rank = %s, embed_group_id = %s,
                    analyzed_at = now(), updated_at = now(), version = version + 1
                WHERE photo_id = %s
                """,
                params,
            )
        self.conn.commit()
        log.info("photo_analysis 그룹 적재: gallery=%s %d행 (순위 %s)", gallery, len(params),
                 "있음" if rows and rows[0].technical_pct is not None else "없음")

    def write_ranks(self, gallery: str, rows: list[PhotoAnalysis]) -> None:
        """rank 모드 — 백분위·연사 대표 순위만. 그룹·연사 묶음·이름은 full 이 정한 그대로다(그룹 없는 행은 건드리지 않는다)."""
        params = [(_pct(r.technical_pct), _pct(r.aesthetic_pct), _rank_patch(r), _int_or_none(r.burst_rank), int(r.photo_id))
                  for r in rows]
        if not params:
            return
        with self.conn.cursor() as cur:
            cur.executemany(
                f"""
                UPDATE photo_analysis
                SET technical_pct = %s, aesthetic_pct = %s, sub_scores = {_MERGE_RANK_KEYS}, burst_rank = %s,
                    analyzed_at = now(), updated_at = now(), version = version + 1
                WHERE photo_id = %s AND embed_group_id IS NOT NULL
                """,
                params,
            )
        self.conn.commit()
        log.info("photo_analysis 순위 적재: gallery=%s %d행", gallery, len(params))

    # ── assignments ──
    def write_assignments(self, gallery: str, job_id: int | None,
                          rows: list[ConceptAssignment]) -> None:
        """naming 의 배정을 잡에 매달아 INSERT. 같은 잡의 재실행은 UPSERT 로 덮는다.

        잡이 없으면(CLI 확인용 실행) 저장하지 않는다 — concept_assignments 는 job_id 에 매달리고, wes 는 최신 잡의
        배정을 읽는다. 이름은 로그·결과 payload 로만 남는다.

        시각은 `clock_timestamp()` — `now()`는 트랜잭션 시작(이름 짓기 전 preview_key 조회)이라 실제 커밋보다 9~10초
        이르게 찍혀, 부하 측정 타임라인이 categorize 몫을 wes 몫으로 잘못 읽었다(#274 R-2-2).

        `needs_review` 는 쓰지 않는다 — 컬럼 기본값(false)이 들어간다. wes 가 V34 에서 읽기를 멈췄고 컬럼 삭제는 wes 가 한다."""
        if job_id is None:
            log.warning("gallery %s: 잡이 없어 배정 %d그룹을 저장하지 않는다 (--job-id 가 있어야 concept_assignments 에 남는다)",
                        gallery, len(rows))
            return
        params = [
            (
                int(job_id), int(gallery), int(r.embed_group_id), r.concept_name,
                r.detail_name, float(r.confidence), r.assigned_by,
            )
            for r in rows
        ]
        with self.conn.cursor() as cur:
            cur.executemany(
                """
                INSERT INTO concept_assignments
                    (job_id, gallery_id, embed_group_id, concept_name,
                     detail_name, confidence, assigned_by,
                     created_at, updated_at)
                VALUES (%s, %s, %s, %s, %s, %s, %s, clock_timestamp(), clock_timestamp())
                ON CONFLICT (job_id, embed_group_id) DO UPDATE SET
                    concept_name = EXCLUDED.concept_name,
                    detail_name = EXCLUDED.detail_name, confidence = EXCLUDED.confidence,
                    assigned_by = EXCLUDED.assigned_by,
                    updated_at = clock_timestamp(), version = concept_assignments.version + 1
                """,
                params,
            )
        self.conn.commit()
        log.info("concept_assignments 적재: gallery=%s job=%s %d그룹", gallery, job_id, len(params))
