"""DbStore — 갤러리 한 번 읽기(한 쿼리) · 대표 사진 배치 다운로드 · S3 풀 크기."""

from __future__ import annotations

import re

import numpy as np
import pytest

from categorize.config.settings import PIPELINE_VERSION, Settings
from categorize.domain.analysis import ConceptAssignment
from categorize.repository.analysis import PREVIEW_DOWNLOAD_WORKERS, DbStore
from categorize.repository.storage import PreviewStorage
from tests.db_fakes import JobConn, RowConn


def _db_store(tmp_path, conn, bucket=None):
    settings = Settings(out_root=tmp_path, dataset_root=tmp_path, work_dir=tmp_path / "work", s3_bucket=bucket)
    return DbStore(settings, connection=conn)


def test_db_store_read_gallery_is_one_query(tmp_path):
    """분석 행 + DINOv3 를 한 SELECT 로. pipeline_version 없는 행은 벡터만 남고 행 목록에서 빠진다.
    CLIP 벡터는 읽지 않는다 — 폴더는 DINOv3 만 쓰고, score 는 wes V54 부터 저장하지 않는다."""
    e = np.ones(4, dtype=np.float32)
    conn = RowConn(rows=[
        (11, "couple", 50.0, 50.0, {"technical_score": 0.5}, -1, 0, -1, PIPELINE_VERSION, e, "dinov3", True),
        (12, "unknown", 50.0, 50.0, None, -1, 0, -1, None, e, "dinov3", False),          # 임베딩만, 점수 아직
    ])
    data = _db_store(tmp_path, conn).read_gallery("7")

    assert len(conn.executed) == 1
    sql, params = conn.executed[0]
    assert params == (7,)
    assert "a.embedding" in sql and "clip_embedding" not in sql and "JOIN photos" in sql
    assert [r.photo_id for r in data.rows] == ["11"]
    assert data.rows[0].sub_scores == {"technical_score": 0.5}
    assert set(data.embeddings) == {"11", "12"} and data.clip_embeddings == {}


def test_db_store_read_gallery_reads_vectors_in_binary(tmp_path):
    """벡터 두 종을 텍스트로 받으면 파싱이 읽기의 대부분이다(#274 R-2-2 8~11초) — 바이너리 커서로 읽는다."""
    conn = RowConn(rows=[])
    _db_store(tmp_path, conn).read_gallery("7")

    assert conn.binary == [True]


def test_db_store_read_gallery_rejects_mixed_embedding_models(tmp_path):
    e = np.ones(4, dtype=np.float32)
    conn = RowConn(rows=[
        (11, "couple", 50.0, 50.0, {}, -1, 0, -1, PIPELINE_VERSION, e, "dinov3", True),
        (12, "couple", 50.0, 50.0, {}, -1, 0, -1, PIPELINE_VERSION, e, "dinov2", True),
    ])
    with pytest.raises(RuntimeError, match="embedding_model"):
        _db_store(tmp_path, conn).read_gallery("7")


def test_db_store_preview_paths_batches_select_and_downloads_concurrently(tmp_path, monkeypatch):
    """preview_key 는 SELECT 한 번(ANY), 다운로드는 스레드풀 — 사진 수만큼 왕복하지 않는다."""
    import threading
    import time as _time

    conn = RowConn(rows=[(11, "previews/a.jpg"), (12, "previews/b.jpg"), (13, "previews/c.jpg")])
    store = _db_store(tmp_path, conn, bucket="bkt")
    seen_threads: set[int] = set()
    lock = threading.Lock()

    class _FakeStorage:
        def download(self, key, dest):
            with lock:
                seen_threads.add(threading.get_ident())
            _time.sleep(0.05)                      # 겹쳐 돌면 세 건이 0.15초가 아니라 ~0.05초
            if key.endswith("c.jpg"):
                raise OSError("no such key")
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(b"jpeg")
            return dest

    store._storage = _FakeStorage()
    started = _time.monotonic()
    paths = store.preview_paths("7", ["11", "12", "13"])
    elapsed = _time.monotonic() - started

    assert len(conn.executed) == 1
    sql, params = conn.executed[0]
    assert "ANY(%s)" in sql and params == ([11, 12, 13],)
    assert set(paths) == {"11", "12"}                     # 실패한 13 은 빠진다
    assert len(seen_threads) > 1 and elapsed < 0.14

    # 이미 받아 둔 파일은 SELECT 도 다운로드도 없이 돌려준다
    again = store.preview_paths("7", ["11", "12"])
    assert again == paths and len(conn.executed) == 1


def test_preview_storage_pool_matches_download_workers(monkeypatch):
    """풀이 스레드 수보다 작으면 urllib3 가 'Connection pool is full' 을 찍는다(#109) — DbStore 는 PREVIEW_DOWNLOAD_WORKERS 를 그대로 넘긴다."""
    monkeypatch.setenv("AWS_DEFAULT_REGION", "ap-northeast-2")     # 클라이언트 생성만 — 자격·네트워크 없음
    pooled = PreviewStorage("bkt", max_concurrency=PREVIEW_DOWNLOAD_WORKERS)
    assert pooled._client._client_config.max_pool_connections == PREVIEW_DOWNLOAD_WORKERS == 16
    assert PreviewStorage("bkt")._client._client_config.max_pool_connections == 10   # 기본값은 boto 기본(10) 아래로 안 내려간다


# [GLOSSARY-2 2026-09-27] wes V23 뒤로 필드 이름 = 컬럼 이름이다 — 1층 concept_name, 2층 detail_name.
def test_write_assignments_writes_layers_to_same_named_columns(tmp_path):
    """1층 이름은 concept_name, 2층 이름은 detail_name. proposed_concept_name · clip_concept_name 은 더 쓰지 않는다(NULL).
    needs_review 도 쓰지 않는다 — 컬럼 기본값(false)이 들어간다. wes 는 읽지 않고 컬럼 삭제는 wes 가 한다."""
    conn = JobConn()
    row = ConceptAssignment(embed_group_id=4, concept_name="블랙 스튜디오", detail_name="촛불",
                            confidence=0.9, assigned_by="vlm")
    _db_store(tmp_path, conn).write_assignments("7", 3, [row])

    sql, params = conn.executed[0]
    cols = [c.strip() for c in re.search(r"INSERT INTO concept_assignments \((.*?)\)", sql).group(1).split(",")]
    written = dict(zip(cols, params[0]))
    assert written["concept_name"] == "블랙 스튜디오"
    assert written["detail_name"] == "촛불"
    assert "proposed_concept_name" not in cols and "clip_concept_name" not in cols
    assert "needs_review" not in sql
    assert (written["job_id"], written["gallery_id"], written["embed_group_id"]) == (3, 7, 4)
    assert conn.commits == 1


def test_write_assignments_stamps_commit_time_not_transaction_start(tmp_path):
    """now()는 트랜잭션 시작(이름 짓기 전)이라 측정이 9~10초 어긋났다 — 배정 시각은 clock_timestamp()."""
    conn = JobConn()
    row = ConceptAssignment(embed_group_id=4, concept_name="a", detail_name="b", confidence=0.9, assigned_by="vlm")
    _db_store(tmp_path, conn).write_assignments("7", 3, [row])

    sql, _ = conn.executed[0]
    assert "now()" not in sql and sql.count("clock_timestamp()") == 3


def test_read_gallery_marks_quality_scored_from_column_or_old_technical_score(tmp_path):
    """화질 점수 끝 = quality_scored_at 이 있거나 옛 score 가 한 번에 쓴 technical_score 가 있다(배포 순서가 섞여도 옛 점수를 읽는다)."""
    e = np.ones(4, dtype=np.float32)
    conn = RowConn(rows=[
        (11, "couple", None, None, {}, None, None, None, PIPELINE_VERSION, e, "dinov3", False),
    ])
    data = _db_store(tmp_path, conn).read_gallery("7")

    sql, _ = conn.executed[0]
    assert "a.quality_scored_at IS NOT NULL" in sql and "a.sub_scores->>'technical_score' IS NOT NULL" in sql
    row = data.rows[0]
    assert row.quality_scored is False
    assert (row.technical_pct, row.burst_rank, row.embed_group_id, row.burst_id) == (None, None, -1, -1)


def test_write_groups_without_ranks_writes_null_and_merges_only_rank_keys(tmp_path):
    """sub_scores 는 score 와 나눠 쓴다 — 통째로 덮지 않고 categorize 의 키만 지우고 붙인다(wes #274 2물결)."""
    from categorize.domain.analysis import PhotoAnalysis

    conn = JobConn()
    row = PhotoAnalysis(photo_id="11", sub_scores={"technical_score": 0.4}, burst_id=2, embed_group_id=5)
    _db_store(tmp_path, conn).write_groups("7", [row])

    sql, params = conn.executed[0]
    assert "sub_scores = (sub_scores - 'sharpness_pct' - 'rank_reason' - 'reco_base' - 'reco_cut') || %s::jsonb" in sql
    assert params[0] == (None, None, "{}", 2, None, 5, 11)


def test_write_ranks_touches_only_rank_columns_of_grouped_rows(tmp_path):
    from categorize.domain.analysis import PhotoAnalysis

    conn = JobConn()
    row = PhotoAnalysis(photo_id="11", technical_pct=80.0, aesthetic_pct=60.0, burst_rank=0,
                        sub_scores={"technical_score": 0.4, "sharpness_pct": 70.0, "rank_reason": "single"},
                        burst_id=2, embed_group_id=5)
    _db_store(tmp_path, conn).write_ranks("7", [row])

    sql, params = conn.executed[0]
    assert "embed_group_id = %s" not in sql and "burst_id = %s" not in sql
    assert "WHERE photo_id = %s AND embed_group_id IS NOT NULL" in sql
    assert params[0] == (80.0, 60.0, '{"sharpness_pct": 70.0, "rank_reason": "single"}', 0, 11)
    assert conn.commits == 1


def test_write_ranks_carries_reco_base_when_the_row_has_it(tmp_path):
    from categorize.domain.analysis import PhotoAnalysis

    conn = JobConn()
    row = PhotoAnalysis(photo_id="11", technical_pct=80.0, aesthetic_pct=60.0, burst_rank=0, burst_id=2, embed_group_id=5,
                        sub_scores={"eye_blink": 0.1, "sharpness_pct": 70.0, "rank_reason": "face", "reco_base": 91.5})
    _db_store(tmp_path, conn).write_ranks("7", [row])

    assert conn.executed[0][1][0][2] == '{"sharpness_pct": 70.0, "rank_reason": "face", "reco_base": 91.5}'
