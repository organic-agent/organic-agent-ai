"""score 단위 테스트 — 합성 데이터로 재개·배치 쓰기·데드라인 정지·LocalStore 컬럼 경계·handler 규칙을 돈다.
모델 없음(torch 러너는 가짜). DB 는 붙지 않는다."""

from __future__ import annotations

import ast
from dataclasses import replace
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from score.config.settings import PIPELINE_VERSION, MODULE_ROOT, Knobs, Settings
from score.controller import handler
from score.domain.photo import PhotoAnalysis, PhotoRef
from score.repository.store import LocalStore
from score.service import job, pipeline


def _unit(v):
    v = np.asarray(v, dtype=np.float32)
    return v / np.linalg.norm(v)


class _FakeLaion:
    """CLIP 흉내 — 이미지·텍스트 모두 32차원 단위 벡터. torch 없음."""

    def __init__(self, dim=32, seed=7):
        self.rng = np.random.default_rng(seed)
        self.dim = dim
        self.embed_calls = 0
        self.batch_sizes = []

    def embed(self, source):
        self.embed_calls += 1
        return _unit(self.rng.normal(size=self.dim))

    def embed_batch(self, sources):
        self.batch_sizes.append(len(sources))
        return np.stack([self.embed(s) for s in sources])

    def prepare(self, source):
        return source

    def embed_prepared(self, tensors):
        return self.embed_batch(tensors)

    def embed_texts(self, prompts):
        return np.stack([_unit(self.rng.normal(size=self.dim)) for _ in prompts])

    def score_from_embedding(self, emb):
        return 5.5


class _FakeArniqa:
    def __init__(self, long_edge=None):
        self.long_edge = long_edge
        self.seen = []
        self.batch_sizes = []

    def score(self, source):
        self.seen.append(source)
        return {"technical_score": 0.6}

    def score_batch(self, sources):
        self.batch_sizes.append(len(sources))
        return [self.score(s) for s in sources]

    def prepare(self, source):
        return source

    def score_prepared(self, tensors):
        return self.score_batch(tensors)


def _fake_module(monkeypatch, name: str, module: types.ModuleType) -> None:
    """`sys.modules[name]` 과 부모 패키지의 속성을 함께 바꾼다 — `from score.service import classical` 은 부모 속성을 먼저 본다."""
    import importlib

    parent, _, attr = name.rpartition(".")
    monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(importlib.import_module(parent), attr, module, raising=False)


@pytest.fixture
def fake_runners(monkeypatch):
    """pipeline.run 이 함수 안에서 import 하는 torch 러너·classical 을 가짜로 바꾼다."""
    laion = _FakeLaion()
    runners = types.ModuleType("score.infrastructure.runners")
    runners.LaionRunner = lambda **kw: laion
    laion.arniqa = _FakeArniqa()

    def make_arniqa(**kw):
        laion.arniqa.long_edge = kw.get("long_edge")
        return laion.arniqa

    runners.ArniqaRunner = make_arniqa
    classical = types.ModuleType("score.service.classical")
    classical.measure = lambda source: {"sharpness": 100.0, "highlight_clip": 0.0, "shadow_clip": 0.0, "mean_luma": 120.0}
    _fake_module(monkeypatch, "score.infrastructure.runners", runners)
    _fake_module(monkeypatch, "score.service.classical", classical)
    # 얼굴 러너(#164)는 모델 파일을 받으므로 기본은 없음 — 얼굴 값을 보는 테스트가 가짜를 끼운다.
    monkeypatch.setattr(pipeline, "_load_face", lambda enabled: None)
    return laion


def _world(tmp_path, n=12):
    """사진 n 장 JPEG + 그중 절반은 이미 점수·CLIP 이 있는 LocalStore."""
    img_root = tmp_path / "dataset"
    img_root.mkdir()
    ids = [f"p{i:02d}.jpg" for i in range(n)]
    for pid in ids:
        Image.new("RGB", (32, 32), (200, 180, 160)).save(img_root / pid)
    store = LocalStore(tmp_path / "out", dataset_root=img_root)
    scored = ids[: n // 2]
    rows = [PhotoAnalysis(photo_id=pid, subjects="couple", technical_pct=77.0, burst_id=3, embed_group_id=5,
                          sub_scores={"technical_score": 0.5},
                          pipeline_version=PIPELINE_VERSION) for pid in scored]
    store.write_scores("g", rows, (scored, np.stack([_unit(np.ones(32) + i) for i in range(len(scored))])))
    refs = [PhotoRef(photo_id=pid, path=str(img_root / pid)) for pid in ids]
    settings = Settings(out_root=tmp_path / "out", dataset_root=img_root, knobs=Knobs(write_batch=4))
    return store, refs, scored, settings


# ── pipeline ──────────────────────────────────────────────────────────────────
def test_skips_scored_photos_and_stores_sub_scores(tmp_path, fake_runners):
    store, refs, scored, settings = _world(tmp_path)

    result = pipeline.run(store, "g", refs, settings)

    assert result["skipped"] == len(scored) and result["processed"] == len(refs) - len(scored)
    assert fake_runners.embed_calls == len(refs) - len(scored)
    assert result["stopped"] is False and result["remaining"] == 0
    back = {r.photo_id: r for r in store.read_analysis("g")}
    new = back[refs[-1].photo_id]
    assert new.pipeline_version == PIPELINE_VERSION
    assert "technical_score" in new.sub_scores and "sharpness" in new.sub_scores
    ids, C = store.read_clip_embeddings("g")
    assert set(ids) == {r.photo_id for r in refs} and C.shape[0] == len(refs)

    # force 면 전부 다시.
    assert pipeline.run(store, "g", refs, settings, force=True)["processed"] == len(refs)


def test_write_scores_keeps_categorize_columns(tmp_path, fake_runners):
    store, refs, scored, settings = _world(tmp_path)
    before = {r.photo_id: (r.technical_pct, r.burst_id, r.embed_group_id) for r in store.read_analysis("g")}
    assert all(v == (77.0, 3, 5) for v in before.values())

    pipeline.run(store, "g", refs, settings, force=True)

    after = {r.photo_id: r for r in store.read_analysis("g")}
    for pid, (pct, cid, gid) in before.items():
        # score 의 쓰기는 백분위·연사·그룹(categorize 의 컬럼)을 건드리지 않는다
        assert (after[pid].technical_pct, after[pid].burst_id, after[pid].embed_group_id) == (pct, cid, gid)
        assert after[pid].subjects in ("bride", "groom", "couple", "group", "unknown")


def test_writes_in_batches_and_stops_at_deadline(tmp_path, fake_runners):
    store, refs, scored, settings = _world(tmp_path, n=12)   # 12 장 전부 대상(force), 배치 4
    clock = {"left": 1000.0}

    def remaining():
        clock["left"] -= 500   # 배치마다 500s 씩 사라진다 → 두 번째 경계에서 예산(60s+배치) 미달
        return clock["left"]

    result = pipeline.run(store, "g", refs, settings, force=True, remaining_seconds=remaining)

    assert result["stopped"] is True
    assert result["processed"] % settings.knobs.write_batch == 0 and 0 < result["processed"] < len(refs)
    assert result["remaining"] == len(refs) - result["processed"]
    # 멈추기 전 배치는 이미 저장돼 있다 — 다시 부르면 그만큼 건너뛴다
    again = pipeline.run(store, "g", refs, settings)
    assert again["skipped"] == result["processed"]


def test_no_deadline_without_callback(tmp_path, fake_runners):
    store, refs, _, settings = _world(tmp_path)
    result = pipeline.run(store, "g", refs, settings, force=True)
    assert result["stopped"] is False and result["processed"] == len(refs)


def test_clip_runs_in_batches_and_runners_share_one_decoded_image(tmp_path, fake_runners):
    store, refs, _, settings = _world(tmp_path, n=12)
    settings = Settings(out_root=settings.out_root, dataset_root=settings.dataset_root,
                        knobs=Knobs(write_batch=4, clip_batch=5, arniqa_long_edge=640))

    result = pipeline.run(store, "g", refs, settings, force=True)

    assert result["processed"] == 12 and fake_runners.batch_sizes == [5, 5, 2]
    # ARNIQA 는 경로가 아니라 이미 디코드된 PIL 이미지를 받고, 손잡이의 해상도를 넘겨받는다
    assert all(isinstance(x, Image.Image) for x in fake_runners.arniqa.seen)
    assert fake_runners.arniqa.long_edge == 640


def test_broken_photo_fails_alone_inside_a_batch(tmp_path, fake_runners):
    store, refs, scored, settings = _world(tmp_path, n=8)
    broken = refs[-1]                                # 아직 점수가 없는 쪽에서 하나를 깨뜨린다
    Path(broken.path).write_bytes(b"not a jpeg")

    result = pipeline.run(store, "g", refs, settings, force=True)

    assert result["failed"] == [broken.photo_id] and result["processed"] == 7
    assert fake_runners.batch_sizes == [7]          # 깨진 장은 디코드에서 빠지고 나머지 7장이 한 묶음
    ids, _ = store.read_clip_embeddings("g")
    assert broken.photo_id not in ids and len(ids) == 7


def test_batch_failure_falls_back_to_single_embeds(tmp_path, fake_runners):
    store, refs, _, settings = _world(tmp_path, n=6)

    def boom(sources):
        fake_runners.batch_sizes.append(len(sources))
        raise RuntimeError("batch oom")

    fake_runners.embed_batch = boom
    result = pipeline.run(store, "g", refs, settings, force=True)

    assert result["processed"] == 6 and result["failed"] == []
    assert fake_runners.embed_calls == 6


def test_arniqa_runs_in_batches_and_falls_back_alone(tmp_path, fake_runners):
    store, refs, _, settings = _world(tmp_path, n=10)
    settings = Settings(out_root=settings.out_root, dataset_root=settings.dataset_root,
                        knobs=Knobs(write_batch=4, clip_batch=8, arniqa_batch=3))

    result = pipeline.run(store, "g", refs, settings, force=True)

    assert result["processed"] == 10 and fake_runners.arniqa.batch_sizes == [3, 3, 2, 2]

    fake_runners.arniqa.batch_sizes.clear()
    fake_runners.arniqa.seen.clear()

    def boom(sources):
        fake_runners.arniqa.batch_sizes.append(len(sources))
        raise RuntimeError("batch oom")

    fake_runners.arniqa.score_prepared = boom
    result = pipeline.run(store, "g", refs, settings, force=True)
    assert result["processed"] == 10 and result["failed"] == [] and len(fake_runners.arniqa.seen) == 10


def test_decode_prefetch_threads_give_same_result_and_keep_order(tmp_path, fake_runners):
    store, refs, _, settings = _world(tmp_path, n=13)
    settings = Settings(out_root=settings.out_root, dataset_root=settings.dataset_root,
                        knobs=Knobs(write_batch=4, clip_batch=5, decode_workers=3))
    broken = refs[3]
    Path(broken.path).write_bytes(b"not a jpeg")

    result = pipeline.run(store, "g", refs, settings, force=True)

    assert result["processed"] == 12 and result["failed"] == [broken.photo_id]
    assert fake_runners.batch_sizes == [4, 5, 3]
    ids, _ = store.read_clip_embeddings("g")   # 깨진 장은 _world 가 미리 넣어 둔 옛 벡터가 남는다 — 그것만 빼고 순서 비교
    assert [i for i in ids if i != broken.photo_id] == [r.photo_id for r in refs if r is not broken]


def _count_measures(monkeypatch):
    """준비(1024 디코드)가 사진마다 몇 번 돌았는지 센다 — 경로별."""
    counts: dict[str, int] = {}
    original = pipeline.load_image

    def load_image(path, *a, **kw):
        counts[str(path)] = counts.get(str(path), 0) + 1
        return original(path, *a, **kw)

    monkeypatch.setattr(pipeline, "load_image", load_image)
    return counts


def _carry_settings(settings):
    return Settings(out_root=settings.out_root, dataset_root=settings.dataset_root,
                    knobs=Knobs(write_batch=4, clip_batch=2, decode_workers=3))


def test_next_batch_prep_is_started_during_this_batch_and_used_once(tmp_path, fake_runners, monkeypatch):
    """③: 다음 배치를 알려 주면 이번 배치 끝 무렵 그 첫 두 묶음(clip_batch 2 × 앞서 준비 2)을 미리 준비하고, 다음 호출이 그것을
    꺼내 쓴다. 사진마다 준비는 한 번이고, 배치 안 묶음 구성은 그대로다."""
    store, refs, _, settings = _world(tmp_path, n=12)
    settings = _carry_settings(settings)
    scorer = pipeline.Scorer(settings)
    counts = _count_measures(monkeypatch)
    first, second = refs[:6], refs[6:]

    a = pipeline.run(store, "g", first, settings, force=True, scorer=scorer, peek_next=lambda: second)
    assert set(scorer._carry) == {r.photo_id for r in second[:4]}
    b = pipeline.run(store, "g", second, settings, force=True, scorer=scorer)

    assert a["processed"] == b["processed"] == 6 and a["failed"] == b["failed"] == []
    assert a["perStageSeconds"]["carried"] == 0 and b["perStageSeconds"]["carried"] == 4
    assert fake_runners.batch_sizes == [2, 2, 2, 2, 2, 2]
    assert sorted(counts.values()) == [1] * 12          # 미리 한 준비를 다시 하지 않는다
    assert scorer._carry == {}
    scorer.close()


def test_carried_prep_is_dropped_when_the_next_call_is_another_batch_or_stage(tmp_path, fake_runners, monkeypatch):
    store, refs, _, settings = _world(tmp_path, n=12)
    settings = _carry_settings(settings)
    scorer = pipeline.Scorer(settings)
    first, promised, actual = refs[:4], refs[4:8], refs[8:]

    pipeline.run(store, "g", first, settings, force=True, scorer=scorer, peek_next=lambda: promised)
    assert set(scorer._carry) == {r.photo_id for r in promised}
    other = pipeline.run(store, "g", actual, settings, force=True, scorer=scorer)
    assert other["processed"] == 4 and other["perStageSeconds"]["carried"] == 0 and scorer._carry == {}

    pipeline.run(store, "g", first, settings, force=True, scorer=scorer, peek_next=lambda: promised)
    quality = pipeline.run(store, "g", promised, replace(settings, knobs=replace(settings.knobs, split=True)), force=True,
                           scorer=scorer, stage=pipeline.STAGE_QUALITY)
    assert quality["processed"] == 4 and scorer._carry == {}   # 2단계는 미리 한 준비를 쓰지 않고 버린다
    scorer.close()


def test_no_carry_until_the_next_batch_is_known_and_none_without_prefetch_threads(tmp_path, fake_runners):
    store, refs, _, settings = _world(tmp_path, n=8)
    carry_settings = _carry_settings(settings)
    scorer = pipeline.Scorer(carry_settings)
    pipeline.run(store, "g", refs[:4], carry_settings, force=True, scorer=scorer, peek_next=lambda: None)
    assert scorer._carry == {}
    scorer.close()

    serial = pipeline.Scorer(settings)                    # decode_workers 0(Lambda) — 준비 스레드가 없으면 미리 하지 않는다
    result = pipeline.run(store, "g", refs[:4], settings, force=True, scorer=serial, peek_next=lambda: refs[4:])
    assert result["processed"] == 4 and serial._carry == {}


def test_worker_peek_hands_over_the_next_batch_only_when_downloaded_and_same_stage():
    from concurrent.futures import Future

    from score.service import worker as gpu_worker

    refs = _refs(1, 2)
    lane = SimpleNamespace(stage=pipeline.STAGE_FULL)
    waiting = Future()
    assert gpu_worker._peek(waiting, lane, pipeline.STAGE_FULL)() is None          # 아직 내려받는 중
    assert gpu_worker._peek(None, lane, pipeline.STAGE_FULL)() is None
    done = Future()
    done.set_result(refs)
    assert gpu_worker._peek(done, lane, pipeline.STAGE_FULL)() == refs
    lane.stage = pipeline.STAGE_QUALITY                                              # 다음이 2단계 배치면 미리 하지 않는다
    assert gpu_worker._peek(done, lane, pipeline.STAGE_FULL)() is None
    failed = Future()
    failed.set_exception(RuntimeError("s3"))
    assert gpu_worker._peek(failed, SimpleNamespace(stage=pipeline.STAGE_FULL), pipeline.STAGE_FULL)() is None


def test_gpu_worker_hands_the_other_lanes_batch_to_the_scorer(fake_worker, monkeypatch):
    w = fake_worker
    w["queue"] = [_refs(1, 2), _refs(3, 4)]
    seen = []
    original = w["module"].pipeline.run

    def run(store, gallery, refs, settings, force=False, scorer=None, **kw):
        seen.append(kw.get("peek_next"))
        return original(store, gallery, refs, settings, force=force, scorer=scorer, **kw)

    monkeypatch.setattr(w["module"].pipeline, "run", run)
    w["module"].loop(w["settings"], stop_on_idle=False, max_batches=2)

    assert len(seen) == 2 and all(callable(p) for p in seen)


def test_arniqa_batches_group_by_shape_and_keep_order(tmp_path):
    """실제 ArniqaRunner.score_batch — 모델은 가짜(입력 합을 점수로), 크기가 다른 장이 섞여도 순서가 지켜진다."""
    import torch

    from score.infrastructure.runners.arniqa import ArniqaRunner

    calls = []

    class _Model:
        def eval(self):
            return self

        def to(self, device):
            return self

        def __call__(self, x, x_ds, return_embedding=False, scale_score=True):
            calls.append(tuple(x.shape))
            return x.float().mean(dim=(1, 2, 3)) + x_ds.float().mean(dim=(1, 2, 3))

    runner = ArniqaRunner.__new__(ArniqaRunner)
    runner.long_edge, runner.device, runner.fp16, runner._model = 64, "cpu", False, _Model()
    runner._mean, runner._std = torch.zeros(1, 3, 1, 1), torch.ones(1, 3, 1, 1)
    portrait = Image.new("RGB", (32, 64), (10, 20, 30))
    landscape = Image.new("RGB", (64, 32), (200, 210, 220))
    out = runner.score_batch([portrait, landscape, portrait, landscape])
    single = [runner.score(im)["technical_score"] for im in (portrait, landscape)]

    assert [o["technical_score"] for o in out] == pytest.approx([single[0], single[1], single[0], single[1]])
    assert calls[:2] == [(2, 3, 64, 32), (2, 3, 32, 64)]
    assert torch.tensor(single[0]) != torch.tensor(single[1])


def test_images_fit_long_edge_never_upscales_and_accepts_paths_or_images(tmp_path):
    from score.infrastructure import images

    big = Image.new("RGB", (3200, 1600))
    small = Image.new("RGB", (300, 200))
    assert images.fit_long_edge(big, 1600).size == (1600, 800)
    assert images.fit_long_edge(small, 1600) is small
    path = tmp_path / "a.jpg"
    Image.new("RGB", (2000, 1000)).save(path)
    assert images.as_image(str(path), 1000).size == (1000, 500)
    assert images.as_image(images.load_image(str(path)), 800).size == (800, 400)


def test_classical_measure_same_for_path_and_decoded_image(tmp_path):
    from score.infrastructure import images
    from score.service import classical

    rng = np.random.default_rng(0)
    path = tmp_path / "n.jpg"
    Image.fromarray(rng.integers(0, 255, (400, 600, 3), dtype=np.uint8)).save(path, quality=95)
    assert classical.measure(str(path)) == classical.measure(images.load_image(str(path)))


def test_classical_sharpness_is_the_same_as_the_scipy_laplacian_it_replaced(tmp_path):
    """선명도는 OpenCV 로 잰다(③ A). 바꾸기 전 scipy.ndimage.laplace(mode="reflect")와 배열 · 분산이 비트까지 같아야
    갤러리 안 상대 비교와 근거 문장이 바뀌지 않는다. 가장자리(반사)가 다르면 홀수 크기 · 1픽셀 줄무늬에서 드러난다."""
    from scipy.ndimage import laplace

    from score.service import classical

    rng = np.random.default_rng(7)
    for h, w in [(1, 1), (2, 3), (7, 5), (683, 1024), (1024, 577)]:
        gray = rng.integers(0, 256, (h, w)).astype(np.float32)
        gray[:, :1] = 255.0   # 가장자리 줄무늬 — 반사 방식이 다르면 여기서 값이 갈린다
        assert np.array_equal(classical.laplacian(gray), laplace(gray)), (h, w)

    path = tmp_path / "s.jpg"
    Image.fromarray(rng.integers(0, 255, (700, 1100, 3), dtype=np.uint8)).save(path, quality=90)
    img = Image.open(path).convert("RGB").resize((1024, 652))
    gray = np.asarray(img.convert("L"), dtype=np.float32)
    assert classical.measure(img)["sharpness"] == float(laplace(gray).var())


# ── categorize 와의 계약 ───────────────────────────────────────────────────────
def _literal(path: Path, name: str):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in tree.body:
        targets = getattr(node, "targets", None) or ([node.target] if isinstance(node, ast.AnnAssign) else [])
        if any(isinstance(t, ast.Name) and t.id == name for t in targets):
            return ast.literal_eval(node.value)
    raise AssertionError(f"{path}: {name} 없음")


# [GLOSSARY-1 2026-09-27] categorize 설정은 층 구조(#131) 뒤 config/settings.py 에 있다 — 옛 경로(config.py)를 보던 탓에 깨져 있었다.
def test_pipeline_version_matches_categorize_module():
    other = MODULE_ROOT.parent / "categorize" / "categorize" / "config" / "settings.py"
    assert MODULE_ROOT.name == "score" and (MODULE_ROOT / "Dockerfile").is_file()   # parents[2] 가 모듈 루트
    assert _literal(other, "PIPELINE_VERSION") == PIPELINE_VERSION


# ── handler ───────────────────────────────────────────────────────────────────
class _Context:
    function_name = "wes-score"

    def __init__(self, remaining_ms: int = 600_000) -> None:
        self.remaining_ms = remaining_ms

    def get_remaining_time_in_millis(self) -> int:
        return self.remaining_ms


@pytest.fixture
def fake_handler(monkeypatch):
    """handler 는 이제 photoIds 하나만 받는다(#98) — job.run 을 가짜로 두고 인자만 본다."""
    calls = {"run": []}

    def run(gallery_id, settings, remaining_seconds, photo_ids):
        calls["run"].append({"gallery_id": gallery_id, "photo_ids": photo_ids,
                             "remaining": remaining_seconds() if remaining_seconds else None})
        return {"gallery": str(gallery_id), "processed": len(photo_ids)}

    monkeypatch.setattr(handler.job, "run", run)
    return calls


def test_handler_rejects_legacy_gallery_payload(fake_handler):
    """옛 갤러리 페이로드(#54 조정자)는 조용히 전수 스캔하지 않고 에러다(#98)."""
    with pytest.raises(ValueError, match="photoIds"):
        handler.handler({"galleryId": 7}, _Context())
    with pytest.raises(ValueError, match="photoIds"):
        handler.handler({"galleryId": 7, "jobId": 3, "force": True}, _Context())
    with pytest.raises(ValueError, match="galleryId"):
        handler.handler({"photoIds": [1]}, _Context())
    assert fake_handler["run"] == []


# ── v2 (#75): Scorer 재사용 · claim_batch · GPU 워커 루프 · photoIds 폴백 ─────────────────────────────
def test_scorer_is_reused_across_runs(tmp_path, fake_runners, monkeypatch):
    store, refs, _, settings = _world(tmp_path, n=6)
    fake_mod = sys.modules["score.infrastructure.runners"]          # fixture 가 끼운 가짜 모듈
    made = []
    original = fake_mod.LaionRunner
    monkeypatch.setattr(fake_mod, "LaionRunner", lambda **kw: made.append(1) or original(**kw))

    scorer = pipeline.Scorer(settings)
    a = pipeline.run(store, "g", refs[:3], settings, force=True, scorer=scorer)
    b = pipeline.run(store, "g", refs[3:], settings, force=True, scorer=scorer)

    assert made == [1] and a["processed"] == 3 and b["processed"] == 3
    assert a["perStageSeconds"]["load"] == b["perStageSeconds"]["load"] == round(scorer.load_seconds, 1)
    # scorer 없이 부르면 예전처럼 하나 새로 만든다
    pipeline.run(store, "g", refs[:1], settings, force=True)
    assert made == [1, 1]


class _Cur:
    def __init__(self, conn):
        self.conn = conn

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return None

    def execute(self, sql, params=None):
        self.conn.executed.append((" ".join(sql.split()), params))

    def executemany(self, sql, params):
        self.conn.executed.append((" ".join(sql.split()), list(params)))

    def fetchall(self):
        if self.conn.returning:
            return self.conn.returning.pop(0)
        return self.conn.rows


class _Conn:
    def __init__(self, rows=(), returning=()):
        self.rows = list(rows)
        #: 문장마다 fetchall 이 돌려줄 행(차례로). 비면 rows.
        self.returning = [list(r) for r in returning]
        self.executed = []
        self.commits = 0
        self.rollbacks = 0

    def cursor(self):
        return _Cur(self)

    def commit(self):
        self.commits += 1

    def rollback(self):
        self.rollbacks += 1

    def close(self):
        pass


def test_claim_batch_marks_a_lease_and_commits_without_holding_locks():
    """1단계도 2단계와 같은 찜 방식(wes V54): 찜을 찍고 곧바로 commit — 계산하는 동안 행을 잠그지 않아 categorize 의 폴더 묶음
    쓰기가 기다리지 않는다. 끝 표시는 pipeline_version 이다(CLIP 벡터를 저장하지 않는다)."""
    from score.repository.store import DbStore

    conn = _Conn(rows=[(11, "previews/a.jpg", None, "Canon", "R5"), (12, "previews/b.jpg", None, None, None)])
    store = DbStore(SimpleNamespace(), conn)

    refs = store.claim_batch(32, exclude=[99], lease_seconds=120)

    sql, params = conn.executed[0]
    assert "FROM photo_analysis a" in sql and "FOR UPDATE OF a SKIP LOCKED" in sql
    assert "a.embedding IS NOT NULL AND a.pipeline_version IS NULL AND a.error IS NULL" in sql
    assert "a.clip_claimed_at IS NULL OR a.clip_claimed_at < now() - make_interval(secs => %s)" in sql
    assert "SET clip_claimed_at = now()" in sql and "clip_embedding" not in sql
    assert "p.preview_key IS NOT NULL" in sql and "p.deleted_at IS NULL" in sql and "g.deleted_at IS NULL" in sql
    assert "status" not in sql                                    # v2: status 는 보지 않는다
    assert "ORDER BY a.photo_id" in sql and "OFFSET 0" in sql     # wes #274 D-3: 부분 인덱스에서 출발, 사진은 한 장씩
    assert "gallery_id, p.id" not in sql                          # 사진 표를 갤러리 순으로 처음부터 걷지 않는다
    assert params == (120, [99], 32)
    assert [(r.photo_id, r.preview_key, r.camera) for r in refs] == [("11", "previews/a.jpg", "Canon R5"), ("12", "previews/b.jpg", None)]
    assert conn.commits == 1                                      # 잠금은 찜 한 문장 동안만


def test_load_db_and_load_by_ids_do_not_depend_on_embedded_status():
    from score.repository.photos import load_by_ids, load_db

    conn = _Conn(rows=[(5, "previews/e.jpg", None, None, None), (3, "previews/c.jpg", None, "Sony", "A7")])
    refs = load_by_ids(conn, [3, 5, 8])
    sql, params = conn.executed[0]
    assert "p.id = ANY(%s)" in sql and "status" not in sql and params == ([3, 5, 8],)
    assert [r.photo_id for r in refs] == ["3", "5"] and refs[0].camera == "Sony A7"

    conn = _Conn(rows=[])
    load_db(conn, None, 7, Path("/tmp"), download=False)
    sql, _ = conn.executed[0]
    assert "status" not in sql and "preview_key IS NOT NULL" in sql


@pytest.fixture
def fake_worker(monkeypatch, tmp_path):
    """worker 의 바깥(DB·S3·러너)을 전부 가짜로. claim 은 큐에서 꺼내고, run 은 처리 장수를 돌려준다."""
    from score.service import worker as gpu_worker

    state = {"claims": [], "queue": [], "runs": [], "rollbacks": 0, "stopped": 0, "excludes": []}

    class Store:
        def __init__(self, settings, connection):
            pass

        def claim_batch(self, n, exclude=None, lease_seconds=120):
            state["excludes"].append(list(exclude or []))
            batch = state["queue"].pop(0) if state["queue"] else []
            state["claims"].append(len(batch))
            return batch

        def rollback(self):
            state["rollbacks"] += 1

        def commit(self):
            state["commits"] = state.get("commits", 0) + 1

        def write_errors(self, ids, error):
            state.setdefault("errors", []).append((list(ids), error))

        def claim_quality_batch(self, n, exclude=None, lease_seconds=120):
            batch = state["quality_queue"].pop(0) if state.get("quality_queue") else []
            state.setdefault("quality_claims", []).append(len(batch))
            return batch

        def write_quality(self, gallery, scores):
            state.setdefault("quality_marks", []).append(sorted(scores))
            return set(scores)

    def run(store, gallery, refs, settings, force=False, scorer=None, **kw):
        state.setdefault("stages", []).append(kw.get("stage"))
        state.setdefault("claimed", []).append(kw.get("claimed"))
        state["runs"].append([r.photo_id for r in refs])
        if any(r.photo_id == "boom" for r in refs):
            raise RuntimeError("batch boom")
        failed = [r.photo_id for r in refs if r.photo_id == "7"]
        return {"processed": len(refs) - len(failed), "failed": failed}

    monkeypatch.setattr(gpu_worker.connection, "connect", lambda s: _Conn())
    monkeypatch.setattr(gpu_worker, "DbStore", Store)
    monkeypatch.setattr(gpu_worker, "PreviewStorage", lambda bucket: None)
    monkeypatch.setattr(gpu_worker, "download_previews", lambda storage, refs, d, workers=8, missing=None: refs)
    monkeypatch.setattr(gpu_worker.pipeline, "Scorer", lambda settings: SimpleNamespace(warm_up=lambda: 0.0, close=lambda: None))
    monkeypatch.setattr(gpu_worker.pipeline, "run", run)
    monkeypatch.setattr(gpu_worker, "stop_self", lambda: state.__setitem__("stopped", state["stopped"] + 1) or True)
    monkeypatch.setattr(gpu_worker.time, "sleep", lambda s: None)
    state["settings"] = Settings(out_root=tmp_path, dataset_root=tmp_path, s3_bucket="b", work_dir=tmp_path / "w",
                                 worker_batch=4, worker_poll_seconds=0.0, worker_idle_stop_seconds=1)
    state["module"] = gpu_worker
    return state


def _refs(*ids):
    return [PhotoRef(photo_id=str(i), path=None, preview_key=f"previews/{i}.jpg") for i in ids]


def test_gpu_worker_processes_batches_then_stops_itself_when_idle(fake_worker, monkeypatch):
    w = fake_worker
    w["queue"] = [_refs(1, 2, 3), _refs(4)]
    clock = {"t": 0.0}
    monkeypatch.setattr(w["module"].time, "monotonic", lambda: clock.__setitem__("t", clock["t"] + 0.6) or clock["t"])

    summary = w["module"].loop(w["settings"])

    assert w["runs"] == [["1", "2", "3"], ["4"]]
    assert summary["processed"] == 4 and summary["batches"] == 2 and summary["idleStopped"] is True
    assert w["stopped"] == 1
    assert w["rollbacks"] >= 1                                     # 빈 집기마다 트랜잭션을 닫는다


def test_gpu_worker_rolls_back_failed_batch_and_excludes_poison_photos(fake_worker):
    w = fake_worker
    w["queue"] = [_refs("boom", 2), _refs(7, 8), _refs(9)]

    summary = w["module"].loop(w["settings"], stop_on_idle=False, max_batches=2)

    assert w["runs"][0] == ["boom", "2"] and w["rollbacks"] >= 1   # 예외 → rollback, 루프는 계속
    assert summary["batches"] == 2 and summary["processed"] == 2 and summary["failed"] == 1
    assert w["excludes"][-1] == [7]                                # 실패한 장은 다음 집기에서 뺀다
    assert w["errors"] == [(["7"], "SCORE_FAILED")]                # 그리고 photo_analysis.error 로 남긴다(#85)
    assert w["commits"] >= 1


def test_claim_batch_skips_rows_marked_with_error():
    """wes V15(#85): error 가 찍힌 행은 집지 않는다 — 부분 인덱스 idx_photo_analysis_score_pending(V54)과 같은 조건."""
    from score.repository.store import DbStore

    conn = _Conn(rows=[])
    DbStore(SimpleNamespace(), conn).claim_batch(32)
    sql, _ = conn.executed[0]
    assert "a.pipeline_version IS NULL AND a.error IS NULL" in sql


def test_write_errors_upserts_error_and_leaves_commit_to_caller():
    from score.repository.store import DbStore

    conn = _Conn()
    store = DbStore(SimpleNamespace(), conn)
    store.write_errors(["11", "12", "x"], "PREVIEW_MISSING")
    sql, params = conn.executed[0]
    assert "INSERT INTO photo_analysis (photo_id, error" in sql and "ON CONFLICT (photo_id) DO UPDATE" in sql
    assert params == [(11, "PREVIEW_MISSING"), (12, "PREVIEW_MISSING")] and conn.commits == 0
    store.commit()
    assert conn.commits == 1
    store.write_errors([], "SCORE_FAILED")                          # 빈 목록은 SQL 을 내지 않는다
    assert len(conn.executed) == 1


def _client_error(code):
    from botocore.exceptions import ClientError

    return ClientError({"Error": {"Code": code, "Message": code}}, "HeadObject")


def test_download_previews_drops_missing_keys_but_raises_other_errors(tmp_path):
    from score.repository.storage import download_previews

    class Storage:
        def download(self, key, dest):
            if key.endswith("/2.jpg"):
                raise _client_error("404")
            if key.endswith("/3.jpg"):
                raise _client_error("Throttling")
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(b"jpg")
            return dest

    missing = []
    got = download_previews(Storage(), _refs(1, 2), tmp_path, workers=1, missing=missing)
    assert [r.photo_id for r in got] == ["1"] and missing == ["2"]           # 404 는 그 장만 빠진다
    with pytest.raises(Exception):
        download_previews(Storage(), _refs(3), tmp_path, workers=2, missing=[])  # 그 외는 예외(일시 오류일 수 있다)
    with pytest.raises(Exception):
        download_previews(Storage(), _refs(2), tmp_path, workers=1)            # missing 없이 부르면 옛 동작


def test_gpu_worker_marks_missing_previews_and_keeps_going(fake_worker, monkeypatch):
    """미리보기가 S3 에 없는 장(#85): 배치를 죽이지 않고 error 를 쓰며, 집은 게 전부 없어도 유휴로 세지 않는다."""
    w = fake_worker

    def download(storage, refs, d, workers=8, missing=None):
        kept = []
        for r in refs:
            (missing.append(r.photo_id) if r.photo_id in ("2", "9") else kept.append(r))
        return kept

    monkeypatch.setattr(w["module"], "download_previews", download)
    w["queue"] = [_refs(1, 2), _refs(9), _refs(3)]

    summary = w["module"].loop(w["settings"], stop_on_idle=False, max_batches=2)

    assert w["runs"] == [["1"], ["3"]]
    assert sorted(w["errors"]) == [(["2"], "PREVIEW_MISSING"), (["9"], "PREVIEW_MISSING")]
    assert summary["processed"] == 2 and summary["failed"] == 2 and summary["batches"] == 2


def test_no_idle_stop_drains_the_queue_then_exits_without_stopping_the_instance(fake_worker, monkeypatch):
    """#103: `--no-idle-stop` 은 EC2 정지만 막는다 — 큐를 끝까지 비우고 유휴가 되면 종료한다.
    옛 동작(종료까지 막아 영원히 도는 것) 때문에 wes 로컬 스크립트가 --once 를 붙여야 했다."""
    w = fake_worker
    w["queue"] = [_refs(1, 2), _refs(3)]
    clock = {"t": 0.0}
    monkeypatch.setattr(w["module"].time, "monotonic", lambda: clock.__setitem__("t", clock["t"] + 0.6) or clock["t"])

    summary = w["module"].loop(w["settings"], stop_on_idle=False)

    assert w["runs"] == [["1", "2"], ["3"]]          # 한 배치가 아니라 큐 전체
    assert summary["processed"] == 3
    assert w["stopped"] == 0                         # StopInstances 는 부르지 않는다
    assert summary["idleStopped"] is False


def test_idle_stop_seconds_zero_keeps_looping(fake_worker, monkeypatch):
    """0 은 "유휴여도 끝나지 않는다" — 종료를 원치 않는 실행의 명시적 손잡이다."""
    w = fake_worker
    w["queue"] = [_refs(1)]
    w["settings"] = Settings(out_root=w["settings"].out_root, dataset_root=w["settings"].dataset_root, s3_bucket="b",
                             work_dir=w["settings"].work_dir, worker_poll_seconds=0.0, worker_idle_stop_seconds=0)
    polls = {"n": 0}

    def sleep(_):
        polls["n"] += 1
        if polls["n"] >= 3:
            raise KeyboardInterrupt                  # 무한 루프를 밖에서 끊는다
    monkeypatch.setattr(w["module"].time, "sleep", sleep)

    with pytest.raises(KeyboardInterrupt):
        w["module"].loop(w["settings"], stop_on_idle=True)

    assert w["stopped"] == 0                         # 0 이면 정지도 종료도 하지 않는다


def test_gpu_worker_once_returns_after_one_batch(fake_worker):
    w = fake_worker
    w["queue"] = [_refs(1), _refs(2)]
    summary = w["module"].loop(w["settings"], once=True)
    # 한 배치만 점수. 미리 잠가 둔 다음 배치는 rollback 으로 돌려준다(실 DB 에서는 행이 다시 미처리로)
    assert summary["batches"] == 1 and w["stopped"] == 0 and w["runs"] == [["1"]] and w["rollbacks"] >= 1


def test_handler_photo_ids_scores_only(fake_handler):
    """운영 계약: photoIds 만 처리하고 끝난다 — 잡·체인·재호출 없음."""
    result = handler.handler({"galleryId": 7, "photoIds": ["5", 6]}, _Context())

    assert fake_handler["run"] == [{"gallery_id": 7, "photo_ids": [5, 6], "remaining": 600.0}]
    assert result["processed"] == 2 and "chained" not in result


def test_job_photo_ids_path_downloads_and_scores(monkeypatch, tmp_path):
    conn = _Conn()
    monkeypatch.setattr(job.connection, "connect", lambda s: conn)
    monkeypatch.setattr(job, "PreviewStorage", lambda bucket: None)
    monkeypatch.setattr(job, "load_by_ids", lambda c, ids: _refs(*ids))
    monkeypatch.setattr(job, "download_previews", lambda storage, refs, d, workers=8, missing=None: refs)
    seen = {}
    monkeypatch.setattr(job.pipeline, "run", lambda store, g, refs, settings, force=False, **kw: seen.update(
        force=force, ids=[r.photo_id for r in refs]) or {"processed": len(refs)})

    result = job.run(gallery_id=7, settings=Settings(out_root=tmp_path, dataset_root=tmp_path, s3_bucket="b",
                                                     db_host="h", db_name="d", db_user="u"), photo_ids=[3, 1])

    assert seen == {"force": True, "ids": ["3", "1"]}
    assert result["processed"] == 2 and result["photoIds"] == 2
    assert conn.commits == 1 and result["failed"] == []


def test_job_photo_ids_path_writes_errors_for_missing_and_failed(monkeypatch, tmp_path):
    """Lambda 폴백도 워커와 같은 표시(#85): 404 는 PREVIEW_MISSING, 점수 실패는 SCORE_FAILED."""
    conn = _Conn()
    monkeypatch.setattr(job.connection, "connect", lambda s: conn)
    monkeypatch.setattr(job, "PreviewStorage", lambda bucket: None)
    monkeypatch.setattr(job, "load_by_ids", lambda c, ids: _refs(*ids))

    def download(storage, refs, d, workers=8, missing=None):
        missing.append("5")
        return [r for r in refs if r.photo_id != "5"]

    monkeypatch.setattr(job, "download_previews", download)
    monkeypatch.setattr(job.pipeline, "run", lambda store, g, refs, settings, force=False, **kw: {"processed": 1, "failed": ["4"]})

    result = job.run(gallery_id=7, settings=Settings(out_root=tmp_path, dataset_root=tmp_path, s3_bucket="b",
                                                     db_host="h", db_name="d", db_user="u"), photo_ids=[3, 4, 5])

    written = [(params, sql) for sql, params in conn.executed if "error" in sql]
    assert [p for p, _ in written] == [[(5, "PREVIEW_MISSING")], [(4, "SCORE_FAILED")]]
    assert sorted(result["failed"]) == ["4", "5"] and conn.commits == 1


def test_gpu_worker_runs_real_pipeline_with_label_gallery(fake_runners, tmp_path, monkeypatch):
    """#81 회귀: 워커는 gallery 자리에 라벨 "worker" 를 넘긴다 — 실제 pipeline.run 이 DbStore 의 int(gallery) 조회를 타면 안 된다.
    가짜 DbStore 는 실제처럼 read_* 에서 int() 캐스팅을 한다."""
    from score.service import worker as gpu_worker

    img_root = tmp_path / "imgs"
    img_root.mkdir()
    for i in range(1, 6):
        Image.new("RGB", (32, 32), (10, 20, 30)).save(img_root / f"{i}.jpg")
    queue = [[PhotoRef(photo_id=str(i), path=str(img_root / f"{i}.jpg"), preview_key=f"p/{i}.jpg") for i in (1, 2, 3)],
             [PhotoRef(photo_id=str(i), path=str(img_root / f"{i}.jpg"), preview_key=f"p/{i}.jpg") for i in (4, 5)]]
    written = []

    class Store:
        def __init__(self, settings, connection):
            pass

        def claim_batch(self, n, exclude=None, lease_seconds=120):
            return queue.pop(0) if queue else []

        def read_analysis(self, gallery):
            int(gallery)                                    # 실제 DbStore 와 같은 캐스팅
            return []

        def write_scores(self, gallery, rows, clips):
            raise AssertionError("워커가 집은 사진은 write_claimed_scores 로 쓴다")

        def write_claimed_scores(self, gallery, rows, clips):
            written.extend(r.photo_id for r in rows)
            return {r.photo_id for r in rows}

        def rollback(self):
            pass

    monkeypatch.setattr(gpu_worker.connection, "connect", lambda s: _Conn())
    monkeypatch.setattr(gpu_worker, "DbStore", Store)
    monkeypatch.setattr(gpu_worker, "PreviewStorage", lambda bucket: None)
    monkeypatch.setattr(gpu_worker, "download_previews", lambda storage, refs, d, workers=8, missing=None: refs)
    monkeypatch.setattr(gpu_worker, "stop_self", lambda: True)
    monkeypatch.setattr(gpu_worker.time, "sleep", lambda s: None)
    settings = Settings(out_root=tmp_path, dataset_root=tmp_path, s3_bucket="b", work_dir=tmp_path / "w",
                        worker_batch=3, worker_poll_seconds=0.0, worker_idle_stop_seconds=0, worker_max_batches=2)

    summary = gpu_worker.loop(settings, stop_on_idle=False)

    assert summary["processed"] == 5 and summary["aborted"] is False and sorted(written) == ["1", "2", "3", "4", "5"]


def test_gpu_worker_aborts_after_consecutive_failures(fake_worker):
    w = fake_worker
    w["queue"] = [_refs("boom")] * 10
    w["settings"] = Settings(out_root=w["settings"].out_root, dataset_root=w["settings"].dataset_root, s3_bucket="b",
                             work_dir=w["settings"].work_dir, worker_poll_seconds=0.0, worker_max_consecutive_failures=3)

    summary = w["module"].loop(w["settings"], stop_on_idle=False)

    assert summary["aborted"] is True and summary["batches"] == 0 and len(w["runs"]) == 3


def test_gpu_worker_stop_self_pins_region_from_imds(monkeypatch):
    """워커 컨테이너에는 AWS_REGION 이 없다 — 리전을 IMDS 에서 읽어 ec2 클라이언트에 명시해야 StopInstances 가 된다
    (2026-09-09 운영 NoRegionError)."""
    from score.infrastructure import ec2

    calls = {}

    class Ec2:
        def stop_instances(self, InstanceIds):
            calls["ids"] = InstanceIds

    def client(service, region_name=None):
        calls["service"], calls["region"] = service, region_name
        return Ec2()

    monkeypatch.setattr(ec2, "_imds", lambda path: {"instance-id": "i-1", "placement/region": "ap-northeast-2"}[path])
    monkeypatch.setitem(sys.modules, "boto3", SimpleNamespace(client=client))

    assert ec2.stop_self() is True
    assert calls == {"service": "ec2", "region": "ap-northeast-2", "ids": ["i-1"]}


def test_gpu_worker_stop_self_skips_outside_ec2(monkeypatch):
    from score.infrastructure import ec2

    monkeypatch.setattr(ec2, "_imds", lambda path: None)
    monkeypatch.setitem(sys.modules, "boto3", SimpleNamespace(client=lambda *a, **k: pytest.fail("boto3 를 부르면 안 된다")))

    assert ec2.stop_self() is False


# ── 두 단계(wes #274 2물결, SCORE_SPLIT) ──────────────────────────────────────
def _split_settings(settings):
    from dataclasses import replace

    return replace(settings, knobs=replace(settings.knobs, split=True))


def test_fast_stage_scores_clip_subjects_aesthetic_only_with_reduced_decode(tmp_path, fake_runners, monkeypatch):
    """1단계: 축소 디코드 + CLIP·피사체·미학. ARNIQA·화질 지표는 돌지 않고, technical_score 키를 쓰지 않는다(categorize 가 그 키로 화질 점수를 읽는다)."""
    store, refs, scored, settings = _world(tmp_path)
    opened = []
    real = pipeline.load_for_clip
    monkeypatch.setattr(pipeline, "load_for_clip", lambda path: opened.append(path) or real(path))
    new = refs[len(scored):]

    result = pipeline.run(store, "g", new, settings, force=True, stage=pipeline.STAGE_FAST)

    assert result["processed"] == len(new) and result["stage"] == "fast"
    assert len(opened) == len(new) and fake_runners.arniqa.seen == []
    back = {r.photo_id: r for r in store.read_analysis("g")}
    for ref in new:
        row = back[ref.photo_id]
        assert "aesthetic_score" in row.sub_scores and "technical_score" not in row.sub_scores and "sharpness" not in row.sub_scores
        assert row.quality_scored is False


def test_quality_stage_merges_arniqa_and_classical_and_marks_done_even_on_failure(tmp_path, fake_runners):
    """2단계: 1024 디코드 + ARNIQA·화질 지표를 sub_scores 에 더한다(1단계 키는 남는다). 디코드에 실패한 장도 빈 점수로 끝 표시."""
    store, refs, scored, settings = _world(tmp_path)
    new = refs[len(scored):]
    pipeline.run(store, "g", new, settings, force=True, stage=pipeline.STAGE_FAST)
    broken = PhotoRef(photo_id=new[0].photo_id, path=str(tmp_path / "없는.jpg"))

    result = pipeline.run(store, "g", [broken] + new[1:], settings, force=True, stage=pipeline.STAGE_QUALITY)

    assert result["stage"] == "quality" and result["qualityFailed"] == [broken.photo_id] and result["failed"] == []
    back = {r.photo_id: r for r in store.read_analysis("g")}
    assert all(back[r.photo_id].quality_scored for r in new)
    ok = back[new[1].photo_id].sub_scores
    assert ok["technical_score"] == 0.6 and ok["sharpness"] == 100.0 and "aesthetic_score" in ok
    assert "technical_score" not in back[broken.photo_id].sub_scores


def _quality_overlap_settings(settings, arniqa_batch=2, decode_workers=2):
    from dataclasses import replace

    return replace(settings, knobs=replace(settings.knobs, split=True, arniqa_batch=arniqa_batch, decode_workers=decode_workers))


def test_quality_stage_hands_each_ready_group_to_gpu_while_the_rest_is_still_preparing(tmp_path, fake_runners, monkeypatch):
    """2단계: 배치 전체의 CPU 준비가 끝나기 전에 먼저 준비된 묶음이 GPU(ARNIQA)로 간다 — 준비와 GPU 계산이 겹친다.
    마지막 장의 준비는 GPU 가 첫 묶음을 받을 때까지 기다린다. 겹치지 않으면(전체 준비 뒤 GPU) 기다림이 시간 초과로 끝난다."""
    import threading

    store, refs, scored, settings = _world(tmp_path)
    new = refs[len(scored):]
    settings = _quality_overlap_settings(settings)
    pipeline.run(store, "g", new, settings, force=True, stage=pipeline.STAGE_FAST)
    gpu_started = threading.Event()
    calls, waited = [], []
    lock = threading.Lock()
    classical = sys.modules["score.service.classical"]
    measure = classical.measure

    def slow_last(source):
        with lock:
            calls.append(1)
            last = len(calls) == len(new)
        if last:
            waited.append(gpu_started.wait(timeout=2))
        return measure(source)

    monkeypatch.setattr(classical, "measure", slow_last)
    score_prepared = fake_runners.arniqa.score_prepared
    monkeypatch.setattr(fake_runners.arniqa, "score_prepared", lambda xs: gpu_started.set() or score_prepared(xs))

    result = pipeline.run(store, "g", new, settings, force=True, stage=pipeline.STAGE_QUALITY)

    assert waited == [True] and result["processed"] == len(new)
    assert fake_runners.arniqa.batch_sizes == [2, 2, 2]


def test_quality_stage_keeps_each_photo_with_its_own_scores_when_groups_overlap(tmp_path, fake_runners, monkeypatch):
    """묶음을 나눠 겹쳐도 사진마다 제 점수가 붙는다(화질 지표 · ARNIQA). 디코드에 실패한 장은 그 묶음에서만 빠지고 빈 점수로 끝 표시."""
    from PIL import Image

    store, refs, scored, settings = _world(tmp_path)
    new = refs[len(scored):]
    for i, ref in enumerate(new):
        Image.new("RGB", (32, 32), (10 + 30 * i, 0, 0)).save(ref.path)
    settings = _quality_overlap_settings(settings, arniqa_batch=2, decode_workers=3)
    pipeline.run(store, "g", new, settings, force=True, stage=pipeline.STAGE_FAST)
    broken = new[3]
    Path(broken.path).write_bytes(b"not a jpeg")
    red = lambda source: source.convert("RGB").getpixel((0, 0))[0]  # noqa: E731
    monkeypatch.setattr(sys.modules["score.service.classical"], "measure", lambda source: {"sharpness": float(red(source))})
    monkeypatch.setattr(fake_runners.arniqa, "prepare", red)
    monkeypatch.setattr(fake_runners.arniqa, "score_prepared", lambda xs: [{"technical_score": x / 255} for x in xs])

    result = pipeline.run(store, "g", new, settings, force=True, stage=pipeline.STAGE_QUALITY)

    assert result["qualityFailed"] == [broken.photo_id] and result["processed"] == len(new)
    back = {r.photo_id: r.sub_scores for r in store.read_analysis("g")}
    for ref in new:
        sub = back[ref.photo_id]
        if ref is broken:
            assert "technical_score" not in sub and "sharpness" not in sub
        else:
            assert sub["technical_score"] == pytest.approx(sub["sharpness"] / 255) and sub["sharpness"] == 10 + 30 * new.index(ref)


def test_write_scores_merges_sub_scores_and_stamps_quality_only_when_included():
    from score.repository.store import DbStore

    conn = _Conn()
    rows = [PhotoAnalysis(photo_id="11", subjects="couple", sub_scores={"aesthetic_score": 5.0}, pipeline_version=PIPELINE_VERSION,
                          quality_scored=False),
            PhotoAnalysis(photo_id="12", subjects="couple", sub_scores={"technical_score": 0.5}, pipeline_version=PIPELINE_VERSION)]
    DbStore(SimpleNamespace(), conn).write_scores("g", rows, (["11", "12"], np.zeros((2, 4))))

    sql, params = conn.executed[0]
    assert "clip_embedding" not in sql and "clip_claimed_at = NULL" in sql   # wes V54: 벡터는 쓰지 않는다
    assert all(len(p) == 5 for p in params)
    assert "sub_scores = photo_analysis.sub_scores || EXCLUDED.sub_scores" in sql
    assert "CASE WHEN %s THEN now() END" in sql
    assert "quality_scored_at = COALESCE(EXCLUDED.quality_scored_at, photo_analysis.quality_scored_at)" in sql
    assert [p[-1] for p in params] == [False, True]
    assert conn.commits == 1


def test_claim_quality_batch_marks_a_lease_and_commits_without_holding_locks():
    """방식 B(wes #274 R-2-2): 찜을 찍고 곧바로 commit — 계산하는 동안 행을 잠그지 않는다. 찜이 오래되면 다시 집힌다."""
    from score.repository.store import DbStore

    conn = _Conn(rows=[(21, "previews/q.jpg", None, None, None)])
    refs = DbStore(SimpleNamespace(), conn).claim_quality_batch(32, exclude=[5], lease_seconds=120)

    sql, params = conn.executed[0]
    assert "a.pipeline_version IS NOT NULL AND a.quality_scored_at IS NULL AND a.error IS NULL" in sql
    assert "a.quality_claimed_at IS NULL OR a.quality_claimed_at < now() - make_interval(secs => %s)" in sql
    assert "FOR UPDATE OF a SKIP LOCKED" in sql and "SET quality_claimed_at = now()" in sql and "OFFSET 0" in sql
    assert params == (120, [5], 32)
    assert [r.photo_id for r in refs] == ["21"]
    assert conn.commits == 1                                      # 잠금은 찜 한 문장 동안만


def test_write_quality_writes_only_lockable_rows_in_one_statement_and_retries_the_rest():
    """잠긴 행(categorize 가 폴더 묶음을 쓰는 중)은 기다리지 않고 건너뛴 뒤 다시 쓴다 — categorize 를 막지도, 교착을 만들지도 않는다."""
    from score.repository.store import DbStore

    conn = _Conn(returning=[[(21,)], [(22,)]])                    # 첫 시도엔 21만 잠겼고, 다음 시도에 22
    sleeps = []
    written = DbStore(SimpleNamespace(), conn).write_quality(
        "worker", {"21": {"technical_score": 0.4}, "22": {}}, sleep=sleeps.append)

    assert written == {"21", "22"}
    first_sql, first_params = conn.executed[0]
    assert "FOR UPDATE OF a SKIP LOCKED" in first_sql and "unnest(%s::bigint[], %s::text[])" in first_sql
    assert "sub_scores = a.sub_scores || v.patch::jsonb" in first_sql and "quality_claimed_at = NULL" in first_sql
    assert first_params == ([21, 22], ['{"technical_score": 0.4}', "{}"])
    assert conn.executed[1][1] == ([22], ["{}"])                  # 남은 행만 다시
    assert len(sleeps) == 1 and conn.commits == 2


def test_write_quality_gives_up_after_retries_and_leaves_lease_to_expire():
    from score.repository.store import DbStore, WRITE_QUALITY_RETRIES

    conn = _Conn(returning=[[] for _ in range(WRITE_QUALITY_RETRIES + 1)])
    sleeps = []
    written = DbStore(SimpleNamespace(), conn).write_quality("worker", {"31": {}}, sleep=sleeps.append)

    assert written == set()
    assert len(conn.executed) == WRITE_QUALITY_RETRIES + 1 and len(sleeps) == WRITE_QUALITY_RETRIES


def test_write_claimed_scores_writes_only_lockable_rows_and_retries_the_rest():
    """워커가 집은 1단계 점수도 잠긴 행(categorize 가 폴더 묶음을 쓰는 중)은 기다리지 않고 건너뛴 뒤 다시 쓴다(wes V54)."""
    from score.repository.store import DbStore

    conn = _Conn(returning=[[(11,)], [(12,)]])                    # 첫 시도엔 11만 잠겼고, 다음 시도에 12
    rows = [PhotoAnalysis(photo_id="11", subjects="couple", sub_scores={"aesthetic_score": 5.0}, pipeline_version=PIPELINE_VERSION,
                          quality_scored=False),
            PhotoAnalysis(photo_id="12", subjects="groom", sub_scores={"technical_score": 0.5}, pipeline_version=PIPELINE_VERSION)]
    sleeps = []
    written = DbStore(SimpleNamespace(), conn).write_claimed_scores("worker", rows, (["11", "12"], np.zeros((2, 4))),
                                                                    sleep=sleeps.append)

    assert written == {"11", "12"}
    first_sql, first_params = conn.executed[0]
    assert "FOR UPDATE OF a SKIP LOCKED" in first_sql and "clip_claimed_at = NULL" in first_sql
    assert "sub_scores = a.sub_scores || v.patch::jsonb" in first_sql and "pipeline_version = v.pipeline_version" in first_sql
    assert "CASE WHEN v.quality THEN now() ELSE a.quality_scored_at END" in first_sql
    assert "clip_embedding" not in first_sql
    assert first_params == ([11, 12], ["couple", "groom"], ['{"aesthetic_score": 5.0}', '{"technical_score": 0.5}'],
                            [PIPELINE_VERSION, PIPELINE_VERSION], [False, True])
    assert conn.executed[1][1][0] == [12]                         # 남은 행만 다시
    assert len(sleeps) == 1 and conn.commits == 2


def test_write_claimed_scores_gives_up_after_retries_and_leaves_lease_to_expire():
    from score.repository.store import DbStore, WRITE_QUALITY_RETRIES

    conn = _Conn(returning=[[] for _ in range(WRITE_QUALITY_RETRIES + 1)])
    rows = [PhotoAnalysis(photo_id="31", subjects="couple", sub_scores={}, pipeline_version=PIPELINE_VERSION, quality_scored=False)]
    sleeps = []
    written = DbStore(SimpleNamespace(), conn).write_claimed_scores("worker", rows, sleep=sleeps.append)

    assert written == set()
    assert len(conn.executed) == WRITE_QUALITY_RETRIES + 1 and len(sleeps) == WRITE_QUALITY_RETRIES


def test_gpu_worker_split_does_stage_one_first_then_quality_when_it_runs_dry(fake_worker):
    w = fake_worker
    w["settings"] = _split_settings(w["settings"])
    w["queue"] = [_refs(1, 2)]
    w["quality_queue"] = [_refs(1, 2)]

    summary = w["module"].loop(w["settings"], stop_on_idle=False, max_batches=2)

    assert w["runs"] == [["1", "2"], ["1", "2"]]
    assert w["stages"] == [pipeline.STAGE_FAST, pipeline.STAGE_QUALITY]
    assert w["claimed"] == [True, True]                            # 찜으로 집은 사진 — write_claimed_scores 로 쓴다
    assert summary["batches"] == 2


def test_gpu_worker_in_one_pass_mode_still_drains_photos_left_with_only_stage_one(fake_worker):
    """한 번에 계산(split 끔): 1단계 대기는 한 번에(full) 계산하고, 그게 비면 두 단계로 돌던 때 1단계만 끝난 사진의 화질 점수를 낸다."""
    w = fake_worker
    w["queue"] = [_refs(1, 2)]
    w["quality_queue"] = [_refs(3)]

    summary = w["module"].loop(w["settings"], stop_on_idle=False, max_batches=2)

    assert w["runs"] == [["1", "2"], ["3"]]
    assert w["stages"] == [pipeline.STAGE_FULL, pipeline.STAGE_QUALITY]
    assert w["claimed"] == [True, True] and summary["batches"] == 2


def test_gpu_worker_marks_missing_previews_in_quality_stage_without_error(fake_worker, monkeypatch):
    """2단계에서 미리보기가 없으면 error 를 쓰지 않는다 — 쓰면 폴더 대상에서 빠진다. 빈 점수로 끝 표시."""
    w = fake_worker
    w["settings"] = _split_settings(w["settings"])

    def download(storage, refs, d, workers=8, missing=None):
        kept = []
        for r in refs:
            (missing.append(r.photo_id) if r.photo_id == "2" else kept.append(r))
        return kept

    monkeypatch.setattr(w["module"], "download_previews", download)
    w["quality_queue"] = [_refs(1, 2)]

    w["module"].loop(w["settings"], stop_on_idle=False, max_batches=1)

    assert "errors" not in w
    assert w["quality_marks"] == [["2"]]
    assert w["runs"] == [["1"]] and w["stages"] == [pipeline.STAGE_QUALITY]


def test_split_flag_reads_from_env(monkeypatch, tmp_path):
    monkeypatch.setenv("SCORE_SPLIT", "1")
    assert Settings.from_env().knobs.split is True
    monkeypatch.setenv("SCORE_SPLIT", "0")
    assert Settings.from_env().knobs.split is False


# ── 얼굴 값 (#164) ────────────────────────────────────────────────────────────
_FACE = {"face_n": 2, "face_measured": 2, "eye_blink": 0.6, "eye_smile": 0.1, "smile": 0.3}
_FACE_KEYS = set(_FACE)


class _FakeFace:
    def __init__(self, boom: bool = False):
        self.boom, self.seen = boom, 0

    def measure(self, image):
        self.seen += 1
        if self.boom:
            raise RuntimeError("landmarker died")
        return dict(_FACE)


def test_face_values_are_stored_next_to_quality_scores(tmp_path, fake_runners, monkeypatch):
    """한 번에 계산할 때: 얼굴 값이 화질 지표와 같은 sub_scores 에 들어간다. 사진마다 한 번만 잰다."""
    store, refs, scored, settings = _world(tmp_path)
    face = _FakeFace()
    monkeypatch.setattr(pipeline, "_load_face", lambda enabled: face if enabled else None)
    new = refs[len(scored):]

    result = pipeline.run(store, "g", new, settings, force=True)

    assert result["processed"] == len(new) and face.seen == len(new)
    sub = {r.photo_id: r for r in store.read_analysis("g")}[new[0].photo_id].sub_scores
    assert {k: sub[k] for k in _FACE} == _FACE and "technical_score" in sub and "sharpness" in sub


def test_face_runner_failure_never_fails_the_photo(tmp_path, fake_runners, monkeypatch):
    """얼굴 값을 재다가 죽어도 사진은 실패가 아니다 — 점수는 그대로 쓰고 얼굴 키는 None 으로 남긴다(이전 값이 남지 않게)."""
    store, refs, scored, settings = _world(tmp_path)
    monkeypatch.setattr(pipeline, "_load_face", lambda enabled: _FakeFace(boom=True))
    new = refs[len(scored):]

    result = pipeline.run(store, "g", new, settings, force=True)

    assert result["processed"] == len(new) and result["failed"] == []
    sub = {r.photo_id: r for r in store.read_analysis("g")}[new[0].photo_id].sub_scores
    assert all(sub[k] is None for k in _FACE_KEYS) and sub["technical_score"] == 0.6


def test_face_values_knob_off_or_runner_missing_writes_no_face_keys(tmp_path, fake_runners, monkeypatch):
    """손잡이를 끄거나 러너를 못 올리면 얼굴 키를 아예 쓰지 않는다."""
    store, refs, scored, _ = _world(tmp_path)
    asked = []
    monkeypatch.setattr(pipeline, "_load_face", lambda enabled: asked.append(enabled))   # None 을 돌려준다
    settings = Settings(out_root=tmp_path / "out", dataset_root=tmp_path / "dataset", knobs=Knobs(write_batch=4, face_values=False))
    new = refs[len(scored):]

    pipeline.run(store, "g", new, settings, force=True)

    assert asked == [False]
    sub = {r.photo_id: r for r in store.read_analysis("g")}[new[0].photo_id].sub_scores
    assert not (_FACE_KEYS & set(sub)) and "technical_score" in sub


def test_face_values_run_in_quality_stage_not_in_fast_stage(tmp_path, fake_runners, monkeypatch):
    """두 단계로 나눌 때: 1단계(폴더가 기다리는 것)는 얼굴을 재지 않고, 2단계(화질 점수)가 잰다."""
    store, refs, scored, settings = _world(tmp_path)
    face = _FakeFace()
    monkeypatch.setattr(pipeline, "_load_face", lambda enabled: face)
    new = refs[len(scored):]

    pipeline.run(store, "g", new, settings, force=True, stage=pipeline.STAGE_FAST)
    assert face.seen == 0
    assert not (_FACE_KEYS & set({r.photo_id: r for r in store.read_analysis("g")}[new[0].photo_id].sub_scores))

    pipeline.run(store, "g", new, settings, force=True, stage=pipeline.STAGE_QUALITY)
    assert face.seen == len(new)
    sub = {r.photo_id: r for r in store.read_analysis("g")}[new[0].photo_id].sub_scores
    assert sub["eye_blink"] == 0.6 and sub["technical_score"] == 0.6 and "aesthetic_score" in sub


def test_load_face_returns_none_when_runner_cannot_start(monkeypatch):
    """러너를 올리다 죽으면(라이브러리 · 모델 파일) None — 점수 계산은 얼굴 값 없이 계속된다."""
    from score.infrastructure.runners import face as face_module

    def boom():
        raise OSError("libGL.so.1: cannot open shared object file")

    monkeypatch.setattr(face_module, "FaceRunner", boom)
    assert pipeline._load_face(True) is None and pipeline._load_face(False) is None


def test_main_faces_keeps_two_tallest_drops_small_ones_and_orders_left_to_right():
    from score.infrastructure.runners.face import main_faces

    big_right, big_left, small, tiny = (600, 100, 80, 100), (200, 110, 70, 90), (400, 300, 30, 40), (50, 50, 10, 12)
    assert main_faces([]) == []
    assert main_faces([tiny]) == [tiny]
    assert main_faces([small, big_right, tiny, big_left]) == [big_left, big_right]   # 큰 둘만, 왼쪽부터
    assert main_faces([big_right, small]) == [big_right]                             # 절반에 못 미치는 얼굴은 주인공이 아니다


def _measuring_runner(shapes_by_x: dict):
    """모델 없이 계산만 보는 FaceRunner — 상자의 x 로 블렌드셰이프(또는 None = 못 잼)를 고른다.
    dict 대신 x 의 list 를 주면 검출만 하는 러너(`landmarks=False`)다 — 값은 LoRA 측정기가 잰다."""
    from score.infrastructure.runners.face import FaceRunner

    runner = object.__new__(FaceRunner)
    runner.landmarks = isinstance(shapes_by_x, dict)
    runner.detect = lambda image: [(float(x), 8.0, 16.0, 20.0) for x in shapes_by_x]
    runner.blendshapes = lambda image, box: shapes_by_x[int(box[0])]   # 검출만 하는 러너(xs 가 list)는 부르지 않는다
    return runner


_BLINKING = {"eyeBlinkLeft": 0.2, "eyeBlinkRight": 0.7, "mouthSmileLeft": 0.1, "mouthSmileRight": 0.3}
_SMILING = {"eyeBlinkLeft": 0.1, "eyeBlinkRight": 0.1, "mouthSmileLeft": 0.8, "mouthSmileRight": 0.8}


def test_face_measure_reports_worst_eye_its_smile_and_mean_smile():
    """가장 감긴 얼굴의 눈 값과 그 얼굴의 웃음, 주인공 평균 웃음. 랜드마크가 실패한 얼굴은 세지 않는다."""
    img = Image.new("RGB", (64, 80))

    out = _measuring_runner({4: _BLINKING, 40: _SMILING}).measure(img)
    assert out["face_n"] == 2 and out["face_measured"] == 2 and out["face_src"] == "mp"
    assert out["eye_blink"] == 0.7 and out["eye_smile"] == pytest.approx(0.2) and out["smile"] == pytest.approx(0.5)
    assert out["faces"][0] == {"box": [0.0625, 0.1, 0.25, 0.25], "blink": 0.7, "smile": pytest.approx(0.2), "src": "mp"}
    assert "_pending" not in out

    out = _measuring_runner({4: None, 40: _SMILING}).measure(img)
    assert out["face_n"] == 2 and out["face_measured"] == 1 and out["eye_blink"] == 0.1 and out["smile"] == pytest.approx(0.8)
    assert out["faces"][0]["src"] is None and out["faces"][0]["blink"] is None

    out = _measuring_runner({4: None}).measure(img)
    assert out["face_n"] == 1 and out["face_measured"] == 0 and out["eye_blink"] is None and out["face_src"] is None


# ── 얼굴 값을 LoRA 측정기로 재기 (#170, face_source = lora) ───────────────────
class _FakeLora:
    """크롭마다 [눈 감김, 웃음] — 묶음 안 순서대로 0.9·0.05, 0.2·0.6 을 번갈아 낸다."""

    def __init__(self, boom: bool = False):
        self.boom, self.batches = boom, []

    def predict(self, crops):
        self.batches.append([c.size for c in crops])
        if self.boom:
            raise RuntimeError("cuda out of memory")
        return np.array([[0.9, 0.05], [0.2, 0.6]] * len(crops), dtype=np.float32)[:len(crops)]


def _lora_scorer(lora, xs=(4, 40)):
    scorer = object.__new__(pipeline.Scorer)
    scorer.face, scorer.face_lora = _measuring_runner(list(xs)), lora
    return scorer


def test_detector_only_runner_hands_over_a_crop_per_face_and_no_values():
    out = _measuring_runner([4, 40]).measure(Image.new("RGB", (64, 80)))
    assert [(index, crop.size) for index, crop in out["_pending"]] == [(0, (256, 256)), (1, (256, 256))]
    assert out["face_n"] == 2 and out["face_measured"] == 0 and out["eye_blink"] is None


def test_lora_measures_every_face_in_one_batch_and_sets_photo_values():
    """사진 여러 장의 얼굴을 한 묶음으로 추론하고, 사진의 값을 그 얼굴들로 낸다. 얼굴 값이 아닌 dict 는 건드리지 않는다."""
    scorer = _lora_scorer(_FakeLora())
    img = Image.new("RGB", (64, 80))
    two, plain = scorer.face_values(img), {"sharpness": 1.0}
    scorer.face = _measuring_runner([4])
    one = scorer.face_values(img)

    assert scorer.fill_faces([two, plain, one]) == 3
    assert scorer.face_lora.batches == [[(256, 256)] * 3]
    assert (two["face_n"], two["face_measured"], two["face_src"]) == (2, 2, "lora")
    assert two["eye_blink"] == pytest.approx(0.9) and two["eye_smile"] == pytest.approx(0.05) and two["smile"] == pytest.approx(0.325)
    assert two["faces"][1] == {"box": two["faces"][1]["box"], "blink": pytest.approx(0.2), "smile": pytest.approx(0.6), "src": "lora"}
    assert one["eye_blink"] == pytest.approx(0.9) and one["face_measured"] == 1
    assert "_pending" not in two and "_pending" not in one and plain == {"sharpness": 1.0}


def test_lora_failure_leaves_faces_unmeasured_and_never_leaks_crops():
    scorer = _lora_scorer(_FakeLora(boom=True))
    values = scorer.face_values(Image.new("RGB", (64, 80)))

    assert scorer.fill_faces([values]) == 0
    assert "_pending" not in values and values["face_n"] == 2 and values["eye_blink"] is None and values["faces"][0]["src"] is None


def test_lora_values_reach_the_store_in_both_paths(tmp_path, fake_runners, monkeypatch):
    """한 번에 계산할 때도, 화질 단계에서도 LoRA 로 잰 값이 저장된다. 크롭은 저장되지 않는다."""
    import json

    store, refs, scored, _ = _world(tmp_path)
    settings = Settings(out_root=tmp_path / "out", dataset_root=tmp_path / "dataset", knobs=Knobs(write_batch=4, face_source="lora"))
    asked = []
    monkeypatch.setattr(pipeline, "_load_face_measurer",
                        lambda source, enabled, device, fp16: asked.append((source, enabled)) or (_measuring_runner([4, 40]), _FakeLora()))
    new = refs[len(scored):]

    result = pipeline.run(store, "g", new, settings, force=True)
    sub = {r.photo_id: r for r in store.read_analysis("g")}[new[0].photo_id].sub_scores
    assert asked == [("lora", True)] and result["facesFilled"] == 2 * len(new)
    assert sub["face_src"] == "lora" and sub["face_measured"] == 2 and sub["eye_blink"] is not None and "technical_score" in sub
    assert sub["faces"][0]["src"] == "lora" and "_pending" not in sub and json.dumps(sub)

    result = pipeline.run(store, "g", new, settings, force=True, stage=pipeline.STAGE_QUALITY)
    sub = {r.photo_id: r for r in store.read_analysis("g")}[new[0].photo_id].sub_scores
    assert result["facesFilled"] == 2 * len(new) and sub["face_src"] == "lora" and "_pending" not in sub


def test_face_measurer_falls_back_to_mediapipe_when_lora_cannot_start(monkeypatch):
    """측정기를 못 올리면(백본 없는 이미지 등) MediaPipe 러너로 물러난다. 얼굴 값을 껐으면 아무것도 올리지 않는다."""
    import score.infrastructure.runners.face as face_module

    class Detector:
        def __init__(self, landmarks=True):
            self.landmarks = landmarks

    def boom(**kwargs):
        raise OSError("DINOv3 가 캐시에 없다")

    monkeypatch.setattr(face_module, "FaceRunner", Detector)
    monkeypatch.setitem(__import__("sys").modules, "score.infrastructure.runners.face_lora", SimpleNamespace(FaceValueRunner=boom))
    face, lora = pipeline._load_face_measurer("lora", True, None, False)
    assert face.landmarks is True and lora is None
    monkeypatch.setitem(__import__("sys").modules, "score.infrastructure.runners.face_lora", SimpleNamespace(FaceValueRunner=lambda **kw: "student"))
    face, lora = pipeline._load_face_measurer("lora", True, None, False)
    assert face.landmarks is False and lora == "student"
    face, lora = pipeline._load_face_measurer("mediapipe", True, None, False)
    assert face.landmarks is True and lora is None
    assert pipeline._load_face_measurer("lora", False, None, False) == (None, None)


def test_face_source_defaults_to_mediapipe_and_reads_from_env(monkeypatch):
    monkeypatch.delenv("SCORE_FACE_SOURCE", raising=False)
    assert Settings.from_env().knobs.face_source == "mediapipe"
    monkeypatch.setenv("SCORE_FACE_SOURCE", "lora")
    assert Settings.from_env().knobs.face_source == "lora"


def test_merge_lora_adds_scaled_low_rank_update_to_the_matching_weight():
    import torch

    from score.infrastructure.runners.face_lora import merge_lora

    state = {"layer.0.attention.q_proj.weight": torch.zeros(3, 3), "layer.0.attention.k_proj.weight": torch.ones(3, 3)}
    lora = {"layer.0.attention.q_proj.lora_A": torch.tensor([[1.0, 0.0, 2.0]]), "layer.0.attention.q_proj.lora_B": torch.tensor([[1.0], [0.0], [3.0]])}
    assert merge_lora(state, lora, scale=2.0) == 1
    assert state["layer.0.attention.q_proj.weight"].tolist() == [[2.0, 0.0, 4.0], [0.0, 0.0, 0.0], [6.0, 0.0, 12.0]]
    assert state["layer.0.attention.k_proj.weight"].eq(1).all()



def test_classical_marks_black_and_white_photos(tmp_path):
    from score.service import classical

    rng = np.random.default_rng(1)
    color = Image.fromarray(rng.integers(0, 255, (300, 400, 3), dtype=np.uint8))
    gray_path = tmp_path / "bw.jpg"
    color.convert("L").convert("RGB").save(gray_path, quality=82)     # JPEG 색 잡음이 섞여도 흑백이다
    assert classical.measure(color)["is_bw"] == 0
    assert classical.measure(str(gray_path))["is_bw"] == 1


def test_face_values_flag_reads_from_env(monkeypatch, tmp_path):
    monkeypatch.setenv("SCORE_FACE_VALUES", "0")
    assert Settings.from_env().knobs.face_values is False
    monkeypatch.delenv("SCORE_FACE_VALUES")
    assert Settings.from_env().knobs.face_values is True


def test_face_values_default_is_off_on_lambda_unless_set(monkeypatch):
    """Lambda 에서는 MediaPipe 가 프로세스를 죽인다(#166) — 기본은 끔, 명시한 값은 그대로 따른다."""
    monkeypatch.delenv("SCORE_FACE_VALUES", raising=False)
    monkeypatch.delenv("AWS_LAMBDA_FUNCTION_NAME", raising=False)
    assert Settings.from_env().knobs.face_values is True
    monkeypatch.setenv("AWS_LAMBDA_FUNCTION_NAME", "wes-score")
    assert Settings.from_env().knobs.face_values is False
    monkeypatch.setenv("SCORE_FACE_VALUES", "1")
    assert Settings.from_env().knobs.face_values is True

