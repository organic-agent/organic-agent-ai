"""SCORE 본체 — 사진별 점수. 갤러리 전수, CPU, torch. VLM 없음.

    ARNIQA(spaq)                → technical_score
    CLIP ViT-L/14 + LAION MLP   → aesthetic_score
        CLIP 벡터는 DB 에 저장하지 않는다(wes V54 — 읽는 기능이 없다). 로컬 저장소만 실험용으로 파일에 남긴다
        같은 벡터에 텍스트 프롬프트를 대어 subjects(피사체)도 여기서
    고전 지표                    → sharpness · highlight_clip · shadow_clip · mean_luma · is_bw (sub_scores)
    얼굴 값(YuNet + MediaPipe)   → face_n · face_measured · eye_blink · eye_smile · smile (sub_scores, #164)
      face_source = lora 면      → YuNet 검출 뒤 값은 DINOv3 + LoRA 측정기가 잰다. 같은 키 + face_src · faces (GPU 이미지, #170)
    → store.write_scores  (subjects · sub_scores · pipeline_version 만 — GPU 워커가 집은 사진은 write_claimed_scores)

한 장은 한 번만 디코드해서(1024px PIL) 세 러너에 넘기고, CLIP 은 `clip_batch` 장씩, ARNIQA 는 `arniqa_batch` 장씩 한 forward 로
묶는다(#51 · #68). 배치가 실패하면 그 묶음만 한 장씩으로 물러난다 — 한 장 실패가 묶음·잡을 죽이지 않는다.
GPU(#68)에서는 디코드·classical 을 `decode_workers` 스레드가 두 묶음 앞서 준비한다 — 그러지 않으면 GPU 가 4 vCPU 의 JPEG
디코드를 기다리며 논다. Lambda(CPU) 는 0 이라 예전처럼 한 스레드에서 순서대로.
준비 스레드 풀은 `Scorer` 가 들고 배치 사이에도 유지한다. 호출자(GPU 워커)가 `peek_next` 로 다음 배치를 알려 주면, 이번 배치의
마지막 묶음들을 계산하는 동안 다음 배치의 첫 묶음들을 미리 준비해 둔다(③ 배치 경계 거품 — 전에는 배치마다 풀을 새로 만들어
첫 묶음 준비를 메인 스레드가 그냥 기다렸다). 묶음 구성은 배치 안에서 그대로라 값은 바뀌지 않는다.
사진마다 독립이라 재개가 쉽다: 같은 PIPELINE_VERSION 이 저장된 사진은 건너뛴다.
`write_batch` 장마다 commit 하고, `remaining_seconds` 가 있으면(Lambda) 배치 경계에서 데드라인을 보고 멈춘다 —
결과의 `stopped`·`remaining` 으로 드러나고, 재호출은 handler 의 몫이다(embedder #24 와 같은 규칙).
임베더(DINOv3) 벡터 유무는 보지 않는다 — 그건 categorize 의 입력 조건이다.

단계(wes #274 2물결, `Knobs.split`): 한 번에(`full`, 기본·Lambda) / 1단계(`fast` — 축소 디코드 + CLIP·피사체·미학, 폴더가 기다리는
것) / 2단계(`quality` — 1024 디코드 + ARNIQA·화질 지표, 추천만 쓰는 것). 1단계는 `technical_score` 키를 쓰지 않는다 — categorize 가
그 키로 "화질 점수 있음"을 읽는다. 2단계는 실패해도 `error` 에 쓰지 않고 빈 점수로 끝 표시만 남긴다.
"""

from __future__ import annotations

import logging
import time
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime, timezone
from typing import Callable

import numpy as np

from score.config.settings import FACE_SOURCE_LORA, FACE_SOURCE_MEDIAPIPE, PIPELINE_VERSION, Settings
from score.domain.photo import FACE_UNMEASURED, PhotoAnalysis, PhotoRef
from score.domain.run import ScoreResult
from score.infrastructure.images import load_for_clip, load_image
from score.repository.store import Store

log = logging.getLogger(__name__)

UNKNOWN = "unknown"

#: 점수 단계. full = 한 번에(지금까지의 동작), fast = 1단계, quality = 2단계.
STAGE_FULL = "full"
STAGE_FAST = "fast"
STAGE_QUALITY = "quality"


#: 디코드 스레드가 앞서 준비해 두는 묶음 수. 묶음 = clip_batch 장. 2 면 메모리의 PIL 이미지는 세 묶음을 넘지 않는다.
PREFETCH_CHUNKS = 2


def _compute_env(device: str | None = None) -> str:
    """torch 스레드 · CPU 수 · 장치 — Lambda 에서 실제로 몇 코어를 쓰는지, GPU 면 어떤 GPU 인지 로그로 남긴다(#51 · #68)."""
    import os

    try:
        import torch

        from score.infrastructure.device import describe

        dev = f" device={describe(device)}" if device else ""
        return f"torch_threads={torch.get_num_threads()} interop={torch.get_num_interop_threads()} cpu_count={os.cpu_count()}{dev}"
    except Exception:  # noqa: BLE001 — 테스트의 가짜 러너 환경
        return f"cpu_count={os.cpu_count()} device={device}"


def _load_runners():
    """torch 러너는 여기서만 import 한다 — 재개 판정만 하고 끝나는 호출은 모델을 올리지 않는다.
    `TORCH_NUM_THREADS` 가 있으면 torch 스레드 수를 그 값으로 — Lambda 의 cpu_count 와 실제 vCPU 가 다를 때 실험용(#51)."""
    import os

    threads = os.environ.get("TORCH_NUM_THREADS")
    if threads:
        import torch

        torch.set_num_threads(int(threads))
    from score.infrastructure.runners import ArniqaRunner, LaionRunner
    from score.service import classical
    from score.service.subjects import SubjectsTagger
    return classical, ArniqaRunner, LaionRunner, SubjectsTagger


def _load_face(enabled: bool):
    """얼굴 러너(#164). 못 올리면 None — 얼굴 값은 추천의 재료일 뿐이라 없다고 점수 전체를 막지 않는다.
    이미지 빌드는 러너를 한 번 만들어 보므로(Dockerfile) 깨진 설치는 배포 전에 드러난다."""
    if not enabled:
        return None
    try:
        from score.infrastructure.runners.face import FaceRunner
        return FaceRunner()
    except Exception as exc:  # noqa: BLE001
        log.error("[score] 얼굴 러너를 올리지 못했다 — 얼굴 값 없이 계속한다: %s", exc)
        return None


def _load_face_measurer(source: str, enabled: bool, device: str | None, fp16: bool):
    """(얼굴 러너, LoRA 측정기) — `face_source` 가 lora 면 검출만 하는 러너와 측정기를, 아니면 MediaPipe 러너만 올린다(#170).

    측정기를 못 올리면(백본이 없는 이미지 · 가중치가 안 맞음) MediaPipe 로 물러난다 — 얼굴 값이 통째로 비는 것보다 낫다.
    얼굴 값을 껐으면 둘 다 None."""
    if not enabled:
        return _load_face(False), None
    if source == FACE_SOURCE_LORA:
        try:
            from score.infrastructure.runners.face import FaceRunner
            from score.infrastructure.runners.face_lora import FaceValueRunner
            return FaceRunner(landmarks=False), FaceValueRunner(device=device, fp16=fp16)
        except Exception as exc:  # noqa: BLE001
            log.error("[score] 얼굴 값 측정기(LoRA)를 올리지 못했다 — MediaPipe 로 잰다: %s", exc)
    elif source != FACE_SOURCE_MEDIAPIPE:
        log.error("[score] 모르는 face_source %r — MediaPipe 로 잰다", source)
    return _load_face(True), None


def _as_dt(value) -> datetime | None:
    """DB 는 timestamptz(datetime), 로컬은 ISO 문자열. tz 없는 값은 UTC 로 본다."""
    if value is None:
        return None
    dt = datetime.fromisoformat(value) if isinstance(value, str) else value
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


class Scorer:
    """러너·태거를 한 번 올려 여러 배치에 재사용한다(#75). Lambda 는 호출마다 하나, GPU 워커는 프로세스에 하나.

    `run()` 이 대상 선정(재개 판정)을 하고 `score()` 가 계산·적재를 한다 — 워커는 집기(claim)로 대상이 이미 정해져 있어
    `run(force=True, scorer=…)` 로 부른다."""

    def __init__(self, settings: Settings) -> None:
        k = settings.knobs
        t0 = time.monotonic()
        classical, ArniqaRunner, LaionRunner, SubjectsTagger = _load_runners()
        self.classical = classical
        self.laion = LaionRunner(device=k.device, fp16=k.fp16)
        self.arniqa = ArniqaRunner(long_edge=k.arniqa_long_edge, device=k.device, fp16=k.fp16)
        self.device = getattr(self.laion, "device", None)
        self.tagger = SubjectsTagger(self.laion) if k.subjects_zero_shot else None
        self.face, self.face_lora = _load_face_measurer(k.face_source, k.face_values, k.device, k.fp16)
        #: 준비 스레드 풀 — 배치 사이에 유지한다(③). `decode_workers` 가 0 이면 만들지 않는다.
        self._pool: ThreadPoolExecutor | None = None
        self._pool_workers = 0
        #: 다음 배치를 위해 미리 건 준비 — {photo_id: (경로, Future)}. 같은 단계(`_carry_mode`)의 다음 `score()` 가 꺼내 쓴다.
        self._carry: dict[str, tuple[str, Future]] = {}
        self._carry_mode: str | None = None
        self.load_seconds = time.monotonic() - t0
        log.info("[score] 러너 로드 %.1fs · %s · clip_batch=%d arniqa_batch=%d fp16=%s decode_workers=%d",
                 self.load_seconds, _compute_env(self.device), k.clip_batch, k.arniqa_batch, k.fp16, k.decode_workers)

    def _prep_pool(self, workers: int) -> ThreadPoolExecutor | None:
        """배치 사이에 유지하는 준비 스레드 풀. 스레드 수가 바뀌면 새로 만든다."""
        if workers <= 0:
            return None
        if self._pool is None or self._pool_workers != workers:
            if self._pool is not None:
                self._pool.shutdown(wait=False, cancel_futures=True)
            self._pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="prep")
            self._pool_workers = workers
        return self._pool

    def _drop_carry(self) -> None:
        """미리 건 준비를 버린다 — 다음 배치가 다른 단계이거나 오지 않을 때."""
        for _, future in self._carry.values():
            future.cancel()
        self._carry, self._carry_mode = {}, None

    def close(self) -> None:
        """준비 스레드 풀을 닫는다. 워커가 끝날 때 · `run()` 이 직접 만든 Scorer 를 다 쓴 뒤 부른다."""
        self._drop_carry()
        if self._pool is not None:
            self._pool.shutdown(wait=False, cancel_futures=True)
            self._pool, self._pool_workers = None, 0

    def warm_up(self) -> float:
        """cuda 일 때 더미 1장을 한 번 돌린다(#79) — cuDNN 자동 튜닝·가중치 페이지 캐시를 첫 실제 배치 앞에서 치른다.
        cpu·mps 는 건너뛴다. 실패해도 예외를 내지 않는다(워밍은 최적화일 뿐)."""
        if self.device != "cuda":
            return 0.0
        t0 = time.monotonic()
        try:
            from PIL import Image

            dummy = Image.new("RGB", (683, 1024), (128, 128, 128))
            self.laion.embed_batch([dummy])
            self.arniqa.score_batch([dummy])
            if self.face_lora is not None:
                self.face_lora.predict([Image.new("RGB", (256, 256), (128, 128, 128))])
        except Exception as exc:  # noqa: BLE001
            log.warning("[score] 워밍 실패 (무시): %s", exc)
        took = time.monotonic() - t0
        log.info("[score] 워밍 %.1fs", took)
        return took

    def face_values(self, img) -> dict:
        """디코드한 사진의 얼굴 값(#164). 러너가 없으면 빈 dict(키를 쓰지 않는다), 재다가 죽으면 None 값 — 사진은 실패가 아니다."""
        if self.face is None:
            return {}
        try:
            return self.face.measure(img)
        except Exception as exc:  # noqa: BLE001
            log.warning("[score] 얼굴 값 실패 (%s) — 빈 값으로 둔다", exc)
            return dict(FACE_UNMEASURED)

    def fill_faces(self, measured: list[dict]) -> int:
        """LoRA 측정기로 얼굴 값을 잰다(#170, `face_source` = lora). `measured` 는 `face_values` 가 낸 dict 들이고 제자리에서 고친다.

        검출만 하는 얼굴 러너가 `_pending` 에 담아 둔 크롭을 묶음째 한 번에 추론하고(GPU), 사진의 값을 다시 낸다.
        추론이 죽으면 그 묶음의 얼굴은 값 없이 남는다 — 사진은 실패가 아니다. `_pending` 은 저장하는 키가 아니라 여기서 반드시 꺼낸다.
        MediaPipe 로 잴 때는 `_pending` 이 없어 아무 일도 하지 않는다. 잰 얼굴 수를 돌려준다."""
        pending = [(values, index, crop) for values in measured for index, crop in values.pop("_pending", ())]
        if not pending or self.face_lora is None:
            return 0
        try:
            predicted = self.face_lora.predict([crop for _, _, crop in pending])
        except Exception as exc:  # noqa: BLE001
            log.warning("[score] 얼굴 값 측정기(LoRA) 실패 (%s) — 얼굴 %d개는 값 없이 둔다", exc, len(pending))
            return 0
        from score.infrastructure.runners.face import SRC_LORA, summarize

        touched: dict[int, dict] = {}
        for (values, index, _), (blink, smile) in zip(pending, predicted):
            values["faces"][index].update(blink=float(blink), smile=float(smile), src=SRC_LORA)
            touched[id(values)] = values
        for values in touched.values():
            values.update(summarize(values["faces"]))
        return len(pending)

    def score(self, store: Store, gallery: str, todo: list[PhotoRef], settings: Settings, result: ScoreResult,
              stage: dict[str, float], remaining_seconds: Callable[[], float] | None = None,
              mode: str = STAGE_FULL, claimed: bool = False,
              peek_next: Callable[[], list[PhotoRef] | None] | None = None) -> None:
        """`todo` 를 계산해 store 에 쓴다. result·stage 를 채운다(호출자가 만든 것).
        `mode` 가 fast 면 1단계만 — 축소 디코드로 CLIP·피사체·미학만 내고 ARNIQA·화질 지표는 건너뛴다.
        `claimed` 면 GPU 워커가 찜으로 집은 사진이다 — 잠긴 행을 건너뛰고 다시 쓰는 `write_claimed_scores` 로 쓴다.
        `peek_next` 는 같은 단계의 다음 배치를 기다리지 않고 돌려준다(아직 모르면 None). 주면 이번 배치의 끝 무렵 빈 준비
        자리에 다음 배치의 첫 묶음들을 건다 — 미리 준비하는 범위는 지금처럼 두 묶음 앞까지다. 다음 `score()` 가 그것을 꺼내 쓰고,
        꺼내 쓴 장수는 `stage["carried"]` 다."""
        k = settings.knobs
        fast = mode == STAGE_FAST
        classical, laion, arniqa, tagger = self.classical, self.laion, self.arniqa, self.tagger
        result.subjects_used = tagger is not None
        stage["load"] = self.load_seconds
        #: 장별 누적 시간 — 어디서 시간이 가는지 로그로 본다(#51). decode·clip·arniqa 는 묶음 단위라 묶음 시간을 장수로 나눈다.
        #: 프리페치(decode_workers > 0)면 decode 는 "묶음이 준비되길 기다린 벽시계", classical 은 스레드 안에서 잰 CPU 시간이라
        #: 추론과 겹친다 — 둘을 더해 장당 시간으로 읽으면 안 된다.
        t_stage = {"decode": 0.0, "clip": 0.0, "arniqa": 0.0, "classical": 0.0, "face_lora": 0.0, "tag": 0.0, "write": 0.0}

        def flush(rows: list[PhotoAnalysis], clips: dict[str, np.ndarray]) -> None:
            ids = [r.photo_id for r in rows]
            C = np.stack([clips[i] for i in ids]) if ids else np.zeros((0, 768))
            if claimed:
                store.write_claimed_scores(gallery, rows, (ids, C))
            else:
                store.write_scores(gallery, rows, (ids, C))

        def prepare(ref: PhotoRef) -> tuple[object, dict, float, object, object]:
            """CPU 만 쓰는 준비 — 디코드 1회 + classical + 러너별 전처리(CLIP 224 · ARNIQA uint8). 스레드에서 돈다 —
            GPU forward 를 제외한 장당 CPU 일이 전부 여기 있어야 메인 스레드(GPU)가 기다리지 않는다(#68).
            1단계는 CLIP 만 보므로 축소 디코드하고 classical·ARNIQA 전처리를 건너뛴다."""
            if fast:
                img = load_for_clip(ref.path)
                return img, {}, 0.0, laion.prepare(img), None
            img = load_image(ref.path)
            t = time.monotonic()
            cl = {**classical.measure(img), **self.face_values(img)}   # 장별 CPU 지표 — 얼굴 값도 여기서(스레드)
            t_cl = time.monotonic() - t
            return img, cl, t_cl, laion.prepare(img), arniqa.prepare(img)

        def embed_chunk(chunk: list[PhotoRef], futures: list[Future] | None) -> list[tuple]:
            """[(ref, 이미지, CLIP 벡터, classical, ARNIQA 점수, 오류)] — 디코드는 한 번, CLIP·ARNIQA 는 묶어서.
            실패한 장은 오류를 들고 나온다."""
            loaded: list[tuple[PhotoRef, object, dict, object]] = []
            arniqa_in: dict[str, object] = {}
            out: dict[str, list] = {}
            t = time.monotonic()
            for j, ref in enumerate(chunk):
                try:
                    img, cl, t_cl, clip_x, arniqa_x = futures[j].result() if futures is not None else prepare(ref)
                    t_stage["classical"] += t_cl
                    loaded.append((ref, img, cl, clip_x))
                    arniqa_in[ref.photo_id] = arniqa_x
                except Exception as exc:  # noqa: BLE001
                    out[ref.photo_id] = [ref, None, None, None, None, exc]
            t_stage["decode"] += time.monotonic() - t
            t = time.monotonic()
            result.faces_filled += self.fill_faces([cl for _, _, cl, _ in loaded])
            t_stage["face_lora"] += time.monotonic() - t
            t = time.monotonic()
            if loaded:
                try:
                    embs = laion.embed_prepared([x for _, _, _, x in loaded])
                    for (ref, img, cl, _), emb in zip(loaded, embs):
                        out[ref.photo_id] = [ref, img, emb, cl, None, None]
                except Exception as exc:  # noqa: BLE001 — 묶음이 죽으면 한 장씩 물러난다
                    log.warning("CLIP 배치 %d장 실패(%s) — 한 장씩 재시도", len(loaded), exc)
                    for ref, img, cl, _ in loaded:
                        try:
                            out[ref.photo_id] = [ref, img, laion.embed(img), cl, None, None]
                        except Exception as exc1:  # noqa: BLE001
                            out[ref.photo_id] = [ref, img, None, cl, None, exc1]
            t_stage["clip"] += time.monotonic() - t
            t = time.monotonic()
            alive = [out[ref.photo_id] for ref in chunk if out[ref.photo_id][5] is None]
            if fast:
                return [tuple(out[ref.photo_id]) for ref in chunk]
            step = max(1, k.arniqa_batch)
            for start in range(0, len(alive), step):
                group = alive[start:start + step]
                try:
                    for entry, tech in zip(group, arniqa.score_prepared([arniqa_in[e[0].photo_id] for e in group])):
                        entry[4] = tech["technical_score"]
                except Exception as exc:  # noqa: BLE001 — 묶음이 죽으면 한 장씩 물러난다
                    log.warning("ARNIQA 배치 %d장 실패(%s) — 한 장씩 재시도", len(group), exc)
                    for entry in group:
                        try:
                            entry[4] = arniqa.score(entry[1])["technical_score"]
                        except Exception as exc1:  # noqa: BLE001
                            entry[5] = exc1
            t_stage["arniqa"] += time.monotonic() - t
            return [tuple(out[ref.photo_id]) for ref in chunk]

        rows: list[PhotoAnalysis] = []
        clips: dict[str, np.ndarray] = {}
        t_photo = 0.0
        longest_batch = 0.0
        batch_started = time.monotonic()
        done = 0
        i = 0
        chunk_size = max(1, k.clip_batch)
        chunks = [todo[start:start + chunk_size] for start in range(0, len(todo), chunk_size)]
        executor = self._prep_pool(k.decode_workers)
        pending: dict[int, list[Future]] = {}
        # 앞 배치가 미리 걸어 둔 준비를 넘겨받는다. 단계가 다르거나 이번 대상에 없는 사진의 준비는 버린다.
        carry = self._carry if self._carry_mode == mode else {}
        if carry is not self._carry:
            self._drop_carry()
        self._carry, self._carry_mode = {}, None
        wanted = {ref.photo_id for ref in todo}
        for pid in [pid for pid in carry if pid not in wanted]:
            carry.pop(pid)[1].cancel()
        carried = 0
        next_chunks: list[list[PhotoRef]] | None = None

        def take_or_submit(ref: PhotoRef) -> Future:
            nonlocal carried
            entry = carry.pop(ref.photo_id, None)
            if entry is not None and entry[0] == ref.path:
                carried += 1
                return entry[1]
            if entry is not None:
                entry[1].cancel()
            return executor.submit(prepare, ref)

        def prefetch(ci: int) -> None:
            nonlocal next_chunks
            if executor is None:
                return
            if ci < len(chunks):
                if ci not in pending:
                    pending[ci] = [take_or_submit(ref) for ref in chunks[ci]]
                return
            # 이번 배치는 다 걸었다 — 남은 준비 자리에 다음 배치의 묶음을 건다(같은 단계일 때만, 호출자가 알려 줄 때만).
            if peek_next is None or result.stopped:
                return
            if next_chunks is None:
                upcoming = peek_next()
                if not upcoming:
                    return
                next_chunks = [upcoming[start:start + chunk_size] for start in range(0, len(upcoming), chunk_size)]
            nci = ci - len(chunks)
            if nci < len(next_chunks):
                for ref in next_chunks[nci]:
                    if ref.photo_id not in self._carry:
                        self._carry[ref.photo_id] = (ref.path, executor.submit(prepare, ref))
                self._carry_mode = mode

        try:
            for ci, chunk in enumerate(chunks):
                for ahead in range(ci, ci + PREFETCH_CHUNKS + 1):
                    prefetch(ahead)
                t_chunk = time.monotonic()
                prepared = embed_chunk(chunk, pending.pop(ci, None))
                t_shared = (time.monotonic() - t_chunk) / max(1, len(prepared))   # 디코드+CLIP+ARNIQA 몫을 장별로 나눈다
                for ref, img, clip_emb, cl, tech, err in prepared:
                    i += 1
                    t0 = time.monotonic()
                    try:
                        if err is not None:
                            raise err
                        aes = laion.score_from_embedding(clip_emb)
                        sub = {"aesthetic_score": aes} if fast else {"technical_score": tech, "aesthetic_score": aes, **cl}
                        subjects = UNKNOWN
                        t = time.monotonic()
                        if tagger is not None:
                            subjects, margin = tagger.tag(clip_emb)
                            sub["subjects_margin"] = margin
                        t_stage["tag"] += time.monotonic() - t
                        rows.append(PhotoAnalysis(photo_id=ref.photo_id, subjects=subjects,
                                                  sub_scores=sub, pipeline_version=PIPELINE_VERSION,
                                                  quality_scored=not fast))
                        clips[ref.photo_id] = clip_emb
                        result.processed += 1
                        t_photo += time.monotonic() - t0 + t_shared
                        if i % 20 == 0 or i == len(todo):
                            log.info("  %d/%d  (%.2fs/장)  %s", i, len(todo), t_photo / i,
                                     " ".join(f"{k}={v / i:.2f}" for k, v in t_stage.items()))
                    except Exception as exc:  # noqa: BLE001 — 한 장 실패가 잡을 죽이면 안 된다
                        log.exception("사진 실패 %s: %s", ref.photo_id, exc)
                        result.failed.append(ref.photo_id)
                    done = i

                    if len(rows) >= k.write_batch or i == len(todo):
                        t = time.monotonic()
                        flush(rows, clips)
                        t_stage["write"] += time.monotonic() - t
                        rows, clips = [], {}
                        longest_batch = max(longest_batch, time.monotonic() - batch_started)
                        batch_started = time.monotonic()
                        if remaining_seconds is not None and i < len(todo):
                            budget = longest_batch + settings.stop_margin_seconds
                            left = remaining_seconds()
                            if left < budget:
                                result.stopped = True
                                log.warning("[score] 갤러리 %s: 남은 시간 %.0fs < 배치 예산 %.0fs — 배치 경계에서 멈춤 (남은 %d장)",
                                            gallery, left, budget, len(todo) - i)
                                break
                if result.stopped:
                    break
        finally:
            # 이번 배치에서 꺼내 쓰지 않은 준비만 거둔다(멈춤 · 예외). 풀과 다음 배치 몫(`self._carry`)은 남긴다.
            for futures in pending.values():
                for future in futures:
                    future.cancel()
            for _, future in carry.values():
                future.cancel()

        result.remaining = len(todo) - done
        stage["photos"] = t_photo
        stage["carried"] = float(carried)
        stage.update(t_stage)

    def score_quality(self, store: Store, gallery: str, todo: list[PhotoRef], settings: Settings, result: ScoreResult,
                      stage: dict[str, float]) -> None:
        """2단계 — 1024 디코드 + classical + ARNIQA 를 계산해 `write_quality` 한 문장 배치로 쓴다. 집을 때 찜만 찍고 commit 했으므로
        계산 중에는 행을 잠그지 않는다(wes #274 R-2-2 방식 B).

        CLIP·피사체는 1단계가 이미 냈다. 한 장이 실패해도 그 장은 빈 점수로 끝 표시만 남긴다 — `error` 에 쓰면 폴더 대상에서
        빠지고, 끝 표시를 안 하면 다시 집혀 영원히 돈다.

        CPU 준비(1024 디코드 · classical · 얼굴 검출 · ARNIQA 전처리)와 GPU 계산(얼굴 측정기 · ARNIQA)을 겹친다 — 배치 전체의 준비를
        `decode_workers` 스레드에 한꺼번에 맡기고, `arniqa_batch` 장 묶음이 준비되는 대로 GPU 에 넘긴다(`score` 가 #68 부터 쓰는 방식).
        전에는 배치 전체 준비가 끝난 뒤에야 GPU 를 돌려 그동안 GPU 가 놀았다(dev GPU 1대 · 5갤러리: 장당 준비 약 30ms 와 GPU 약 20ms 가
        더해져 50ms). 묶음은 `todo` 순서대로 `arniqa_batch` 장씩이라 실패한 장이 없으면 ARNIQA 묶음 구성은 전과 같다. 얼굴 측정기는
        배치 전체 대신 묶음마다 부른다. `decode` 는 GPU 가 다음 묶음의 준비를 기다린 벽시계다(겹친 준비 시간은 들어가지 않는다)."""
        k = settings.knobs
        classical, arniqa = self.classical, self.arniqa
        stage["load"] = self.load_seconds
        self._drop_carry()   # 미리 건 준비는 한 번에 · 1단계 몫이다 — 2단계는 쓰지 않는다
        t_stage = {"decode": 0.0, "face_lora": 0.0, "arniqa": 0.0, "write": 0.0}

        def prepare(ref: PhotoRef):
            img = load_image(ref.path)
            return img, {**classical.measure(img), **self.face_values(img)}, arniqa.prepare(img)

        def safe_prepare(ref: PhotoRef):
            try:
                return prepare(ref)
            except Exception as exc:  # noqa: BLE001 — 한 장 실패가 묶음을 죽이면 안 된다
                return exc

        def score_arniqa(group: list[tuple[PhotoRef, object, dict, object]]) -> None:
            try:
                for (ref, _, _, _), tech in zip(group, arniqa.score_prepared([x for _, _, _, x in group])):
                    scores[ref.photo_id]["technical_score"] = tech["technical_score"]
            except Exception as exc:  # noqa: BLE001 — 묶음이 죽으면 한 장씩 물러난다
                log.warning("ARNIQA 배치 %d장 실패(%s) — 한 장씩 재시도", len(group), exc)
                for ref, img, _, _ in group:
                    try:
                        scores[ref.photo_id]["technical_score"] = arniqa.score(img)["technical_score"]
                    except Exception as exc1:  # noqa: BLE001
                        log.warning("[score] ARNIQA 실패 %s (%s) — 화질 지표만 남긴다", ref.photo_id, exc1)
                        result.quality_failed.append(ref.photo_id)

        scores: dict[str, dict] = {}
        step = max(1, k.arniqa_batch)
        executor = ThreadPoolExecutor(max_workers=k.decode_workers) if k.decode_workers > 0 else None
        try:
            futures = [executor.submit(safe_prepare, ref) for ref in todo] if executor is not None else None
            for start in range(0, len(todo), step):
                chunk = todo[start:start + step]
                t = time.monotonic()
                prepared = ([futures[start + j].result() for j in range(len(chunk))] if futures is not None
                            else [safe_prepare(ref) for ref in chunk])
                t_stage["decode"] += time.monotonic() - t

                t = time.monotonic()
                result.faces_filled += self.fill_faces([item[1] for item in prepared if not isinstance(item, Exception)])
                t_stage["face_lora"] += time.monotonic() - t

                alive: list[tuple[PhotoRef, object, dict, object]] = []
                for ref, item in zip(chunk, prepared):
                    if isinstance(item, Exception):
                        log.warning("[score] 화질 점수 디코드 실패 %s (%s) — 빈 점수로 끝 표시", ref.photo_id, item)
                        scores[ref.photo_id] = {}
                        result.quality_failed.append(ref.photo_id)
                        continue
                    img, cl, arniqa_x = item
                    alive.append((ref, img, cl, arniqa_x))
                    scores[ref.photo_id] = dict(cl)

                t = time.monotonic()
                if alive:
                    score_arniqa(alive)
                t_stage["arniqa"] += time.monotonic() - t
        finally:
            if executor is not None:
                executor.shutdown(wait=True, cancel_futures=True)

        t = time.monotonic()
        store.write_quality(gallery, scores)
        t_stage["write"] = time.monotonic() - t
        result.processed += len(scores)
        log.info("  화질 점수 %d장 (실패 %d) %s", len(scores), len(result.quality_failed),
                 " ".join(f"{name}={v / max(1, len(todo)):.2f}" for name, v in t_stage.items()))
        stage.update(t_stage)


def run(store: Store, gallery: str, refs: list[PhotoRef], settings: Settings, force: bool = False,
        remaining_seconds: Callable[[], float] | None = None, since: datetime | None = None,
        scorer: Scorer | None = None, stage: str = STAGE_FULL, claimed: bool = False,
        peek_next: Callable[[], list[PhotoRef] | None] | None = None) -> dict:
    """`since` 가 있으면 그 시각 이후에 쓴 점수만 "있음"으로 친다 — force 실행의 시작 시각을 재호출·샤드에 넘겨,
    force 를 잃어도 이번 실행 전 점수는 다시 계산한다(#54). force 는 since 없는 로컬 전체 재계산.
    `scorer` 를 주면 러너를 다시 올리지 않는다(#75, GPU 워커) — 없으면 여기서 하나 만든다(대상이 있을 때만).
    `claimed` 는 GPU 워커가 찜으로 집은 사진이라는 표시다 — 1단계 · 한 번에 결과를 `write_claimed_scores` 로 쓴다.
    `peek_next` 는 `Scorer.score` 로 넘긴다(다음 배치 미리 준비 — GPU 워커). 여기서 만든 Scorer 는 끝나면 닫는다."""
    started = time.monotonic()
    result = ScoreResult(gallery=gallery, targets=len(refs))
    stage_times: dict[str, float] = {}

    def fresh(r: PhotoAnalysis) -> bool:
        if r.pipeline_version != PIPELINE_VERSION:
            return False
        if since is None:
            return True
        at = _as_dt(r.analyzed_at)
        return at is not None and at >= since

    if force:
        # 재개 판정을 건너뛴다 — store 를 읽지 않는다(#81: 워커는 gallery 자리에 라벨을 넘기므로 갤러리 조회가 있어선 안 된다)
        previous = {}
    else:
        previous = {r.photo_id: r for r in store.read_analysis(gallery) if fresh(r)}
    todo = [r for r in refs if r.photo_id not in previous]
    result.skipped = len(refs) - len(todo)
    log.info("[score] 갤러리 %s: 대상 %d장, 이미 점수 있음 %d장", gallery, len(refs), result.skipped)
    if not todo:
        result.elapsed_seconds = time.monotonic() - started
        return result.to_dict()

    own = scorer is None
    scorer = scorer or Scorer(settings)
    try:
        if stage == STAGE_QUALITY:
            result.stage = STAGE_QUALITY
            scorer.score_quality(store, gallery, todo, settings, result, stage_times)
        else:
            result.stage = stage
            scorer.score(store, gallery, todo, settings, result, stage_times, remaining_seconds=remaining_seconds,
                         mode=stage, claimed=claimed, peek_next=peek_next)
    finally:
        if own:
            scorer.close()
    result.per_stage_seconds = stage_times
    result.elapsed_seconds = time.monotonic() - started
    return result.to_dict()
