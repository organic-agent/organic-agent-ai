"""설정 — 환경변수(Settings) + CATEGORIZE 손잡이(Knobs·LlmKnobs) 한 파일.

categorize = 갤러리 단위 그룹화·이름 Lambda. torch 없음. score 가 저장한 원점수·CLIP 과 embedder 의 DINOv3 를
읽어 백분위·연사를 만들고, 촬영 시각(없으면 이미지)으로 자른 구간을 Bedrock 이 컨셉(1층)으로 묶은 뒤 1층 안에서
2층 그룹을 만들어 이름을 지어 `concept_assignments` 에 남긴다(#35, 컨셉 구간화 2026-09-30).

embedder 와 같은 방식: `Settings.from_env()` 하나로 읽고 코드 어디서도 `os.environ` 을 직접 만지지 않는다.
값의 근거는 wes docs/plans/ai-folder-structure.md · docs/photoselect/review-v3-design.md 실측.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

# 모듈 루트 = `categorize/`(config/settings.py 에서 두 단계 위). 로컬 산출물(out/)·데이터셋(../../dataset) 기본 경로의 기준점.
MODULE_ROOT = Path(__file__).resolve().parents[2]

#: `photo_analysis.pipeline_version`. **score 모듈의 같은 상수와 값이 같아야 한다** — 이 값과 같은 행만
#: "점수 있음"으로 읽는다. 값은 v3 시절 그대로: 바꾸면 전 갤러리가 재점수 대상이 된다.
# [GLOSSARY-1 2026-09-27] MODEL_VERSION → PIPELINE_VERSION (용어집 D3: 모델 id가 아니라 파이프라인 버전)
PIPELINE_VERSION = "photoselect-v3-a-0.1"

@dataclass(frozen=True)
class Knobs:
    """그룹화 + naming 의 손잡이. 값의 근거는 실측 문서."""

    # ── 연사 ──
    #: 연사 임계(코사인)·순서 창.
    burst_threshold: float = 0.96
    burst_window: int = 8

    # ── 1층 구간(service/segment.py) ──
    #: 촬영 시각이 있는 사진이 이 비율 이상이고 시각이 둘 이상 다르면 시간으로 자른다. 아니면 이미지(DINOv3 Ward)로.
    #: 2026-12-02 시각을 일부 지운 갤러리(사용자 정답, 3회): 시각 85%에서 시간 모드 1.0 · 0.2% 대 이미지 모드 4.2 · 3.9%,
    #: 시각 70%에서는 갈림(무작위 30% 빠진 갤러리 하나 10.0% 대 4.2%). 시각 없는 사진은 구간 끝에 붙어 대표 사진으로 뽑히므로
    #: 빠진 비율이 크면 잘못 붙은 사진이 타일에 들어간다.
    time_min_coverage: float = 0.8
    #: 이 초보다 길게 쉰 곳에서 자른다. 구간은 컨셉보다 잘게 자르고 VLM 이 합친다 — VLM 은 합치기만 하고 구간 안을 다시
    #: 가르지 못하므로 잘게 자를수록 섞임이 준다. 2026-12-01 세 갤러리(정답 = 사용자 기준 "배경 세트 하나 = 컨셉 하나") × 3회:
    #: 60초 4.1% · 120초 5.3% · 300초 12.7%(옮길 사진, 상한 40). 300초는 장소를 옮겨 다니는 촬영에서 2.4~3.7분 쉬고
    #: 바뀐 컨셉을 한 구간에 넣는다(dataset1 17곳 중 5곳). folder-evidence-2026-12 PREREG-layer1 §13~§22.
    segment_gap_s: float = 60.0
    #: 갤러리의 이 비율보다 작은 구간(테스트 컷)은 공백이 짧은 쪽 이웃에 붙인다. 그보다 큰 짧은 구간은 VLM 이 판단한다 —
    #: 2% 로 흡수하면 소품 클로즈업 구간(1.8%)이 공백 규칙대로 엉뚱한 컨셉에 붙었다(갤러리 18: ARI 0.889 → 0.5% 로 0.938).
    segment_min_share: float = 0.005
    #: 시간이 없을 때 DINOv3 Ward 로 나누는 묶음 수(VLM 은 묶음을 합치기만 하고 가르지 못한다). 2026-12-02 세 갤러리 ×
    #: 3회(사용자 정답, 시각을 지운 갤러리, 운영 1층 설정): 28 · 36 · 48 · 60 → 옮길 사진 11.3 · 6.7 · 2.7 · 4.1%.
    #: 적으면 처음 묶음에 다른 배경이 섞이고, 많으면 VLM 이 비슷한 흰 세트를 더 잘못 합친다. 1층 비용은 묶음 수에 비례.
    visual_units: int = 48
    #: VLM 한 호출에 보내는 구간 타일 상한 — 넘으면 공백이 가장 짧은 이웃끼리 합친다(갤러리 크기와 무관하게 VLM 입력을 묶는다).
    #: 60초 구간이 큰 갤러리에서 46~61개라 40이면 다시 붙인 구간이 배경을 섞는다: 상한 40 4.1% → 60 0.8% · 80 0.7%(12-01, 3회).
    #: 1층 입력 토큰은 타일 수에 비례한다(타일 1장 ≈ 800토큰 @768, ≈ 400 @512). 한 요청 80장까지 들어가는 것을 확인했다.
    concept_max_units: int = 60
    #: 구간 타일(대표 4장 2×2) 한 변. 768 → 512 로 1층 입력 토큰이 약 절반, 섞임은 0.6% → 0.7%(12-01, 상한 60 · P1, 3회).
    #: 대가: dataset1 에서 흰 배경 두 세트(흰 방 창가 · 흰 코너 호리존) 15장이 3회 모두 섞였다.
    concept_tile_edge: int = 512

    # ── 추천 기본 점수(service/reco.py) — 값은 docs/experiments/reco-rubric-2026-11 의 세 갤러리로 정했다 ──
    #: 얼굴 값 단계가 돈 사진이 이 비율보다 적으면 `reco_base` 를 쓰지 않는다(이전 갤러리 · Lambda 폴백). 그때 추천은 예전 식이다.
    #: 이 비율 이상이면 빠진 사진만 같은 연사의 중앙값으로 채우고 새 식을 쓴다. 0.9 는 Lambda 가 10% 남짓만 매겨도 갤러리 전체를 되돌렸다.
    #: 세 갤러리를 wes 추천으로 다시 돌려 보니(12-12, 빠진 위치 2가지) 15% 빠짐에서 되돌리면 추천 37~49장의 애매하게 감긴 눈이
    #: 다 찬 때보다 4~8장 많고, 채우면 0~2장 많았다. 30% 빠짐까지 채우는 쪽이 낫고 50% 부터 한 갤러리에서 예전 식보다 2장 이상 많다.
    reco_min_face_coverage: float = 0.7
    #: 연사의 화질 또는 미학 백분위 중앙값이 이 값 이하면 뒤로 미룬다(빼지 않는다).
    reco_low_pct: float = 10.0
    #: 컷 규격 점수에서 웃음의 무게.
    reco_smile_weight: float = 0.5
    #: 눈 위험 로지스틱의 계수 — 상수 · 감김 · 감김² · 감김×웃음.
    reco_eye_risk: tuple[float, float, float, float] = (-3.86, 2.58, 1.96, -1.84)

    # ── 2층(1층 안의 임베딩 그룹) ──
    #: DINOv3 평균연결 계층 클러스터의 코사인 거리 임계. 2026-12-02 사용자 정답("같아 보이면 한 폴더", 3갤러리 7컨셉 1,494장)으로
    #: DINOv3⊕CLIP 0.2 와 그룹 수를 맞춰 비교하니 DINOv3 만이 덜 섞였다(7.4% 대 11.0%). 0.2 는 섞임이 비슷한데(5.8%) 폴더가 1.4~1.6배이고, 0.3 은 두 배 섞였다(12.2%).
    group_distance: float = 0.25
    #: 과분할 가드 — 1층 안 그룹 수가 n×이 값을 넘으면 임계를 올린다 (grouping.embed_groups). 12-02 3갤러리에서는 한 번도 켜지지 않았다.
    group_frag_share: float = 0.35

    # ── 이름(service/naming.py) ──
    #: 2층 VLM 대상 — 1층마다 크기 내림차순으로 사진 커버리지가 이 값에 닿을 때까지. 나머지는 1층 안 최근접 이름(→ 같은 폴더).
    #: 1.0 = 모든 그룹에 이름. 0.85 일 때 최근접 이름이 작은 그룹을 큰 그룹 폴더에 넣어 섞임이 11.0% → 17.3% 로 늘었다(12-02).
    naming_coverage: float = 1.0
    #: 2층 그룹 내 평균 중심 거리(spread)가 이보다 크면 대표를 2장(중심 최근접+최원점)으로. inf = 늘 1장.
    #: 모든 그룹에 이름을 붙이면서 비용을 지금 수준으로 묶으려고 1장 · 512px 로 줄였다(12-02 확인 3회: 2층 비용 갤러리당 $0.103 → $0.100, 섞임 17.3% → 6.0%).
    naming_spread_extra: float = float("inf")
    #: 1층 하나에 보내는 2층 대표 이미지 상한 — 1층마다 호출 한 번. Bedrock 한 요청 이미지 80장 안(실측).
    naming_chunk: int = 70
    #: 1층별 2층 호출을 동시에 보내는 수. 1 이면 직렬(스로틀 때 되돌리는 손잡이).
    naming_parallel: int = 4
    naming_max_tokens: int = 4096
    #: VLM에 보내는 2층 대표 JPEG 긴 변.
    naming_image_long_edge: int = 512


@dataclass(frozen=True)
class LlmKnobs:
    """Bedrock 호출(naming) — infrastructure/bedrock.py 머리말과 같은 제약 (Mantle 없음, global. 크로스 리전)."""

    aws_region: str = "ap-northeast-2"
    model_id: str = "global.anthropic.claude-sonnet-4-6"


@dataclass(frozen=True)
class Settings:
    """환경(DB·S3·경로) + 손잡이."""

    #: 로컬 모드의 출력 루트. score 의 out_root 와 같은 곳을 가리키면 두 CLI 가 이어진다.
    out_root: Path
    #: 로컬 모드의 데이터셋 루트 (../dataset).
    dataset_root: Path

    # ── DB 모드. 환경변수 이름은 embedder·score·wes scripts/local-ai.sh 와 같다. ──
    db_host: str | None = None
    db_port: int = 5432
    db_name: str | None = None
    db_user: str | None = None
    db_password: str | None = None
    db_sslmode: str = "require"
    db_sslrootcert: str | None = None
    #: 미리보기 JPEG 버킷 — naming 의 대표 사진 몇 장만 내려받는다.
    s3_bucket: str | None = None
    #: 대표 사진을 내려받는 자리. Lambda 는 /tmp 만 쓸 수 있다.
    work_dir: Path = Path("/tmp/categorize")

    knobs: Knobs = field(default_factory=Knobs)
    llm: LlmKnobs = field(default_factory=LlmKnobs)

    @property
    def db_enabled(self) -> bool:
        return bool(self.db_host and self.db_name and self.db_user)

    @classmethod
    def from_env(cls) -> "Settings":
        here = MODULE_ROOT
        return cls(
            out_root=Path(os.environ.get("CATEGORIZE_OUT", here / "out")),
            dataset_root=Path(os.environ.get("CATEGORIZE_DATASET", here.parent.parent / "dataset")),
            db_host=os.environ.get("DB_HOST"),
            db_port=int(os.environ.get("DB_PORT", "5432")),
            db_name=os.environ.get("DB_NAME"),
            db_user=os.environ.get("DB_USER"),
            db_password=os.environ.get("DB_PASSWORD"),
            db_sslmode=os.environ.get("DB_SSLMODE", "require"),
            db_sslrootcert=os.environ.get("DB_SSLROOTCERT"),
            s3_bucket=os.environ.get("S3_BUCKET"),
            work_dir=Path(os.environ.get("CATEGORIZE_WORK", "/tmp/categorize")),
            llm=LlmKnobs(
                aws_region=os.environ.get("BEDROCK_REGION", "ap-northeast-2"),
                model_id=os.environ.get("BEDROCK_MODEL_ID", "global.anthropic.claude-sonnet-4-6"),
            ),
            knobs=Knobs(naming_parallel=int(os.environ.get("NAMING_PARALLEL", Knobs.naming_parallel))),
        )
