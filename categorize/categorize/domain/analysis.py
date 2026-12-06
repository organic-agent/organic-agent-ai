"""분석 레코드와 저장소 인터페이스. 로직이 없다.

    PhotoAnalysis       `photo_analysis` 한 행 — repository ↔ service
    ConceptAssignment   `concept_assignments` 한 행 — service(naming) → repository
    GalleryRead         갤러리 한 번 읽기(행 + 벡터 두 종류) — repository → service
    Store               service 가 보는 저장소 프로토콜. 구현은 repository/analysis.py(DbStore) · repository/local.py(LocalStore)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from collections.abc import Iterator
from typing import Protocol

import numpy as np


@dataclass
class PhotoAnalysis:
    """`photo_analysis` 한 행. 필드 이름 = 컬럼 이름 = 용어집(WES-DOCS docs/glossary.md) 이름이다(wes V23)."""

    photo_id: str
    subjects: str = "unknown"
    #: 백분위·연사 대표 순위는 화질 점수(score 2단계)가 갤러리 전부에 찬 뒤에만 매긴다(wes #274 2물결) — 그 전에는 None.
    technical_pct: float | None = None
    aesthetic_pct: float | None = None
    sub_scores: dict = field(default_factory=dict)   # technical_score, aesthetic_score, sharpness, rank_reason …
    # [GLOSSARY-1 2026-09-27] cluster_id → burst_id, cluster_rank → burst_rank (용어집: 연사), model_version → pipeline_version (D3)
    burst_id: int = -1
    burst_rank: int | None = None
    embed_group_id: int = -1
    pipeline_version: str = ""
    #: 화질 점수(score 2단계)가 끝났나 — `quality_scored_at` 이 있거나 옛 score 가 한 번에 쓴 `technical_score` 가 있다.
    quality_scored: bool = True


@dataclass
class ConceptAssignment:
    """`concept_assignments` 한 행 — 임베딩 그룹 → (컨셉 이름, 세부 이름). 필드 이름 = 컬럼 이름(wes V23, 용어집).

    1층 = concept(`concept_name`) = wes `ConceptFolder`, 2층 = detail(`detail_name`) = wes `DetailFolder`.
    1층 이름은 VLM 이 짓는 자유 텍스트이고 갤러리 안에서 서로 다르다(2026-09-30). 고정 목록 · CLIP 1층 라벨 ·
    '기타' 제안 이름은 없다 — DB 의 proposed_concept_name · clip_concept_name 컬럼은 NULL 로 남는다(삭제는 wes).
    """

    embed_group_id: int
    concept_name: str
    detail_name: str
    confidence: float
    assigned_by: str                     # 'vlm' | 'nearest'


@dataclass
class GalleryRead:
    """갤러리 한 번 읽기 — score 가 지난 분석 행과 벡터. 파이프라인 한 실행에 한 번만 만든다."""

    rows: list[PhotoAnalysis]                 # pipeline_version 있는 행, 화면 순(display_order, id)
    embeddings: dict[str, np.ndarray]         # DINOv3 — 없으면 빈 dict(로컬 데이터셋 모드)
    clip_embeddings: dict[str, np.ndarray]    # CLIP ViT-L/14 — 로컬 데이터셋 모드에서만(DB 는 저장하지 않는다, wes V54)


# ── 인터페이스 ───────────────────────────────────────────────────────────────
class Store(Protocol):
    def read_gallery(self, gallery: str, require_score: bool = True) -> GalleryRead: ...
    def write_groups(self, gallery: str, rows: list[PhotoAnalysis]) -> None: ...
    def write_ranks(self, gallery: str, rows: list[PhotoAnalysis]) -> None: ...
    def write_assignments(self, gallery: str, job_id: int | None,
                          rows: list[ConceptAssignment]) -> None: ...
    def preview_paths(self, gallery: str, photo_ids: list[str]) -> dict[str, str]:
        """대표 사진들의 로컬 JPEG 경로. 없는 사진은 빠진다 — 호출자가 nearest 배정으로 넘긴다."""
        ...
    def iter_preview_paths(self, gallery: str, photo_ids: list[str]) -> Iterator[tuple[str, str]]:
        """preview_paths 와 같은 사진을 준비되는 대로 (사진, 경로) 하나씩. 1층 타일이 받기와 겹치려고 쓴다."""
        ...
