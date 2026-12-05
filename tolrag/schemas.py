from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class FaceDescriptor:
    face_id: int
    surface_type: str
    area_mm2: float
    centroid_mm: list[float]
    bbox_mm: list[float]
    characteristic_sizes_mm: list[float] = field(default_factory=list)
    surface_parameters: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class MappingCandidate:
    feature_id: str
    feature_type: str
    face_ids: list[int]
    score: float
    reasons: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PMIAnnotation:
    pmi_id: str
    category: str
    raw_text: str
    values: dict[str, Any]
    source_region_index: int
    source_bbox: list[float]
    target_feature_id: str | None
    target_face_ids: list[int]
    mapping_status: str
    confidence: float
    candidates: list[MappingCandidate]
    provenance: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["candidates"] = [item.to_dict() for item in self.candidates]
        return data


def dump_json(path: Path, value: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    return path
