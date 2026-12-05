"""Layered feature evidence cards for LLM manufacturing reasoning.

The cards condense the two audited evidence chains (AP242 semantic PMI and
the QIF-mapped quality semantics) plus deterministic geometry descriptors
into a compact, token-bounded representation.  Raw mesh triangles never
enter a prompt; the mesh contributes only derived scalars that are already
computed by the deterministic parsers (areas, characteristic sizes,
analytic surface parameters).
"""

from __future__ import annotations

from typing import Any


def _tolerance_records(annotation: dict[str, Any]) -> dict[str, Any]:
    values = annotation.get("values", {})
    record: dict[str, Any] = {
        "pmi_id": annotation.get("pmi_id"),
        "source_standard": annotation.get("source_standard", "AP242"),
        "type": annotation.get("ap242_type")
        or annotation.get("qif_characteristic_nominal_type"),
        "raw_text": annotation.get("raw_text"),
    }
    tolerances = [
        float(v) for v in values.get("tolerances_mm", []) if isinstance(v, (int, float))
    ]
    if tolerances:
        record["tolerance_mm"] = min(abs(v) for v in tolerances if v != 0) if any(
            v != 0 for v in tolerances
        ) else None
    nominal = values.get("nominal")
    if isinstance(nominal, dict):
        record["nominal_mm"] = nominal.get("value_mm", nominal.get("value"))
    plus_minus = values.get("plus_minus_tolerance")
    if isinstance(plus_minus, dict):
        lower = plus_minus.get("lower") or {}
        upper = plus_minus.get("upper") or {}
        record["limits_mm"] = {
            "lower": lower.get("value_mm", lower.get("value")) if isinstance(lower, dict) else None,
            "upper": upper.get("value_mm", upper.get("value")) if isinstance(upper, dict) else None,
        }
    datum_refs = values.get("datum_references")
    if datum_refs:
        record["datum_references"] = datum_refs
    return record


def _severity_class(tolerance_mm: float | None) -> str:
    """Coarse manufacturing-difficulty class from the controlling tolerance."""

    if tolerance_mm is None:
        return "uncontrolled"
    if tolerance_mm <= 0.01:
        return "precision_grinding_or_honing_range"
    if tolerance_mm <= 0.05:
        return "fine_finishing_range"
    if tolerance_mm <= 0.2:
        return "standard_finishing_range"
    return "general_machining_range"


def _feature_geometry_scalars(
    feature: dict[str, Any], faces_meta: dict[int, dict[str, Any]]
) -> dict[str, Any]:
    face_ids = [int(v) for v in feature.get("face_ids", [])]
    faces = [faces_meta[v] for v in face_ids if v in faces_meta]
    total_area = sum(float(f.get("area_mm2", 0.0)) for f in faces)
    surface_types = sorted({str(f.get("surface_type")) for f in faces})
    scalars: dict[str, Any] = {
        "face_count": len(face_ids),
        "total_area_mm2": round(total_area, 3),
        "surface_types": surface_types,
    }
    bboxes = [f.get("bbox_mm") for f in faces if f.get("bbox_mm")]
    if bboxes:
        mins = [min(b[i] for b in bboxes) for i in range(3)]
        maxs = [max(b[i + 3] for b in bboxes) for i in range(3)]
        scalars["bbox_extent_mm"] = [round(maxs[i] - mins[i], 3) for i in range(3)]
    cylinders = [
        f.get("surface_parameters", {})
        for f in faces
        if f.get("surface_type") == "cylinder" and f.get("surface_parameters", {}).get("radius_mm")
    ]
    if cylinders:
        radii = sorted({round(float(c["radius_mm"]), 4) for c in cylinders})
        scalars["cylinder_diameters_mm"] = [round(2.0 * r, 4) for r in radii]
        scalars["access_axis"] = cylinders[0].get("axis")
    planes = [
        f.get("surface_parameters", {})
        for f in faces
        if f.get("surface_type") == "plane" and f.get("surface_parameters", {}).get("normal")
    ]
    if planes and not cylinders:
        scalars["access_normal"] = planes[0].get("normal")
    sizes = sorted(
        {
            round(float(v), 4)
            for f in faces
            for v in f.get("characteristic_sizes_mm", [])
        }
    )
    if sizes:
        scalars["characteristic_sizes_mm"] = sizes[:6]
        scalars["min_characteristic_size_mm"] = sizes[0]
    return scalars


def _requirements_by_feature(mbd: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for item in mbd.get("pmi_annotations", []):
        if item.get("mapping_status") != "authoritative_ap242":
            continue
        for feature_id in item.get("target_feature_ids", []):
            grouped.setdefault(str(feature_id), []).append(
                {**item, "source_standard": "AP242"}
            )
    for item in mbd.get("qif_annotations_mapped", []):
        if item.get("cross_standard_status") != "linked":
            continue
        for feature_id in item.get("mapped_manufacturing_feature_ids", []):
            grouped.setdefault(str(feature_id), []).append(
                {**item, "source_standard": "QIF"}
            )
    return grouped


def build_evidence_cards(mbd: dict[str, Any]) -> dict[str, Any]:
    """Part summary card plus one card per planning-eligible manufacturing feature."""

    faces_meta = {int(item["face_id"]): item for item in mbd.get("faces", [])}
    requirements = _requirements_by_feature(mbd)
    statistics = mbd.get("statistics", {})

    all_tolerances: list[float] = []
    for annotations in requirements.values():
        for annotation in annotations:
            for value in annotation.get("values", {}).get("tolerances_mm", []):
                if isinstance(value, (int, float)) and value > 0:
                    all_tolerances.append(float(value))

    datum_map = [
        {
            "label": item.get("label"),
            "face_ids": item.get("face_ids", []),
            "target_feature_ids": item.get("target_feature_ids", []),
        }
        for item in mbd.get("datum_definitions", [])
    ]
    frames = [
        {
            "step_datum_system_entity_id": item.get("step_datum_system_entity_id"),
            "sequence": [
                {"precedence": s.get("precedence"), "label": s.get("label")}
                for s in item.get("sequence", [])
            ],
        }
        for item in mbd.get("datum_reference_frames", [])
    ]

    part_card = {
        "card_kind": "part_summary",
        "product": mbd.get("product", {}).get("name"),
        "material": mbd.get("product", {}).get("material") or "AP242 未提供",
        "face_count": len(faces_meta),
        "manufacturing_feature_count": len(mbd.get("machining_features", [])),
        "pmi_counts": {
            "dimension": sum(
                1 for a in mbd.get("pmi_annotations", []) if a.get("category") == "dimension"
            ),
            "gdt": sum(
                1 for a in mbd.get("pmi_annotations", []) if a.get("category") == "gdt"
            ),
            "qif_characteristics": len(mbd.get("qif_annotations_mapped", [])),
        },
        "tightest_tolerance_mm": min(all_tolerances) if all_tolerances else None,
        "datum_definitions": datum_map,
        "datum_reference_frames": frames,
        "cross_standard_identity_status": mbd.get("correspondence_audit", {}).get(
            "ap242_qif_identity_status"
        ),
        "input_mode": mbd.get("input_mode")
        or mbd.get("correspondence_audit", {}).get("input_mode"),
        "semantic_conflict_summary": mbd.get("ap242_qif_semantic_conflict_audit", {}).get(
            "summary", {}
        ),
        "blocking_conflict_count": mbd.get("ap242_qif_semantic_conflict_audit", {}).get(
            "blocking_conflict_count", 0
        ),
    }

    feature_cards: list[dict[str, Any]] = []
    for feature in mbd.get("machining_features", []):
        feature_id = str(feature.get("feature_id"))
        annotations = requirements.get(feature_id, [])
        tolerance_records = [_tolerance_records(a) for a in annotations]
        controlling = [
            r.get("tolerance_mm")
            for r in tolerance_records
            if isinstance(r.get("tolerance_mm"), (int, float))
        ]
        for record in tolerance_records:
            limits = record.get("limits_mm") or {}
            lower, upper = limits.get("lower"), limits.get("upper")
            if isinstance(lower, (int, float)) and isinstance(upper, (int, float)):
                width = abs(float(upper) - float(lower))
                if width > 0:
                    controlling.append(width)
        controlling_tolerance = min(controlling) if controlling else None
        card = {
            "card_kind": "feature",
            "feature_id": feature_id,
            "feature_type": feature.get("feature_type"),
            "recognition_source": feature.get("recognition_source"),
            "aagnet_confidence": feature.get("aagnet_confidence"),
            "quality_status": feature.get("quality_status", "accepted"),
            "planning_eligible": feature.get("planning_eligible", True),
            "face_ids": feature.get("face_ids", []),
            "datum_labels": feature.get("datum_labels", []),
            "geometry": _feature_geometry_scalars(feature, faces_meta),
            "requirements": tolerance_records,
            "controlling_tolerance_mm": controlling_tolerance,
            "manufacturing_severity": _severity_class(controlling_tolerance),
            "qif_cross_validation": {
                "qif_feature_ids": feature.get("qif_feature_ids", []),
                "qif_characteristic_ids": feature.get("qif_characteristic_ids", []),
            },
        }
        feature_cards.append(card)

    return {
        "schema": "BIT-Feature-Evidence-Cards/1.0",
        "part_card": part_card,
        "feature_cards": feature_cards,
        "boundary": (
            "Cards condense audited AP242/QIF semantics and deterministic geometry "
            "descriptors. They are reasoning context only; Face/Feature/PMI IDs and "
            "numeric values must never be modified downstream."
        ),
        "statistics_snapshot": {
            "ap242_pmi_count": len(mbd.get("pmi_annotations", [])),
            "qif_characteristic_count": len(mbd.get("qif_annotations_mapped", [])),
            "authoritative_face_mapping_count": statistics.get(
                "authoritative_face_mapping_count"
            ),
        },
    }
