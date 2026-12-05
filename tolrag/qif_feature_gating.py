"""Metrology-semantic gating of neural feature recognition.

Paired mode only: QIF FeatureNominal analytic geometry (cylinder diameter and
axis direction) is cross-checked against the AP242 B-Rep faces of each
consolidated manufacturing feature. A numerically inconsistent MF is demoted
to review and blocked from CAPP; QIF never overwrites AP242 values.

AP242-only mode records ``qif_absent`` and performs no gating.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from .qif_parser import _to_mm as qif_linear_to_mm
from .schemas import FaceDescriptor, dump_json


# A cylinder wall measured vs designed diameter is comparable only up to the
# cross-standard association quality, so the gate is deliberately tolerant.
DIAMETER_RELATIVE_TOLERANCE = 0.02
DIAMETER_ABSOLUTE_TOLERANCE_MM = 0.05
AXIS_ALIGNMENT_MIN_ABS_COSINE = math.cos(math.radians(5.0))

_CYLINDER_QIF_TYPES = {"through_hole", "blind_hole", "external_cylinder"}


def _first_number(value: Any) -> float | None:
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, list):
        for item in value:
            if isinstance(item, (int, float)):
                return float(item)
    return None


def _unit(vector: list[float] | None) -> list[float] | None:
    if not vector or len(vector) != 3:
        return None
    norm = math.sqrt(sum(float(v) ** 2 for v in vector))
    if norm < 1e-9:
        return None
    return [float(v) / norm for v in vector]


def _gate_cylinder(
    qif_feature: dict[str, Any],
    mf_cylinder_descriptors: list[FaceDescriptor],
    scale: float,
    unit_to_mm: float,
) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    qif_diameter = _first_number(qif_feature.get("dimensions", {}).get("Diameter"))
    if qif_diameter is not None and mf_cylinder_descriptors:
        # FeatureDefinition dimensions carry the QIF file's linear unit (e.g.
        # inch for several NIST QIF files); the identity-gate scale then maps
        # the QIF geometry frame onto the AP242 frame (factor-2 exports).
        expected = qif_diameter * unit_to_mm * scale
        measured = [
            2.0 * float(item.surface_parameters["radius_mm"])
            for item in mf_cylinder_descriptors
            if isinstance(item.surface_parameters.get("radius_mm"), (int, float))
        ]
        if measured:
            best = min(measured, key=lambda value: abs(value - expected))
            absolute = abs(best - expected)
            relative = absolute / max(abs(expected), 1e-9)
            checks.append(
                {
                    "check_id": "QIF_CYLINDER_DIAMETER",
                    "passed": bool(
                        relative <= DIAMETER_RELATIVE_TOLERANCE
                        or absolute <= DIAMETER_ABSOLUTE_TOLERANCE_MM
                    ),
                    "qif_diameter_raw": qif_diameter,
                    "qif_linear_unit_to_mm": unit_to_mm,
                    "qif_to_ap242_scale": scale,
                    "expected_ap242_diameter_mm": round(expected, 6),
                    "closest_ap242_diameter_mm": round(best, 6),
                    "absolute_error_mm": round(absolute, 6),
                    "relative_error": round(relative, 6),
                }
            )
    qif_axis = _unit(qif_feature.get("axis_direction"))
    if qif_axis is not None:
        for item in mf_cylinder_descriptors:
            ap_axis = _unit(item.surface_parameters.get("axis"))
            if ap_axis is None:
                continue
            cosine = abs(sum(a * b for a, b in zip(qif_axis, ap_axis)))
            checks.append(
                {
                    "check_id": "QIF_CYLINDER_AXIS_ALIGNMENT",
                    "passed": bool(cosine >= AXIS_ALIGNMENT_MIN_ABS_COSINE),
                    "ap242_face_id": item.face_id,
                    "abs_cosine": round(cosine, 6),
                    "min_abs_cosine": round(AXIS_ALIGNMENT_MIN_ABS_COSINE, 6),
                }
            )
            break
    return checks


def apply_qif_metrology_gate(
    ap242_mbd: dict[str, Any],
    qif_mbd: dict[str, Any],
    crosswalk: dict[str, Any],
    descriptors: list[FaceDescriptor],
    output_dir: Path,
) -> dict[str, Any]:
    """Cross-validate accepted MFs against QIF FeatureNominal analytic geometry."""

    by_face = {item.face_id: item for item in descriptors}
    qif_features = {
        item["feature_id"]: item for item in qif_mbd.get("machining_features", [])
    }
    qif_to_ap = {
        int(key): [int(value) for value in values]
        for key, values in crosswalk.get("qif_face_to_ap242_faces", {}).items()
    }
    scale = float(
        crosswalk.get("identity_audit", {}).get("estimated_qif_to_ap242_linear_scale")
        or 1.0
    )
    unit_name = str(
        qif_mbd.get("product", {}).get("units", {}).get("linear") or "mm"
    )
    unit_to_mm = float(qif_linear_to_mm(1.0, unit_name))

    rows: list[dict[str, Any]] = []
    demoted: list[str] = []
    for feature in ap242_mbd.get("machining_features", []):
        linked_ids = [
            item for item in feature.get("qif_feature_ids", []) if item in qif_features
        ]
        if not linked_ids:
            rows.append(
                {
                    "manufacturing_feature_id": feature["feature_id"],
                    "feature_type": feature.get("feature_type"),
                    "gate_status": "no_qif_feature",
                    "qif_feature_ids": [],
                    "checks": [],
                }
            )
            continue
        mf_faces = set(int(value) for value in feature.get("face_ids", []))
        checks: list[dict[str, Any]] = []
        for qif_id in linked_ids:
            qif_feature = qif_features[qif_id]
            if qif_feature.get("feature_type") not in _CYLINDER_QIF_TYPES:
                continue
            mapped_faces = {
                ap_face
                for qif_face in qif_feature.get("face_ids", [])
                for ap_face in qif_to_ap.get(int(qif_face), [])
            } & mf_faces
            cylinder_descriptors = [
                by_face[face]
                for face in sorted(mapped_faces)
                if face in by_face and by_face[face].surface_type == "cylinder"
            ]
            for check in _gate_cylinder(qif_feature, cylinder_descriptors, scale, unit_to_mm):
                checks.append({**check, "qif_feature_id": qif_id})
        if not checks:
            gate_status = "not_comparable"
        elif all(item["passed"] for item in checks):
            gate_status = "confirmed"
        else:
            gate_status = "conflict_review"
            if feature.get("planning_eligible"):
                feature["planning_eligible"] = False
                feature["quality_status"] = "review"
                reasons = list(feature.get("quality_reasons", []))
                reasons.append("QIF_METROLOGY_GEOMETRY_CONFLICT")
                feature["quality_reasons"] = sorted(set(reasons))
                demoted.append(feature["feature_id"])
        feature["qif_metrology_gate"] = gate_status
        rows.append(
            {
                "manufacturing_feature_id": feature["feature_id"],
                "feature_type": feature.get("feature_type"),
                "gate_status": gate_status,
                "qif_feature_ids": linked_ids,
                "checks": checks,
            }
        )

    counts: dict[str, int] = {}
    for row in rows:
        counts[row["gate_status"]] = counts.get(row["gate_status"], 0) + 1
    audit = {
        "schema": "BIT-QIF-Metrology-Feature-Gate/1.0",
        "status": "executed",
        "method": (
            "QIF FeatureNominal analytic geometry (cylinder Diameter, axis Direction) "
            "cross-checked against AP242 B-Rep cylinder faces via the audited "
            "cross-standard face association"
        ),
        "thresholds": {
            "diameter_relative_tolerance": DIAMETER_RELATIVE_TOLERANCE,
            "diameter_absolute_tolerance_mm": DIAMETER_ABSOLUTE_TOLERANCE_MM,
            "axis_min_abs_cosine": round(AXIS_ALIGNMENT_MIN_ABS_COSINE, 6),
        },
        "qif_to_ap242_linear_scale": scale,
        "qif_linear_unit": unit_name,
        "qif_linear_unit_to_mm": unit_to_mm,
        "gate_status_counts": counts,
        "demoted_manufacturing_feature_ids": demoted,
        "features": rows,
        "scientific_boundary": (
            "This gate cross-validates nominal analytic geometry between two MBD "
            "standards. 'confirmed' is metrology-semantic consistency of the nominal "
            "model, not a measurement result. Conflicting MFs are demoted to review "
            "and excluded from CAPP; AP242 values are never overwritten."
        ),
    }
    ap242_mbd["qif_metrology_gating"] = audit
    dump_json(output_dir / "qif_metrology_gating.json", audit)
    return audit


def record_gate_not_applicable(ap242_mbd: dict[str, Any], output_dir: Path) -> dict[str, Any]:
    """AP242-only degraded mode: no QIF, no gating, explicit record."""

    audit = {
        "schema": "BIT-QIF-Metrology-Feature-Gate/1.0",
        "status": "qif_absent",
        "gate_status_counts": {},
        "demoted_manufacturing_feature_ids": [],
        "features": [],
        "scientific_boundary": (
            "QIF was not provided; metrology-semantic gating of neural feature "
            "recognition is out of scope in AP242-only degraded mode."
        ),
    }
    ap242_mbd["qif_metrology_gating"] = audit
    dump_json(output_dir / "qif_metrology_gating.json", audit)
    return audit
