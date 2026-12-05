from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path
from typing import Any

from .schemas import dump_json


def _numbers(values: Any) -> list[float]:
    result: list[float] = []
    if isinstance(values, (int, float)):
        return [float(values)]
    if isinstance(values, list):
        for value in values:
            result.extend(_numbers(value))
    return result


def _tolerance_mm(annotation: dict[str, Any]) -> float | None:
    values = annotation.get("values", {})
    direct = [abs(value) for value in _numbers(values.get("tolerances_mm", [])) if value != 0]
    if direct:
        return min(direct)
    plus_minus = values.get("plus_minus_tolerance", {})
    if isinstance(plus_minus, dict):
        lower = plus_minus.get("lower", {})
        upper = plus_minus.get("upper", {})
        low = lower.get("value_mm", lower.get("value")) if isinstance(lower, dict) else None
        high = upper.get("value_mm", upper.get("value")) if isinstance(upper, dict) else None
        if isinstance(low, (int, float)) and isinstance(high, (int, float)):
            width = abs(float(high) - float(low))
            if width > 0:
                return width
    return None


def _evaluate(
    annotation: dict[str, Any],
    source_standard: str,
    face_ids: list[int],
    metrics_by_face: dict[int, dict[str, Any]],
    vm_row: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if vm_row is not None and vm_row.get("evaluation") == "evaluated":
        return _evaluate_from_virtual_metrology(annotation, source_standard, face_ids, vm_row)
    available = [metrics_by_face[item] for item in face_ids if item in metrics_by_face]
    tolerance = _tolerance_mm(annotation)
    peak_to_valley = max(
        (float(item.get("predicted_peak_to_valley_mm", 0.0)) for item in available),
        default=None,
    )
    rms = max((float(item.get("rms_mm", 0.0)) for item in available), default=None)
    if not available:
        risk = "unmapped"
        utilization = None
        recommendation = "Restore semantic-mesh coverage before tolerancing feedback."
    elif tolerance is None or tolerance <= 0:
        risk = "not_assessed"
        utilization = None
        recommendation = "No machine-readable tolerance width was found; retain for expert review."
    else:
        utilization = float(peak_to_valley or 0.0) / tolerance
        if utilization >= 1.0:
            risk = "high"
            recommendation = (
                "Predicted deviation reaches the tolerance zone. Prefer a more capable process/resource "
                "or reduce the error source; relax the tolerance only after functional reassessment."
            )
        elif utilization >= 0.75:
            risk = "medium"
            recommendation = (
                "Margin is limited. Validate with CAM/CAE, trial machining and independent measurement."
            )
        else:
            risk = "low"
            recommendation = (
                "The predictive screening margin is positive. Do not tighten the tolerance without "
                "functional sensitivity evidence and measured process capability."
            )
    return {
        "characteristic_id": annotation.get("pmi_id"),
        "source_standard": source_standard,
        "category": annotation.get("category"),
        "characteristic_type": annotation.get("ap242_type")
        or annotation.get("qif_characteristic_nominal_type"),
        "target_face_ids": face_ids,
        "assessment_basis": "pv_amplitude_screening",
        "tolerance_mm": tolerance,
        "predicted_peak_to_valley_mm": peak_to_valley,
        "predicted_rms_mm": rms,
        "tolerance_utilization": round(utilization, 6) if utilization is not None else None,
        "screening_capability_ratio": (
            round(tolerance / max(6.0 * float(rms or 0.0), 1e-12), 6)
            if tolerance and rms is not None
            else None
        ),
        "risk": risk,
        "counterfactuals": {
            "tolerance_tightened_20pct_utilization": (
                round(utilization / 0.8, 6) if utilization is not None else None
            ),
            "process_deviation_reduced_25pct_utilization": (
                round(utilization * 0.75, 6) if utilization is not None else None
            ),
        },
        "recommendation": recommendation,
        "scope_boundary": (
            "Screening calculation from predictive SMS; not a statistical capability study and not a "
            "functional tolerance-optimization result."
        ),
    }


def _evaluate_from_virtual_metrology(
    annotation: dict[str, Any],
    source_standard: str,
    face_ids: list[int],
    vm_row: dict[str, Any],
) -> dict[str, Any]:
    """Characteristic assessment driven by the simulated inspection result."""

    predicted = vm_row.get("predicted_value_mm", {})
    utilization = vm_row.get("predicted_utilization", {})
    utilization_mean = utilization.get("mean")
    utilization_max = utilization.get("max")
    conformance = vm_row.get("conformance_rate")
    tolerance = vm_row.get("tolerance_mm") or _tolerance_mm(annotation)
    if utilization_max is not None and utilization_max >= 1.0:
        risk = "high"
        recommendation = (
            "The simulated inspection of the predicted SMS violates the tolerance in at least one "
            "instance. Prefer a more capable process/resource or reduce the dominant error "
            "mechanism; relax the tolerance only after functional reassessment."
        )
    elif (conformance is not None and conformance < 1.0) or (
        utilization_max is not None and utilization_max >= 0.75
    ):
        risk = "medium"
        recommendation = (
            "The simulated inspection margin is limited. Validate with CAM/CAE, trial machining "
            "and independent physical measurement."
        )
    else:
        risk = "low"
        recommendation = (
            "All simulated inspection instances conform with margin. Do not tighten the tolerance "
            "without functional sensitivity evidence and measured process capability."
        )
    return {
        "characteristic_id": annotation.get("pmi_id"),
        "source_standard": source_standard,
        "category": annotation.get("category"),
        "characteristic_type": annotation.get("ap242_type")
        or annotation.get("qif_characteristic_nominal_type"),
        "target_face_ids": face_ids,
        "assessment_basis": "virtual_metrology_on_predictive_sms",
        "tolerance_mm": tolerance,
        "predicted_value_mm": predicted.get("mean"),
        "predicted_value_std_mm": predicted.get("std"),
        "predicted_value_max_mm": predicted.get("max"),
        "predicted_peak_to_valley_mm": None,
        "predicted_rms_mm": None,
        "tolerance_utilization": (
            round(float(utilization_mean), 6) if utilization_mean is not None else None
        ),
        "tolerance_utilization_max": (
            round(float(utilization_max), 6) if utilization_max is not None else None
        ),
        "conformance_rate": conformance,
        "capability_index": vm_row.get("capability_index"),
        "screening_capability_ratio": None,
        "risk": risk,
        "counterfactuals": {
            "tolerance_tightened_20pct_utilization": (
                round(float(utilization_mean) / 0.8, 6)
                if utilization_mean is not None
                else None
            ),
            "process_deviation_reduced_25pct_utilization": (
                round(float(utilization_mean) * 0.75, 6)
                if utilization_mean is not None
                else None
            ),
        },
        "recommendation": recommendation,
        "scope_boundary": (
            "Assessment from a simulated inspection (virtual metrology) of the predictive SMS; "
            "not a physical measurement and not a certified capability study."
        ),
    }


def evaluate_tolerance_feedback(
    mbd: dict[str, Any],
    skin: dict[str, Any],
    output_dir: Path,
    virtual_metrology: dict[str, Any] | None = None,
) -> dict[str, Any]:
    metrics = {int(item["face_id"]): item for item in skin.get("face_metrics", [])}
    vm_rows: dict[tuple[Any, str], dict[str, Any]] = {}
    for row in (virtual_metrology or {}).get("characteristics", []):
        vm_rows[(row.get("characteristic_id"), str(row.get("source_standard")))] = row
    rows: list[dict[str, Any]] = []
    for annotation in mbd.get("pmi_annotations", []):
        rows.append(
            _evaluate(
                annotation,
                "AP242",
                [int(value) for value in annotation.get("target_face_ids", [])],
                metrics,
                vm_rows.get((annotation.get("pmi_id"), "AP242")),
            )
        )
    for annotation in mbd.get("qif_annotations_mapped", []):
        rows.append(
            _evaluate(
                annotation,
                "QIF",
                [int(value) for value in annotation.get("mapped_ap242_face_ids", [])],
                metrics,
                vm_rows.get((annotation.get("pmi_id"), "QIF")),
            )
        )
    counts = Counter(item["risk"] for item in rows)
    assessed = [item for item in rows if item["tolerance_utilization"] is not None]
    basis_counts = Counter(item.get("assessment_basis") for item in rows)
    result = {
        "schema": "BIT-Manufacturing-Oriented-Tolerancing/1.1",
        "status": "predictive_screening_requires_measurement_validation",
        "characteristics": rows,
        "summary": {
            "characteristic_count": len(rows),
            "assessed_count": len(assessed),
            "risk_counts": dict(counts),
            "assessment_basis_counts": dict(basis_counts),
            "virtual_metrology_assessed_count": basis_counts.get(
                "virtual_metrology_on_predictive_sms", 0
            ),
            "maximum_tolerance_utilization": round(
                max((item["tolerance_utilization"] for item in assessed), default=0.0), 6
            ),
        },
        "closed_loop_claim": (
            "Tolerance-oriented manufacturing is implemented by AP242/QIF-constrained CAPP and SMS. "
            "Manufacturing-oriented tolerancing closes the loop through a simulated inspection "
            "(virtual metrology) of the predicted SMS where available, and falls back to a "
            "peak-to-valley screen elsewhere; it never modifies design tolerances automatically."
        ),
    }
    dump_json(output_dir / "tolerance_feedback.json", result)
    csv_path = output_dir / "tolerance_feedback.csv"
    fields = [
        "characteristic_id",
        "source_standard",
        "category",
        "characteristic_type",
        "assessment_basis",
        "tolerance_mm",
        "predicted_value_mm",
        "predicted_peak_to_valley_mm",
        "predicted_rms_mm",
        "tolerance_utilization",
        "tolerance_utilization_max",
        "conformance_rate",
        "capability_index",
        "screening_capability_ratio",
        "risk",
    ]
    with csv_path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in fields})
    result["csv_path"] = str(csv_path)
    return result


def assess_sms_tolerance_closure(
    virtual_metrology: dict[str, Any],
    feedback: dict[str, Any],
    *,
    target_conformance: float = 1.0,
) -> dict[str, Any]:
    """Decide whether another manufacturing-program simulation is required."""

    evaluated = [
        row
        for row in virtual_metrology.get("characteristics", [])
        if row.get("evaluation") == "evaluated"
    ]
    violations = [
        row
        for row in evaluated
        if float(row.get("conformance_rate", 0.0)) < float(target_conformance)
        or float((row.get("predicted_utilization") or {}).get("max", 0.0)) >= 1.0
    ]
    unresolved = [
        row
        for row in virtual_metrology.get("characteristics", [])
        if row.get("evaluation") in {"not_evaluated", "unsampled_region", "fit_unreliable"}
    ]
    high_risk = [
        row for row in feedback.get("characteristics", []) if row.get("risk") == "high"
    ]
    if violations or high_risk:
        status = "resimulation_required"
    elif not evaluated:
        status = "blocked_no_evaluable_tolerance"
    elif unresolved:
        status = "conditionally_conformant_with_unresolved_characteristics"
    else:
        status = "predictive_conformance_gate_passed"
    return {
        "status": status,
        "target_conformance_rate": float(target_conformance),
        "evaluated_characteristic_count": len(evaluated),
        "violating_characteristic_ids": sorted(
            {str(row.get("characteristic_id")) for row in violations + high_risk}
        ),
        "unresolved_characteristic_ids": sorted(
            {str(row.get("characteristic_id")) for row in unresolved}
        ),
        "resimulation_required": bool(violations or high_risk),
        "design_tolerances_modified": False,
        "failed_instances_retained": True,
        "boundary": (
            "A pass is predictive and numerical only. It is not physical conformance or "
            "certified process capability; unresolved characteristics remain visible."
        ),
    }
