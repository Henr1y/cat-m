"""Side-by-Side Plan, Candidate, Ablation & HITL Comparison Service (P1-24)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from .hitl import estimate_plan_economics
from .jobs import read_json
from .presentation import surface_summary


def _summarize_study_for_comparison(folder: Path, identifier: str) -> dict[str, Any]:
    manifest = read_json(folder / "run_manifest.json", {})
    capp = read_json(folder / "capp_plan.json", {})
    vm = read_json(folder / "virtual_metrology.json", {})
    skin = read_json(folder / "skin_model_shape.json", {})
    surf = surface_summary(folder, identifier)
    econ = estimate_plan_economics(capp)

    chars = []
    for c in vm.get("characteristics", []):
        if c.get("evaluation") not in {"evaluated", "evaluated_no_tolerance"}:
            continue
        pred = c.get("predicted_value_mm") or {}
        chars.append({
            "characteristic_id": c.get("characteristic_id"),
            "name": c.get("name") or c.get("characteristic_id"),
            "kind": c.get("evaluation_kind"),
            "tolerance_um": round(float(c.get("tolerance_mm") or 0.0) * 1000.0, 2) if c.get("tolerance_mm") else None,
            "predicted_mean_um": round(float(pred.get("mean", 0.0)) * 1000.0, 3),
            "predicted_max_um": round(float(pred.get("max", 0.0)) * 1000.0, 3),
            "conformance_rate": c.get("conformance_rate"),
            "status": c.get("status"),
        })

    eval_rates = [float(c["conformance_rate"]) for c in chars if isinstance(c.get("conformance_rate"), (int, float))]
    total_field = (surf.get("fields") or {}).get("total") or {}

    return {
        "id": identifier,
        "case_id": manifest.get("case_id", folder.name),
        "origin": manifest.get("origin") or (manifest.get("cat_m") or {}).get("request_mode", "study"),
        "planning_strategy": capp.get("planning_strategy", "default"),
        "capp_audit_status": (capp.get("constraint_audit") or {}).get("status"),
        "llm_mode": (manifest.get("llm_execution") or {}).get("capp_selection"),
        "economics": econ,
        "surface_metrics": {
            "rms_um": round(float(total_field.get("rms_um") or ((skin.get("summary") or {}).get("rms_deviation_mm", 0.0) * 1000.0)), 3),
            "bound_um": round(float(total_field.get("bound_um") or ((skin.get("summary") or {}).get("max_abs_deviation_mm", 0.0) * 1000.0)), 3),
            "modeled_face_count": len(surf.get("modeled_face_ids", [])),
            "unmodeled_face_count": len(surf.get("unmodeled_face_ids", [])),
        },
        "conformance_summary": {
            "evaluated_count": len(chars),
            "mean_conformance_rate": round(sum(eval_rates) / len(eval_rates), 4) if eval_rates else None,
            "min_conformance_rate": round(min(eval_rates), 4) if eval_rates else None,
            "passing_characteristic_count": sum(1 for r in eval_rates if r >= 0.95),
        },
        "operations": [
            {
                "no": op.get("operation_no"),
                "setup": op.get("setup_id"),
                "feature": op.get("feature_id"),
                "process": op.get("process_id"),
                "name": op.get("operation"),
                "machine": (op.get("machine") or {}).get("name") or (op.get("machine") or {}).get("id"),
                "tool": (op.get("tool") or {}).get("name") or (op.get("tool") or {}).get("id"),
            }
            for op in capp.get("operations", [])
        ],
        "characteristics": chars,
        "surface_glb_url": f"/api/results/{identifier}/surface?field=total&scale=25",
    }


def compare_two_studies(
    left_folder: Path,
    left_id: str,
    right_folder: Path,
    right_id: str,
) -> dict[str, Any]:
    """Build side-by-side comparison payload between two studies / revisions."""
    left = _summarize_study_for_comparison(left_folder, left_id)
    right = _summarize_study_for_comparison(right_folder, right_id)

    right_chars = {c["characteristic_id"]: c for c in right["characteristics"]}
    char_deltas = []
    for lc in left["characteristics"]:
        rc = right_chars.get(lc["characteristic_id"])
        if rc is None:
            continue
        l_conf = lc["conformance_rate"]
        r_conf = rc["conformance_rate"]
        char_deltas.append({
            "characteristic_id": lc["characteristic_id"],
            "name": lc["name"],
            "kind": lc["kind"],
            "tolerance_um": lc["tolerance_um"],
            "left_mean_um": lc["predicted_mean_um"],
            "right_mean_um": rc["predicted_mean_um"],
            "delta_mean_um": round(rc["predicted_mean_um"] - lc["predicted_mean_um"], 3),
            "left_conformance": l_conf,
            "right_conformance": r_conf,
            "delta_conformance": round(float(r_conf) - float(l_conf), 4) if (l_conf is not None and r_conf is not None) else None,
        })

    return {
        "schema": "CAT-M-Study-Comparison/1.0",
        "left": left,
        "right": right,
        "summary_delta": {
            "rms_delta_um": round(right["surface_metrics"]["rms_um"] - left["surface_metrics"]["rms_um"], 3),
            "min_conformance_delta": (
                round((right["conformance_summary"]["min_conformance_rate"] or 0.0) - (left["conformance_summary"]["min_conformance_rate"] or 0.0), 4)
                if (left["conformance_summary"]["min_conformance_rate"] is not None and right["conformance_summary"]["min_conformance_rate"] is not None)
                else None
            ),
            "operation_count_delta": right["economics"]["operation_count"] - left["economics"]["operation_count"],
            "cycle_minutes_delta": round(right["economics"]["estimated_total_cycle_minutes"] - left["economics"]["estimated_total_cycle_minutes"], 2),
            "unit_cost_delta_usd": round(right["economics"]["estimated_batch_unit_cost_usd"] - left["economics"]["estimated_batch_unit_cost_usd"], 2),
        },
        "characteristic_comparison": char_deltas,
    }


def list_candidates_for_study(folder: Path) -> list[dict[str, Any]]:
    """Return all deterministic CAPP candidates (`minimum_steps`, `balanced`, `quality_first`) stored in a study."""
    candidates = read_json(folder / "capp_candidates.json", [])
    rows = []
    for cand in candidates:
        econ = estimate_plan_economics(cand)
        rows.append({
            "candidate_id": cand.get("candidate_id"),
            "planning_strategy": cand.get("planning_strategy"),
            "audit_status": (cand.get("constraint_audit") or {}).get("status"),
            "economics": econ,
            "operations": [
                {
                    "original_operation_no": op.get("operation_no"),
                    "no": op.get("operation_no"),
                    "setup": op.get("setup_id"),
                    "feature": op.get("feature_id"),
                    "process": op.get("process_id"),
                    "name": op.get("operation"),
                    "machine_id": (op.get("machine") or {}).get("id"),
                    "tool_id": (op.get("tool") or {}).get("id"),
                    "parameters": op.get("parameter_window", {}),
                }
                for op in cand.get("operations", [])
            ],
        })
    return rows
