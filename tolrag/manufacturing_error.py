from __future__ import annotations

import copy
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from .config import CATALOG_ROOT
from .sms_calibration import calibrate_face


SYSTEMATIC_ERROR_LIBRARY = {
    "setup_and_datum_pose": {
        "model": "setup_shared_small_displacement_surrogate",
        "evidence": "unified_machining_error_framework_2008",
        "status": "bounded_prior_missing_fixture_calibration",
    },
    "machine_geometric_error": {
        "model": "shared_low_order_volumetric_geometric_error_surrogate",
        "evidence": "nist_machine_tool_calibration_2023 + renishaw_carto_volumetric_compensation",
        "status": "bounded_prior_missing_current_21_dof_error_map",
    },
    "machine_thermal_error": {
        "model": "shared_low_order_thermal_drift_surrogate",
        "evidence": "nist_thermal_issues_machine_tools",
        "status": "bounded_prior_missing_temperature_state",
    },
    "tool_deflection": {
        "model": "parameter_conditioned_compliance_surrogate",
        "evidence": "tool_deflection_compensation_2011",
        "status": "bounded_prior_missing_exact_tool_assembly_compliance",
    },
    "tool_runout_and_wear": {
        "model": "tool_rotation_correlated_signature_surrogate",
        "evidence": "manufacturing_parameter_priors_v1",
        "status": "bounded_prior_missing_runout_and_wear_measurement",
    },
    "kinematic_surface_signature": {
        "model": "feed_tooth_process_kinematic_marks_surrogate",
        "evidence": "sandvik_milling_formulas_metric",
        "status": "parameter_conditioned_where_available",
    },
    "fixture_induced_deformation": {
        "model": "setup_shared_fixture_deformation_surrogate",
        "evidence": "unified_machining_error_framework_2008",
        "status": "bounded_prior_missing_clamp_force_and_contact_model",
    },
}

RANDOM_ERROR_LIBRARY = {
    "setup_repeatability": {
        "scope": "shared_by_setup",
        "distribution": "zero_mean_bounded_gaussian_prior",
    },
    "operation_variability": {
        "scope": "shared_by_operation",
        "distribution": "zero_mean_bounded_gaussian_prior",
    },
    "spatial_surface_residual": {
        "scope": "face_spatial",
        "distribution": "squared_exponential_gaussian_kl",
    },
}


def _library_records(names: list[str], library: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    return [{"name": name, **library[name]} for name in names if name in library]


def _llm_operation_overrides(sms_program: dict[str, Any]) -> dict[int, dict[str, Any]]:
    reasoning = sms_program.get("reasoning") or {}
    if not reasoning.get("used"):
        return {}
    result: dict[int, dict[str, Any]] = {}
    for item in reasoning.get("operation_error_overrides", []):
        try:
            result[int(item["operation_no"])] = item
        except (KeyError, TypeError, ValueError):
            continue
    return result


def _catalog(name: str) -> Any:
    return json.loads((CATALOG_ROOT / name).read_text(encoding="utf-8"))


def _midpoint(value: Any) -> tuple[float | None, str]:
    if isinstance(value, (int, float)):
        return float(value), "capp_exact_numeric"
    # A hyphen following a numeric bound (possibly with a unit) separates a
    # range; a second sign still belongs to the next bound: -10--2 -> -10, -2.
    text = re.sub(r"(?<=[\d%])\s*[-–—]\s*(?=[+-]?\d)", " to ", str(value))
    numbers = [float(item) for item in re.findall(r"[-+]?\d+(?:\.\d+)?", text)]
    if len(numbers) >= 2:
        return 0.5 * (numbers[0] + numbers[1]), "capp_range_midpoint_research_assumption"
    if numbers:
        return numbers[0], "capp_text_numeric_research_assumption"
    return None, "unresolved"


def _face_length(face: dict[str, Any]) -> float | None:
    bbox = face.get("bbox_mm")
    if not bbox or len(bbox) != 6:
        return None
    extents = [float(bbox[i + 3]) - float(bbox[i]) for i in range(3)]
    return max(extents) if max(extents) > 0 else None


def _plane_normal(face: dict[str, Any]) -> list[float] | None:
    if str(face.get("surface_type") or "").lower() != "plane":
        return None
    raw = (face.get("surface_parameters") or {}).get("normal")
    if not isinstance(raw, list) or len(raw) != 3:
        return None
    norm = math.sqrt(sum(float(value) ** 2 for value in raw))
    if norm <= 1e-12:
        return None
    return [float(value) / norm for value in raw]


def _opposite_planar_donor(
    face_id: int,
    faces_meta: dict[int, dict[str, Any]],
    operations_by_face: dict[int, list[dict[str, Any]]],
) -> tuple[int, float] | None:
    """Find a strongly congruent, already-planned opposite planar surface.

    This is deliberately narrow: it completes an obvious two-sided machining
    route but does not turn every uncovered surface into an assumed finish face.
    """

    target = faces_meta[face_id]
    target_normal = _plane_normal(target)
    target_area = float(target.get("area_mm2") or 0.0)
    target_center = target.get("centroid_mm") or []
    target_sizes = sorted(float(v) for v in target.get("characteristic_sizes_mm", []))
    if target_normal is None or target_area <= 0 or len(target_center) != 3 or len(target_sizes) < 2:
        return None
    best: tuple[float, int] | None = None
    for donor_id, history in operations_by_face.items():
        if not history or donor_id == face_id:
            continue
        if any(item.get("coverage_inference") for item in history):
            continue
        donor = faces_meta.get(donor_id) or {}
        donor_normal = _plane_normal(donor)
        donor_area = float(donor.get("area_mm2") or 0.0)
        donor_center = donor.get("centroid_mm") or []
        donor_sizes = sorted(float(v) for v in donor.get("characteristic_sizes_mm", []))
        if donor_normal is None or donor_area <= 0 or len(donor_center) != 3 or len(donor_sizes) < 2:
            continue
        dot = sum(a * b for a, b in zip(target_normal, donor_normal))
        if dot > -0.95:
            continue
        area_ratio = target_area / donor_area
        if not 0.5 <= area_ratio <= 2.0:
            continue
        size_ratios = [
            min(a, b) / max(a, b, 1e-12)
            for a, b in zip(target_sizes[-2:], donor_sizes[-2:])
        ]
        if min(size_ratios) < 0.5:
            continue
        delta = [float(a) - float(b) for a, b in zip(target_center, donor_center)]
        normal_offset = sum(delta[i] * target_normal[i] for i in range(3))
        transverse = math.sqrt(
            sum((delta[i] - normal_offset * target_normal[i]) ** 2 for i in range(3))
        )
        if transverse > 0.12 * max(target_sizes[-1], donor_sizes[-1], 1.0):
            continue
        score = (
            abs(math.log(area_ratio))
            + sum(1.0 - ratio for ratio in size_ratios)
            + transverse / max(target_sizes[-1], donor_sizes[-1], 1.0)
        )
        if best is None or score < best[0]:
            best = (score, donor_id)
    return (best[1], best[0]) if best is not None else None


def _resolved_parameters(operation: dict[str, Any], tool: dict[str, Any]) -> dict[str, Any]:
    window = dict(operation.get("parameter_window") or {})
    resolved: dict[str, Any] = {}
    aliases = {
        "vc_m_per_min": "cutting_speed_m_min",
        "fz_mm_per_tooth": "feed_per_tooth_mm",
        "feed_mm_per_rev": "feed_per_revolution_mm",
        "depth_of_cut_mm": "axial_depth_mm",
        "downfeed_mm_per_pass": "axial_depth_mm",
    }
    for raw_name, raw_value in window.items():
        value, basis = _midpoint(raw_value)
        resolved[aliases.get(raw_name, raw_name)] = {
            "value": value,
            "raw": raw_value,
            "basis": basis,
            "source": operation.get("parameter_source"),
        }

    selection = list(tool.get("selection_fields") or [])
    resolved["tool_geometry_status"] = {
        "value": None,
        "basis": "catalogue_family_only_exact_assembly_not_identified",
        "required_fields": selection,
    }
    return resolved


def _derived_milling_quantities(parameters: dict[str, Any]) -> dict[str, Any]:
    def val(name: str) -> float | None:
        record = parameters.get(name) or {}
        value = record.get("value") if isinstance(record, dict) else None
        return float(value) if isinstance(value, (int, float)) else None

    vc = val("cutting_speed_m_min")
    diameter = val("tool_diameter_mm")
    teeth = val("effective_teeth")
    fz = val("feed_per_tooth_mm")
    ap = val("axial_depth_mm")
    ae = val("radial_engagement_mm")
    kc = val("specific_cutting_force_n_mm2")
    result: dict[str, Any] = {}
    if vc and diameter:
        rpm = vc * 1000.0 / (math.pi * diameter)
        result["spindle_speed_rpm"] = {
            "value": round(rpm, 6),
            "formula": "n=vc*1000/(pi*Dcap)",
            "source_id": "sandvik_milling_formulas_metric",
        }
        if fz and teeth:
            feed = fz * rpm * teeth
            result["table_feed_mm_min"] = {
                "value": round(feed, 6),
                "formula": "vf=fz*n*zc",
                "source_id": "sandvik_milling_formulas_metric",
            }
            if ap and ae:
                result["mrr_cm3_min"] = {
                    "value": round(ap * ae * feed / 1000.0, 6),
                    "formula": "Q=ap*ae*vf/1000",
                    "source_id": "sandvik_milling_formulas_metric",
                }
                if kc:
                    power = ae * ap * feed * kc / 60_000_000.0
                    result["net_cutting_power_kw"] = {
                        "value": round(power, 6),
                        "formula": "Pc=ae*ap*vf*kc/(60*10^6)",
                        "source_id": "sandvik_milling_formulas_metric",
                    }
    return result


def build_manufacturing_error_program(
    mbd: dict[str, Any],
    capp: dict[str, Any],
    sms_program: dict[str, Any],
    *, model_mode: str = 'sequential',
) -> dict[str, Any]:
    """Compile CAPP resources into an auditable operation-wise error program.

    The compiler never invents a machine calibration. Missing values remain
    explicit research priors and are consumed only by the bounded surrogate.
    """

    machines = {item["id"]: item for item in _catalog("machines.json")}
    tools = {item["id"]: item for item in _catalog("tools.json")}
    faces_meta = {int(item["face_id"]): item for item in mbd.get("faces", [])}
    sms_faces = {int(item["face_id"]): item for item in sms_program.get("faces", [])}
    constraints = {
        int(item["face_id"]): item for item in sms_program.get("faces", [])
    }
    operations_by_face: dict[int, list[dict[str, Any]]] = defaultdict(list)
    operation_models: list[dict[str, Any]] = []
    llm_overrides = _llm_operation_overrides(sms_program)

    for operation in capp.get("operations", []):
        machine_record = operation.get("machine") or {}
        tool_record = operation.get("tool") or {}
        machine = machines.get(str(machine_record.get("id")), {})
        tool = tools.get(str(tool_record.get("id")), {})
        parameters = _resolved_parameters(operation, tool)
        operation_no = int(operation.get("operation_no", 0))
        llm_override = llm_overrides.get(operation_no)
        systematic_names = list(SYSTEMATIC_ERROR_LIBRARY)
        random_names = list(RANDOM_ERROR_LIBRARY)
        systematic_scale = 1.0
        random_scale = 1.0
        if llm_override:
            selected_systematic = [
                str(name)
                for name in llm_override.get("systematic_mechanisms", [])
                if str(name) in SYSTEMATIC_ERROR_LIBRARY
            ]
            selected_random = [
                str(name)
                for name in llm_override.get("random_mechanisms", [])
                if str(name) in RANDOM_ERROR_LIBRARY
            ]
            systematic_names = selected_systematic or systematic_names
            random_names = selected_random or random_names
            systematic_scale = min(
                1.5, max(0.5, float(llm_override.get("systematic_scale", 1.0)))
            )
            random_scale = min(
                1.5, max(0.5, float(llm_override.get("random_scale", 1.0)))
            )
        model = {
            "operation_no": operation_no,
            "setup_id": str(operation.get("setup_id") or "SETUP-UNRESOLVED"),
            "feature_id": operation.get("feature_id"),
            "face_ids": [int(v) for v in operation.get("face_ids", [])],
            "process_id": str(operation.get("process_id") or "unresolved"),
            "machine": {
                "id": machine_record.get("id"),
                "name": machine_record.get("name"),
                "capacity": machine.get("verified_specs", {}),
                "calibration_status": "missing_current_machine_error_map",
            },
            "tool": {
                "id": tool_record.get("id"),
                "name": tool_record.get("name"),
                "family_signature": tool.get("surface_signature"),
                "identification_status": "family_only_no_exact_geometry_or_assembly",
            },
            "resolved_parameters": parameters,
            "derived_quantities": _derived_milling_quantities(parameters),
            "systematic_mechanisms": _library_records(
                systematic_names, SYSTEMATIC_ERROR_LIBRARY
            ),
            "random_mechanisms": _library_records(random_names, RANDOM_ERROR_LIBRARY),
            "systematic_scale": systematic_scale,
            "random_scale": random_scale,
            "llm_mechanism_selection": (
                {
                    "applied": True,
                    "confidence": float(llm_override.get("confidence", 0.5)),
                    "assumptions": list(llm_override.get("assumptions", [])),
                    "evidence_ids": list(llm_override.get("evidence_ids", [])),
                    "boundary": "bounded mechanism selection and scaling; not measured error data",
                }
                if llm_override
                else {"applied": False, "basis": "deterministic_full_mechanism_baseline"}
            ),
            "scientific_boundary": (
                "Machine/tool catalogue fields constrain capacity and model selection. "
                "They are not a measured error map or certified process capability."
            ),
        }
        operation_models.append(model)
        for face_id in model["face_ids"]:
            operations_by_face[face_id].append(model)

    inferred_companions: list[dict[str, Any]] = []
    for face_id in sorted(faces_meta):
        if model_mode == 'final_surface':
            break
        if operations_by_face.get(face_id):
            continue
        donor_match = _opposite_planar_donor(face_id, faces_meta, operations_by_face)
        if donor_match is None:
            continue
        donor_id, score = donor_match
        inferred_history = []
        for index, donor_operation in enumerate(operations_by_face[donor_id], 1):
            inferred = copy.deepcopy(donor_operation)
            inferred["operation_no"] = 900_000 + face_id * 100 + index
            inferred["inferred_from_operation_no"] = donor_operation["operation_no"]
            inferred["setup_id"] = f"INFERRED-OPPOSITE-{donor_operation['setup_id']}"
            inferred["face_ids"] = [face_id]
            inferred["coverage_inference"] = {
                "method": "opposite_planar_companion_surface",
                "donor_face_id": donor_id,
                "geometry_match_score": round(float(score), 8),
                "status": "research_hypothesis_requires_capp_engineer_confirmation",
            }
            inferred_history.append(inferred)
            operation_models.append(inferred)
        operations_by_face[face_id] = inferred_history
        inferred_companions.append(
            {
                "face_id": face_id,
                "donor_face_id": donor_id,
                "operation_count": len(inferred_history),
                "geometry_match_score": round(float(score), 8),
            }
        )

    coverage: list[dict[str, Any]] = []
    for face_id, face in faces_meta.items():
        history = operations_by_face.get(face_id, [])
        if model_mode == 'final_surface':
            history = history[-1:]
        target = sms_faces.get(face_id)
        if target is None:
            continue
        face_models = []
        for index, operation in enumerate(history):
            process = str(operation["process_id"])
            base = calibrate_face(
                process,
                char_length_mm=_face_length(face),
                ra_requirement_um=(target.get("calibration") or {}).get("ra_used_um"),
            )
            mechanisms = base["mechanisms"]
            if index == len(history) - 1:
                # Retain any schema-bounded LLM override on the final operation.
                base["amplitude_mm"] = float(target.get("amplitude_mm", base["amplitude_mm"]))
                mechanisms = list(target.get("mechanisms") or mechanisms)
            supplied = {
                str(item.get("name")): max(0.0, float(item.get("weight", 0.0)))
                for item in mechanisms
            }
            systematic_scale = float(operation.get("systematic_scale", 1.0))
            random_scale = float(operation.get("random_scale", 1.0))
            scaled_mechanisms = []
            for name, weight in supplied.items():
                scale = random_scale if name == "stochastic_roughness" else systematic_scale
                scaled_mechanisms.append({"name": name, "weight": weight * scale})
            weight_sum = sum(item["weight"] for item in scaled_mechanisms)
            if weight_sum > 1e-12:
                scaled_mechanisms = [
                    {"name": item["name"], "weight": item["weight"] / weight_sum}
                    for item in scaled_mechanisms
                ]
            base_random_share = supplied.get("stochastic_roughness", 0.0) / max(
                sum(supplied.values()), 1e-12
            )
            overall_scale = (
                (1.0 - base_random_share) * systematic_scale
                + base_random_share * random_scale
            )
            face_models.append(
                {
                    "operation_no": operation["operation_no"],
                    "setup_id": operation["setup_id"],
                    "process_id": process,
                    "amplitude_mm": float(base["amplitude_mm"]) * overall_scale,
                    "mechanisms": scaled_mechanisms,
                    "wavelengths_mm": base.get("wavelengths_mm"),
                    "retention_factor": 1.0 if index == len(history) - 1 else 0.18,
                    "propagation_role": "final_surface_generation" if index == len(history) - 1 else "upstream_residual_after_material_removal",
                    "machine_id": operation["machine"].get("id"),
                    "tool_id": operation["tool"].get("id"),
                    "parameter_basis": operation["resolved_parameters"],
                    "systematic_error_mechanisms": operation["systematic_mechanisms"],
                    "random_error_mechanisms": operation["random_mechanisms"],
                    "llm_mechanism_selection": operation["llm_mechanism_selection"],
                    "coverage_inference": operation.get("coverage_inference"),
                }
            )
        target["operation_models"] = face_models
        inferred_coverage = bool(
            history and any(item.get("coverage_inference") for item in history)
        )
        target["coverage_status"] = (
            "geometry_inferred_opposite_planar_companion"
            if inferred_coverage
            else "capp_operation_sequence_bound"
            if face_models
            else "no_capp_operation_no_synthetic_finish_default"
        )
        coverage.append(
            {
                "face_id": face_id,
                "operation_count": len(face_models),
                "status": target["coverage_status"],
            }
        )

    uncovered = [item["face_id"] for item in coverage if item["operation_count"] == 0]
    result = {
        "schema": "BIT-Manufacturing-Error-Program/1.0",
        "status": "predictive_final_surface_empirical_program" if model_mode == 'final_surface' else "predictive_reduced_order_multistage_program",
        "model_mode": model_mode,
        "operation_models": operation_models,
        "llm_operation_override_count": sum(
            1
            for item in operation_models
            if item.get("llm_mechanism_selection", {}).get("applied")
        ),
        "face_coverage": coverage,
        "coverage_summary": {
            "face_count": len(coverage),
            "capp_covered_face_count": len(coverage) - len(uncovered),
            "uncovered_face_count": len(uncovered),
            "uncovered_face_ids": uncovered,
            "geometry_inferred_companion_face_count": len(inferred_companions),
            "geometry_inferred_companions": inferred_companions,
        },
        "propagation_contract": (
            "Every CAPP operation is retained in order. Upstream surface error is attenuated by "
            "a declared material-removal retention surrogate; final-operation error is fully retained. "
            "Uncovered planar faces are completed only when a strongly matched, already-planned opposite "
            "companion surface exists; each inferred route is explicitly marked for engineer review."
        ),
        "scientific_boundary": (
            "This release is a reduced-order sequential surface model, not CAM swept-volume or "
            "thermo-mechanical FEA. Missing calibration and exact tool/fixture data remain explicit."
        ),
    }
    sms_program["manufacturing_error_program_schema"] = result["schema"]
    if model_mode == 'final_surface':
        result['propagation_contract'] = (
            'Only the final surface-generating CAPP operation contributes to each face. '
            'No upstream retention factor or inferred opposite-face operation is used. '
            'Uncovered faces remain nominal and are reported as unmodelled.'
        )
    sms_program['model_mode'] = model_mode
    sms_program["coverage_summary"] = result["coverage_summary"]
    sms_program["numerical_engine"] = (
        "operation-wise reduced-order systematic fields plus setup/operation-correlated and "
        "face-spatial random fields, propagated in CAPP order"
    )
    return result


def revise_program_from_tolerance_feedback(
    sms_program: dict[str, Any],
    capp: dict[str, Any],
    feedback: dict[str, Any],
    iteration: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Create an auditable counterfactual CAPP/SMS revision; never change tolerances."""

    revised = copy.deepcopy(sms_program)
    face_risk: dict[int, str] = {}
    characteristic_ids: list[str] = []
    for row in feedback.get("characteristics", []):
        risk = str(row.get("risk") or "")
        if risk not in {"high", "medium"}:
            continue
        characteristic_ids.append(str(row.get("characteristic_id")))
        for face_id in row.get("target_face_ids", []):
            current = face_risk.get(int(face_id))
            face_risk[int(face_id)] = "high" if risk == "high" or current == "high" else "medium"

    actions = []
    for face in revised.get("faces", []):
        face_id = int(face["face_id"])
        risk = face_risk.get(face_id)
        if not risk:
            continue
        factor = 0.82 if risk == "high" else 0.92
        old = float(face.get("amplitude_mm", 0.0))
        face["amplitude_mm"] = round(old * factor, 10)
        if face.get("operation_models"):
            final = face["operation_models"][-1]
            final["amplitude_mm"] = round(float(final["amplitude_mm"]) * factor, 10)
            final["closed_loop_adjustment"] = {
                "amplitude_factor": factor,
                "interpretation": (
                    "counterfactual effect of lower feed/engagement, shorter overhang, improved "
                    "calibration or a more capable finishing resource; requires CAPP engineer approval"
                ),
            }
        actions.append(
            {
                "face_id": face_id,
                "risk": risk,
                "previous_amplitude_mm": old,
                "revised_amplitude_mm": face["amplitude_mm"],
                "capp_actions": [
                    "reduce feed and radial engagement within the validated tool window",
                    "shorten tool overhang or select a stiffer tool assembly",
                    "use current machine volumetric/thermal compensation",
                    "review setup and clamp layout",
                ],
            }
        )

    revision = {
        "iteration": int(iteration),
        "status": "research_counterfactual_requires_process_engineer_approval",
        "trigger_characteristic_ids": sorted(set(characteristic_ids)),
        "target_face_ids": sorted(face_risk),
        "actions": actions,
        "design_tolerances_modified": False,
        "failed_samples_discarded": False,
        "policy": (
            "The loop modifies the predictive manufacturing program, not the AP242/QIF tolerance. "
            "All prior failed iterations remain in the closure history."
        ),
        "capp_candidate_id": capp.get("candidate_id"),
    }
    revised.setdefault("closed_loop_revisions", []).append(revision)
    return revised, revision
