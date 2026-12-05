from __future__ import annotations

from collections import defaultdict
from typing import Any

from .llm import LLMService
from .skin import _face_constraints, _face_processes
from .sms_calibration import audit_program_faces, calibrate_face


ALLOWED_MECHANISMS = {
    "setup_form",
    "machine_waviness",
    "process_tool_marks",
    "stochastic_roughness",
}


def _face_char_length_mm(face: dict[str, Any]) -> float | None:
    bbox = face.get("bbox_mm")
    if not bbox or len(bbox) != 6:
        return None
    extents = [float(bbox[i + 3]) - float(bbox[i]) for i in range(3)]
    largest = max(extents)
    return largest if largest > 0 else None


def build_sms_program(
    mbd: dict[str, Any],
    capp: dict[str, Any],
    llm: LLMService,
    *,
    use_llm: bool = True,
) -> dict[str, Any]:
    constraints = _face_constraints(mbd)
    processes = _face_processes(capp)
    operations_by_face: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for operation in capp.get("operations", []):
        for face_id in operation.get("face_ids", []):
            operations_by_face[int(face_id)].append(operation)

    faces = []
    for face in mbd.get("faces", []):
        face_id = int(face["face_id"])
        process = processes.get(face_id, "finish_milling")
        operations = operations_by_face.get(face_id, [])
        constraint = constraints.get(face_id)
        qif_ids = sorted(
            {
                value
                for operation in operations
                for value in operation.get("traceability", {}).get("qif_characteristic_ids", [])
            }
        )
        calibration = calibrate_face(
            process,
            char_length_mm=_face_char_length_mm(face),
            ra_requirement_um=(constraint or {}).get("ra_um"),
        )
        faces.append(
            {
                "face_id": face_id,
                "process_id": process,
                "operation_nos": [item["operation_no"] for item in operations],
                "amplitude_mm": calibration["amplitude_mm"],
                "ap242_pmi_ids": (constraint or {}).get("pmi_ids", []),
                "qif_characteristic_ids": qif_ids,
                "mechanisms": calibration["mechanisms"],
                "calibration": calibration,
                "parameter_basis": [item.get("parameter_window", {}) for item in operations],
                "evidence_contract": (
                    "CAPP/process and tolerance bound select the mechanism family; the numerical "
                    "engine, not the LLM, evaluates the seeded Gaussian-correlated ten-mode KL "
                    "field and applies the resulting scalar deviation along mesh normals."
                ),
            }
        )
    program = {
        "schema": "BIT-Predictive-SMS-Program/1.2",
        "status": "bounded_predictive_hypothesis",
        "faces": faces,
        "numerical_engine": (
            "seeded face-wise squared-exponential Gaussian field with a 10-mode KL "
            "expansion (landmark Nystrom extension on large meshes), applied along normals"
        ),
        "amplitude_basis": (
            "DIN 4760 component decomposition with literature-calibrated per-process "
            "ranges (sms_mechanism_library.json); mechanism weights are the component "
            "P-V shares, not hand-tuned constants"
        ),
        "measurement_results_used": False,
    }
    if use_llm:
        llm_result = llm.infer_sms_mechanisms(capp, mbd, program)
    else:
        llm_result = {
            "used": False,
            "mode": "offline_physics_informed_sms_baseline_explicitly_disabled",
            "process_overrides": [],
            "face_overrides": [],
            "operation_error_overrides": [],
            "analysis": (
                "LLM inference was explicitly disabled; the deterministic, "
                "physics-informed mechanism program was retained."
            ),
            "status": llm.status,
        }
    known_faces = {item["face_id"]: item for item in faces}
    base_amplitudes = {item["face_id"]: float(item["amplitude_mm"]) for item in faces}
    applied = []
    applied_processes = []

    def bounded_mechanisms(override: dict[str, Any]) -> list[dict[str, Any]]:
        mechanisms = []
        for mechanism in override.get("mechanisms", []):
            name = str(mechanism.get("name", ""))
            if name not in ALLOWED_MECHANISMS:
                continue
            weight = min(1.0, max(0.0, float(mechanism.get("weight", 0.0))))
            mechanisms.append({"name": name, "weight": weight})
        return mechanisms

    if llm_result.get("used"):
        allowed_processes = {item["process_id"] for item in faces}
        for override in llm_result.get("process_overrides", []):
            process_id = str(override.get("process_id", ""))
            if process_id not in allowed_processes:
                continue
            scale = min(1.5, max(0.5, float(override.get("amplitude_scale", 1.0))))
            mechanisms = bounded_mechanisms(override)
            for target in faces:
                if target["process_id"] != process_id:
                    continue
                target["amplitude_mm"] = round(base_amplitudes[target["face_id"]] * scale, 8)
                if mechanisms:
                    target["mechanisms"] = mechanisms
            applied_processes.append(process_id)
        for override in llm_result.get("face_overrides", []):
            try:
                face_id = int(override.get("face_id"))
            except (TypeError, ValueError):
                continue
            target = known_faces.get(face_id)
            if target is None:
                continue
            scale = min(1.5, max(0.5, float(override.get("amplitude_scale", 1.0))))
            mechanisms = bounded_mechanisms(override)
            target["amplitude_mm"] = round(base_amplitudes[face_id] * scale, 8)
            if mechanisms:
                target["mechanisms"] = mechanisms
            applied.append(face_id)
    program["reasoning"] = llm_result
    program["reasoning_source"] = llm_result.get("mode")
    program["llm_override_process_ids"] = sorted(set(applied_processes))
    program["llm_override_face_ids"] = sorted(applied)
    # Audit the final amplitudes (after any LLM scaling) against the
    # literature envelope; diagnostic only, never clipped.
    program["calibration_audit"] = audit_program_faces(faces)
    return program


