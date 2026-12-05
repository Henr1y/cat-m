"""Literature-informed SMS process priors and internal consistency audit.

These catalog priors are not calibrated against measured machine or part data.

The mechanism library (``data/catalog/sms_mechanism_library.json``) stores,
per process class, literature research ranges for achievable roughness
(Ra), form error per 100 mm and waviness, together with their sources
(Machinery's Handbook 31st ed., Kalpakjian & Schmid 8th ed., Tschätsch
2009, DIN 4760, Whitehouse 2011, ISO 286-1).  This module

1. derives each face's deviation amplitude and mechanism weights from
   the DIN 4760 component decomposition instead of hardcoded numbers,
2. audits the final (possibly LLM-scaled) program against the
   literature envelope, and
3. cross-checks virtual-metrology form results against both the engine
   contract (P-V <= 2*amplitude) and the library plausibility band.

All checks are diagnostic: they flag, they never silently rewrite the
program, so the manufacturing-oriented tolerance assessment stays
non-circular.
"""

from __future__ import annotations

import json
from functools import lru_cache
from typing import Any

from .config import CATALOG_ROOT


LIBRARY_FILENAME = "sms_mechanism_library.json"
DEFAULT_PROCESS = "finish_milling"
DEFAULT_CHAR_LENGTH_MM = 50.0
LENGTH_FACTOR_MIN = 0.15
LENGTH_FACTOR_MAX = 3.0


@lru_cache(maxsize=1)
def load_sms_mechanism_library() -> dict[str, Any]:
    path = CATALOG_ROOT / LIBRARY_FILENAME
    return json.loads(path.read_text(encoding="utf-8"))


def _length_factor(char_length_mm: float) -> float:
    return min(LENGTH_FACTOR_MAX, max(LENGTH_FACTOR_MIN, char_length_mm / 100.0))


def _components_um(
    entry: dict[str, Any],
    length_factor: float,
    level: str,
    ra_um: float | None = None,
) -> dict[str, float]:
    """P-V components in micrometres at a library level (min/typical/max)."""

    ra = float(ra_um if ra_um is not None else entry["ra_um"][level])
    roughness_pv = float(entry["rz_over_ra"]) * ra
    share = float(entry["deterministic_mark_share"])
    return {
        "setup_form": float(entry["form_um_per_100mm"][level]) * length_factor,
        "machine_waviness": float(entry["waviness_pv_um"][level]),
        "process_tool_marks": roughness_pv * share,
        "stochastic_roughness": roughness_pv * (1.0 - share),
    }


def calibrate_face(
    process: str,
    char_length_mm: float | None = None,
    ra_requirement_um: float | None = None,
) -> dict[str, Any]:
    """Literature-calibrated amplitude, envelope and mechanism weights for one face."""

    library = load_sms_mechanism_library()
    processes = library["processes"]
    entry = processes.get(process)
    process_in_library = entry is not None
    if entry is None:
        entry = processes[DEFAULT_PROCESS]
    length_known = char_length_mm is not None and char_length_mm > 0
    length_mm = float(char_length_mm) if length_known else DEFAULT_CHAR_LENGTH_MM
    factor = _length_factor(length_mm)

    ra_min = float(entry["ra_um"]["min"])
    ra_typical = float(entry["ra_um"]["typical"])
    ra_flags: list[str] = []
    ra_used = ra_typical
    ra_source = "process_typical"
    if ra_requirement_um is not None and ra_requirement_um > 0:
        required = float(ra_requirement_um)
        if required < ra_min:
            # The requirement is below the documented process capability:
            # predict at the capability limit and flag, do not pretend.
            ra_used = ra_typical
            ra_source = "process_typical"
            ra_flags.append("ra_requirement_below_process_capability")
        elif required < ra_typical:
            ra_flags.append("ra_requirement_below_typical_requires_process_validation")

    components = _components_um(entry, factor, "typical", ra_used)
    total_pv_um = sum(components.values())
    amplitude_mm = total_pv_um / 2.0 / 1000.0
    envelope_lo_mm = sum(_components_um(entry, factor, "min").values()) / 2.0 / 1000.0
    envelope_hi_mm = sum(_components_um(entry, factor, "max").values()) / 2.0 / 1000.0

    frequency_bands = {
        "setup_form": "very_low",
        "machine_waviness": "low",
        "process_tool_marks": "mid",
        "stochastic_roughness": "high",
    }
    mechanisms = [
        {
            "name": name,
            "weight": round(value / total_pv_um, 6),
            "frequency_band": frequency_bands[name],
            "component_pv_um": round(value, 4),
        }
        for name, value in components.items()
    ]
    return {
        "amplitude_mm": round(amplitude_mm, 8),
        "evidence_level": "process_research_prior_not_measured_calibration",
        "measured_calibration_available": False,
        "amplitude_envelope_mm": [round(envelope_lo_mm, 8), round(envelope_hi_mm, 8)],
        "wavelengths_mm": {
            "machine_waviness": float(entry.get("waviness_wavelength_mm", 10.0)),
            "process_tool_marks": float(entry.get("tool_mark_wavelength_mm", 0.5)),
        },
        "mechanisms": mechanisms,
        "components_pv_um": {k: round(v, 4) for k, v in components.items()},
        "total_pv_um": round(total_pv_um, 4),
        "char_length_mm": round(length_mm, 4),
        "char_length_source": "face_bbox" if length_known else "default_assumed",
        "length_factor": round(factor, 6),
        "ra_used_um": round(ra_used, 4),
        "ra_source": ra_source,
        "process_in_library": process_in_library,
        "calibration_flags": ra_flags
        + ([] if process_in_library else ["process_not_in_library_default_used"]),
        "library_schema": library.get("schema"),
        "it_grades": entry.get("it_grades"),
    }


def audit_program_faces(faces: list[dict[str, Any]]) -> dict[str, Any]:
    """Self-consistency audit of the final program against the literature envelope.

    Runs after any LLM overrides so the audited amplitude is exactly what
    the numerical engine will use.
    """

    checks: list[dict[str, Any]] = []
    violation_count = 0
    for face in faces:
        calibration = face.get("calibration")
        if not calibration:
            continue
        amplitude = float(face.get("amplitude_mm", 0.0))
        lo, hi = calibration["amplitude_envelope_mm"]
        flags = list(calibration.get("calibration_flags", []))
        if amplitude < float(lo) - 1e-12:
            flags.append("amplitude_below_literature_envelope")
        elif amplitude > float(hi) + 1e-12:
            flags.append("amplitude_above_literature_envelope")
        if flags:
            violation_count += any("envelope" in flag for flag in flags)
            checks.append(
                {
                    "face_id": face.get("face_id"),
                    "process_id": face.get("process_id"),
                    "amplitude_mm": amplitude,
                    "amplitude_envelope_mm": [lo, hi],
                    "flags": flags,
                }
            )
    calibrated = [face for face in faces if face.get("calibration")]
    return {
        "schema": "BIT-SMS-Calibration-Audit/1.0",
        "calibrated_face_count": len(calibrated),
        "uncalibrated_face_count": len(faces) - len(calibrated),
        "envelope_violation_count": int(violation_count),
        "flagged_faces": checks,
        "policy": (
            "flags are diagnostic; amplitudes are never clipped to the tolerance zone "
            "so the downstream tolerance assessment remains non-circular"
        ),
    }


_FORM_KINDS = {"flatness", "cylindricity", "circularity", "straightness", "profile"}


def cross_check_virtual_metrology(
    sms_program: dict[str, Any],
    virtual_metrology: dict[str, Any],
) -> dict[str, Any]:
    """Cross-check simulated-inspection form results against the SMS program.

    Engine contract (hard): every sampled form value must stay below the
    P-V bound of the most permissive contributing face. For the sequential
    engine this is twice the sum of each operation amplitude multiplied by
    its declared material-removal retention factor.
    Library plausibility (soft): the predicted form value should not
    exceed the literature worst-case envelope for the executing process.
    """

    faces_by_id = {
        int(item["face_id"]): item for item in sms_program.get("faces", [])
    }
    rows: list[dict[str, Any]] = []
    hard_violations = 0
    above_library = 0
    for characteristic in virtual_metrology.get("characteristics", []):
        if characteristic.get("evaluation") not in {"evaluated", "evaluated_no_tolerance"}:
            continue
        kind = characteristic.get("evaluation_kind")
        if kind not in _FORM_KINDS:
            continue
        target_faces = [
            faces_by_id[int(v)]
            for v in characteristic.get("target_face_ids", [])
            if int(v) in faces_by_id
        ]
        calibrated = [f for f in target_faces if f.get("calibration")]
        if not calibrated:
            continue
        predicted = characteristic.get("predicted_value_mm", {})
        predicted_max = float(predicted.get("max", predicted.get("mean", 0.0)))
        def effective_amplitude(face: dict[str, Any]) -> float:
            operation_models = face.get("operation_models") or []
            if operation_models:
                return sum(
                    float(item.get("amplitude_mm", 0.0))
                    * float(item.get("retention_factor", 1.0))
                    # The numerical engine adds a declared setup/operation-shared
                    # vector whose norm is 8% of the stage amplitude.
                    * 1.08
                    for item in operation_models
                )
            return float(face.get("amplitude_mm", 0.0))

        engine_bound_mm = 2.0 * max(effective_amplitude(f) for f in calibrated)
        library_hi_mm = 2.0 * max(
            float(f["calibration"]["amplitude_envelope_mm"][1]) for f in calibrated
        )
        engine_ok = predicted_max <= engine_bound_mm + 1e-9
        library_ok = predicted_max <= library_hi_mm + 1e-9
        hard_violations += not engine_ok
        above_library += not library_ok
        rows.append(
            {
                "characteristic_id": characteristic.get("characteristic_id"),
                "evaluation_kind": kind,
                "predicted_max_mm": round(predicted_max, 7),
                "engine_pv_bound_mm": round(engine_bound_mm, 7),
                "engine_bound_basis": (
                    "sequential_operation_amplitudes_with_retention_and_8pct_shared_pose"
                    if any(f.get("operation_models") for f in calibrated)
                    else "single_face_amplitude"
                ),
                "engine_contract_satisfied": bool(engine_ok),
                "library_worst_case_mm": round(library_hi_mm, 7),
                "within_library_worst_case": bool(library_ok),
                "process_ids": sorted({str(f.get("process_id")) for f in calibrated}),
            }
        )
    checked = len(rows)
    return {
        "schema": "BIT-SMS-SelfConsistency/1.0",
        "status": (
            "engine_contract_violated"
            if hard_violations
            else "consistent"
            if checked
            else "no_form_characteristic_checked"
        ),
        "checked_characteristic_count": checked,
        "engine_contract_violation_count": int(hard_violations),
        "above_library_worst_case_count": int(above_library),
        "checks": rows,
        "interpretation": (
            "engine contract violations indicate a numerical-engine bug; values above the "
            "library worst case indicate a mechanism-parameter or override anomaly and are "
            "reported, not suppressed"
        ),
        "calibration_audit": sms_program.get("calibration_audit"),
    }
