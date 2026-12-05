"""Input-mode contract for AP242-only vs AP242+QIF paired execution.

Paired AP242+QIF is the full-capability mode. AP242-only is an explicit
degraded mode: design geometry, PMI, CAPP, predictive SMS and AP242-based
virtual metrology remain available, but QIF quality semantics, cross-standard
association and the QIF-indexed ANSYS carrier are out of scope.
"""

from __future__ import annotations

from typing import Any


INPUT_MODE_PAIRED = "ap242_qif_paired"
INPUT_MODE_AP242_ONLY = "ap242_only"

AUTHORITY_CONTRACT = {
    "design_geometry_and_pmi": "AP242",
    "quality_semantics": "QIF MBD",
    "measurements": "not provided",
    "conflict_policy": "QIF conflicts are reported and never silently overwrite AP242",
    "blocking_action": (
        "conflict_review / type_mismatch / datum_sequence_mismatch rows remain "
        "visible to CAPP and SMS; AP242 numeric values stay in force"
    ),
}

DEGRADED_CAPABILITIES = [
    "qif_feature_characteristic_datum_parsing",
    "qif_trimmed_parametric_tessellation",
    "ap242_qif_face_association",
    "qif_to_solver_triangle_projection",
    "ansys_qif_indexed_sms_carrier",
    "qif_virtual_metrology_characteristics",
    "cross_standard_numeric_conflict_audit",
]


def empty_qif_mbd() -> dict[str, Any]:
    return {
        "schema": "BIT-QIF-MBD/1.0",
        "source": {"filename": None, "qif_version": None},
        "product": {},
        "validation": {"status": "qif_absent"},
        "faces": [],
        "machining_features": [],
        "pmi_annotations": [],
        "datum_definitions": [],
        "datum_reference_frames": [],
        "statistics": {
            "face_count": 0,
            "feature_count": 0,
            "characteristic_count": 0,
            "datum_count": 0,
            "datum_reference_frame_count": 0,
            "authoritative_link_count": 0,
            "unlinked_characteristic_count": 0,
            "semantic_link_coverage": 0.0,
        },
        "research_semantics": {
            "authoritative_source": "absent",
            "association_method": "not_applicable_qif_absent",
        },
    }


def mode_contract(input_mode: str) -> dict[str, Any]:
    paired = input_mode == INPUT_MODE_PAIRED
    contract = dict(AUTHORITY_CONTRACT)
    if not paired:
        contract["quality_semantics"] = "absent"
        contract["conflict_policy"] = (
            "cross-standard comparison is not applicable because QIF was not provided"
        )
        contract["blocking_action"] = "not_applicable_qif_absent"
    return {
        "input_mode": input_mode,
        "capability_mode": "full" if paired else "degraded",
        "authority_contract": contract,
        "degraded_capabilities": [] if paired else list(DEGRADED_CAPABILITIES),
        "scientific_boundary": (
            "Paired AP242+QIF is the full-capability digital thread. AP242-only "
            "keeps design-side CAPP/SMS/virtual metrology but cannot claim QIF "
            "quality semantics, QIF-indexed ANSYS carriers, or cross-standard "
            "conflict clearance."
        ),
    }
