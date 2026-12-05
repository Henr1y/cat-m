"""Read-only English presentation of active and immutable archived evidence."""
from collections import Counter, defaultdict
from pathlib import Path

from tolrag.english import display_name
from .hitl import estimate_plan_economics
from .jobs import read_json
from .presentation import mapping_assets, surface_summary


def _build_face_evidence_index(mbd: dict, capp: dict, crosswalk: dict) -> dict[str, dict]:
    """Build deterministic bidirectional lookup: AP242 Face ID -> Features, Ops, PMIs, QIF Faces/Chars, Datums."""
    index: dict[int, dict] = defaultdict(lambda: {
        "face_id": 0,
        "qif_face_ids": [],
        "feature_ids": [],
        "operation_nos": [],
        "pmi_ids": [],
        "qif_characteristic_ids": [],
        "datum_labels": [],
    })
    ap_to_qif = crosswalk.get("ap242_face_to_qif_faces", {})
    for k, q_list in ap_to_qif.items():
        if str(k).lstrip("-").isdigit():
            fid = int(k)
            index[fid]["face_id"] = fid
            index[fid]["qif_face_ids"] = sorted({int(x) for x in q_list})
    for q_key, ap_list in crosswalk.get("qif_face_to_ap242_faces", {}).items():
        if str(q_key).lstrip("-").isdigit():
            qfid = int(q_key)
            for ap_f in ap_list:
                fid = int(ap_f)
                index[fid]["face_id"] = fid
                if qfid not in index[fid]["qif_face_ids"]:
                    index[fid]["qif_face_ids"].append(qfid)

    for feat in mbd.get("machining_features", []):
        mf_id = feat.get("feature_id")
        for fid in feat.get("face_ids", []):
            fid_i = int(fid)
            index[fid_i]["face_id"] = fid_i
            if mf_id and mf_id not in index[fid_i]["feature_ids"]:
                index[fid_i]["feature_ids"].append(mf_id)
            for qc in feat.get("qif_characteristic_ids", []):
                if qc not in index[fid_i]["qif_characteristic_ids"]:
                    index[fid_i]["qif_characteristic_ids"].append(qc)
            for dl in feat.get("datum_labels", []):
                if dl not in index[fid_i]["datum_labels"]:
                    index[fid_i]["datum_labels"].append(dl)

    for pmi in mbd.get("pmi_annotations", []):
        pid = pmi.get("pmi_id")
        for fid in pmi.get("target_face_ids", []):
            fid_i = int(fid)
            index[fid_i]["face_id"] = fid_i
            if pid and pid not in index[fid_i]["pmi_ids"]:
                index[fid_i]["pmi_ids"].append(pid)

    for ddef in mbd.get("datum_definitions", []):
        lbl = ddef.get("label")
        for fid in ddef.get("face_ids", []):
            fid_i = int(fid)
            index[fid_i]["face_id"] = fid_i
            if lbl and lbl not in index[fid_i]["datum_labels"]:
                index[fid_i]["datum_labels"].append(lbl)

    for op in capp.get("operations", []):
        op_no = op.get("operation_no")
        for fid in op.get("face_ids", []):
            fid_i = int(fid)
            index[fid_i]["face_id"] = fid_i
            if op_no is not None and op_no not in index[fid_i]["operation_nos"]:
                index[fid_i]["operation_nos"].append(op_no)

    return {str(k): v for k, v in sorted(index.items())}


def result_payload(folder: Path, identifier: str, archived: bool) -> dict:
    load = lambda name: read_json(folder / name, {})
    manifest, capp = load("run_manifest.json"), load("capp_plan.json")
    vm, error = load("virtual_metrology.json"), load("manufacturing_error_program.json")
    crosswalk, skin = load("ap242_qif_crosswalk.json"), load("skin_model_shape.json")
    conflicts = load("ap242_qif_semantic_conflicts.json")
    mbd = load("unified_semantic_evidence.json")
    hitl_audit = load("hitl_revision_audit.json")

    operations = []
    for op in capp.get("operations", []):
        operations.append({
            "no": op["operation_no"],
            "setup": op["setup_id"],
            "feature": op["feature_id"],
            "process": op["process_id"],
            "name": display_name(op["operation"]),
            "faces": op["face_ids"],
            "machine": display_name((op.get("machine") or {}).get("name", "Unspecified")),
            "machine_id": (op.get("machine") or {}).get("id"),
            "tool": display_name((op.get("tool") or {}).get("name", ""), (op.get("tool") or {}).get("id", "Unspecified")),
            "tool_id": (op.get("tool") or {}).get("id"),
            "parameters": {
                key: display_name(value) if isinstance(value, str) else value
                for key, value in op.get("parameter_window", {}).items()
            },
            "requirements": [item["pmi_id"] for item in op.get("pmi_to_guarantee", [])],
            "status": op.get("verification_status"),
            "predecessors": op.get("predecessor_operations", []),
            "step_entities": op.get("step_entity_ids", []),
            "machine_record": op.get("machine", {}),
            "tool_record": {
                **(op.get("tool") or {}),
                "selection_fields": [
                    display_name(str(value))
                    for value in (op.get("tool") or {}).get("selection_fields", [])
                ],
            },
            "parameter_source": op.get("parameter_source"),
            "purpose": display_name(
                (op.get("capability") or {}).get("purpose")
                or (op.get("capability") or {}).get("quality")
                or "Apply the specified operation to its assigned feature and requirements.",
                "Apply the specified operation to its assigned feature and requirements.",
            ),
            "surface_risk": display_name(
                (op.get("capability") or {}).get("surface_risk")
                or "Unspecified; requires a process risk assessment.",
                "Process risk details are retained in the source operation evidence.",
            ),
            "inspection": display_name(
                op.get("inspection")
                or "Unspecified; requires an engineer-approved inspection plan.",
                "Inspect the referenced characteristics using an engineer-approved plan.",
            ),
            "requirement_records": op.get("pmi_to_guarantee", []),
            "traceability": op.get("traceability", {}),
        })

    available = [
        name
        for name in (
            "ap242_mbd_pmi.glb",
            "qif_mbd_model.glb",
            "unified_semantic_mesh.glb",
            "aagnet_features.glb",
            "qif_face_partition_mesh.glb",
            "pmi_datum_mapped_mesh.glb",
            "skin_model_shape_paper.glb",
            "skin_model_shape.glb",
            "sms_deviation_heatmap.png",
            "skin_surface_topography.png",
            "integrated_research_package.zip",
            "unified_evidence_graph.json",
            "manufacturing_error_program.json",
            "sms_physical_surface.npz",
            "run_manifest.json",
            "capp_plan.json",
            "virtual_metrology.json",
            "ap242_qif_semantic_conflicts.json",
            "sms_tolerance_closure.json",
            "hitl_revision_audit.json",
        )
        if (folder / name).is_file()
    ]
    narrative = ""
    if not archived and (folder / "llm_capp_reasoning.md").is_file():
        narrative = (folder / "llm_capp_reasoning.md").read_text(encoding="utf-8")
    graph = load("unified_evidence_graph.json")
    if not graph:
        from tolrag.contracts import unified_evidence_graph
        graph = unified_evidence_graph(mbd, capp)
    kinds = dict(Counter(node.get("kind", "unspecified") for node in graph.get("nodes", [])))
    figures = [
        name
        for name in (
            "case_evidence.png",
            "case_evidence.pdf",
            "case_evidence.svg",
            "association_cost_heatmap.png",
            "mapped_mesh_result.png",
        )
        if (folder / "figures" / name).is_file()
    ]
    return {
        "id": identifier,
        "archived": archived,
        "case_id": manifest.get("case_id", folder.name),
        "parent_study_id": manifest.get("parent_study_id"),
        "origin": manifest.get("origin"),
        "input_mode": manifest.get("input_mode"),
        "operations": operations,
        "economics": estimate_plan_economics(capp),
        "capp_audit": (capp.get("constraint_audit") or {}).get("status"),
        "constraint_audit_detail": capp.get("constraint_audit") or manifest.get("constraint_audit") or {},
        "llm_execution": manifest.get("llm_execution", {}),
        "narrative": narrative,
        "identity": crosswalk.get("identity_audit", {}),
        "association": crosswalk.get("association", {}),
        "conflicts": conflicts,
        "metrology": vm,
        "error_model": error,
        "skin_summary": skin.get("summary", {}),
        "closure": load("sms_tolerance_closure.json"),
        "hitl_audit": hitl_audit or None,
        "stage_trace": manifest.get("stage_trace", []),
        "face_evidence_index": _build_face_evidence_index(mbd, capp, crosswalk),
        "assets": available,
        "mapping": {
            key: value
            for key, value in mapping_assets(folder, identifier).items()
            if key not in {"lookup", "records"}
        },
        "surface_review": surface_summary(folder, identifier),
        "evidence_graph": graph,
        "evidence_counts": kinds,
        "figures": figures,
        "setups": capp.get("setups", []),
        "material": display_name(capp.get("material", "Unspecified")),
        "boundary": "Predictive SMS and virtual metrology are numerical research estimates. Unassessed features remain unresolved.",
        "archive_notice": (
            "Immutable historical evidence. Controlled English labels are a display adaptation; original files and results are unchanged."
            if archived
            else ""
        ),
    }
