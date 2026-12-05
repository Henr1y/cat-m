"""Human-in-the-Loop (HITL) CAPP Route Editor & Live SMS Recomputation Engine (P1-23).

Allows process engineers to interactively reorder operations, change machining
processes, swap machines/tools from the catalog, and tune cutting parameters
(vc, fz, ap, ae), then recompute physical-scale SMS, virtual metrology, and
conformance rates in an isolated UUID run directory without touching archives.

Records quantitative expert modification metrics (Levenshtein edit distance,
resource swap count, parameter adjustments, and conformance delta) to support
empirical human-AI collaboration studies.
"""
from __future__ import annotations

import copy
import math
import shutil
import time
import uuid
from pathlib import Path
from typing import Any

from tolrag.config import CATALOG_ROOT, PROJECT_ROOT
from tolrag.contracts import unified_evidence_graph
from tolrag.knowledge import KnowledgeStore, load_catalog
from tolrag.manufacturing_error import build_manufacturing_error_program
from tolrag.planning import CAPPPlanner, PROCESS_KEYS
from tolrag.schemas import dump_json
from tolrag.skin import generate_skin_model
from tolrag.sms_calibration import audit_program_faces, cross_check_virtual_metrology
from tolrag.sms_reasoning import build_sms_program
from tolrag.tolerance_feedback import evaluate_tolerance_feedback
from tolrag.validation import validate_capp
from tolrag.virtual_metrology import simulate_virtual_metrology
from .jobs import atomic_json, read_json, utcnow


def _levenshtein(a: list[str], b: list[str]) -> int:
    m, n = len(a), len(b)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev, dp[0] = dp[0], i
        for j in range(1, n + 1):
            cur = dp[j]
            cost = 0 if a[i - 1] == b[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
    return dp[n]


def _parse_float(val: Any, default: float) -> float:
    if isinstance(val, (int, float)):
        return float(val)
    import re
    nums = [float(x) for x in re.findall(r"[-+]?\d+(?:\.\d+)?", str(val or ""))]
    if len(nums) >= 2:
        return 0.5 * (nums[0] + nums[1])
    return nums[0] if nums else default


def _cutting_parameter_modifier(op: dict[str, Any], machines_by_id: dict[str, dict], tools_by_id: dict[str, dict]) -> dict[str, Any]:
    """Compute bounded, physically motivated amplitude scale from edited cutting parameters & resources.

    Couples CAPP decisions to SMS amplitude:
    1. Feed-per-tooth / feed kinematic roughness scaling: Ra ~ f^2 / (8 R_e)
    2. Axial/radial depth cutting-force deflection scaling: delta_def ~ ap * ae * fz
    3. Selected machine positioning/volumetric class modifier
    """
    pwin = op.get("parameter_window") or {}
    proc = str(op.get("process_id", "finish_milling"))

    ref_fz = 0.06 if "finish" in proc or proc in {"reaming", "surface_grinding", "honing"} else 0.14
    ref_ap = 0.50 if "finish" in proc or proc in {"reaming", "surface_grinding", "honing"} else 2.50

    fz = _parse_float(pwin.get("fz_mm_per_tooth") or pwin.get("feed_mm_per_rev"), ref_fz)
    ap = _parse_float(pwin.get("depth_of_cut_mm") or pwin.get("downfeed_mm_per_pass"), ref_ap)
    vc = _parse_float(pwin.get("vc_m_per_min"), 150.0)

    feed_ratio = max(0.35, min(2.2, fz / max(ref_fz, 1e-4)))
    depth_ratio = max(0.35, min(2.2, ap / max(ref_ap, 1e-4)))
    speed_damp = 0.96 if vc >= 180.0 else (1.05 if vc < 70.0 else 1.0)

    m_id = str((op.get("machine") or {}).get("id") or "")
    machine_mod = 0.86 if ("5axis" in m_id or "grinder" in m_id or "jig" in m_id or "precision" in m_id) else 1.0

    t_id = str((op.get("tool") or {}).get("id") or "")
    tool_mod = 0.88 if ("carbide_finish" in t_id or "reamer" in t_id or "hone" in t_id or "wheel" in t_id) else 1.0

    # Combined bounded modifier in [0.45, 1.85]
    combined = float(
        max(0.45, min(1.85, (0.45 * (feed_ratio ** 0.85) + 0.35 * (depth_ratio ** 0.55) + 0.20 * speed_damp) * machine_mod * tool_mod))
    )
    return {
        "combined_amplitude_modifier": round(combined, 4),
        "feed_ratio": round(feed_ratio, 4),
        "depth_ratio": round(depth_ratio, 4),
        "machine_modifier": round(machine_mod, 4),
        "tool_modifier": round(tool_mod, 4),
        "basis": "CAPP-to-SMS coupled kinematic feed-mark and cutting-depth compliance surrogate",
    }


def estimate_plan_economics(capp: dict[str, Any]) -> dict[str, Any]:
    """Estimate relative machining time, setup overhead, and cost index for plan comparison."""
    ops = capp.get("operations", [])
    setups = {str(o.get("setup_id", "SETUP-10")) for o in ops}
    tools = {str((o.get("tool") or {}).get("id", "")) for o in ops if (o.get("tool") or {}).get("id")}

    process_minutes = {
        "spot_drilling": 1.2,
        "drilling": 2.4,
        "reaming": 2.8,
        "honing": 5.5,
        "rough_milling": 4.2,
        "finish_milling": 3.8,
        "groove_milling": 3.5,
        "chamfer_milling": 1.8,
        "surface_grinding": 6.5,
    }
    hourly_rates_usd = {
        "surface_grinding": 115.0,
        "honing": 110.0,
        "reaming": 92.0,
        "finish_milling": 95.0,
        "rough_milling": 85.0,
    }
    machining_min = 0.0
    cost_usd = 0.0
    for op in ops:
        proc = str(op.get("process_id", "finish_milling"))
        pwin = op.get("parameter_window") or {}
        fz = _parse_float(pwin.get("fz_mm_per_tooth") or pwin.get("feed_mm_per_rev"), 0.08)
        speed_factor = max(0.6, min(1.6, 0.08 / max(fz, 0.02)))
        dur = process_minutes.get(proc, 3.0) * speed_factor
        machining_min += dur
        rate = hourly_rates_usd.get(proc, 88.0)
        cost_usd += (dur / 60.0) * rate

    setup_min = len(setups) * 12.0 + max(0, len(tools) - 1) * 1.5
    total_min = machining_min + setup_min
    total_cost = cost_usd + (setup_min / 60.0) * 75.0
    return {
        "operation_count": len(ops),
        "setup_count": len(setups),
        "unique_tool_count": len(tools),
        "estimated_machining_minutes": round(machining_min, 2),
        "estimated_total_cycle_minutes": round(total_min, 2),
        "estimated_batch_unit_cost_usd": round(total_cost, 2),
    }


def recompute_hitl_revision(
    source_folder: Path,
    source_identifier: str,
    runs_root: Path,
    payload: dict[str, Any],
) -> dict[str, Any]:
    """Compile an engineer's edited CAPP operations and recompute SMS + Virtual Metrology."""
    t0 = time.perf_counter()
    orig_capp = read_json(source_folder / "capp_plan.json", {})
    orig_manifest = read_json(source_folder / "run_manifest.json", {})
    orig_vm = read_json(source_folder / "virtual_metrology.json", {})
    orig_skin = read_json(source_folder / "skin_model_shape.json", {})
    mbd = read_json(source_folder / "unified_semantic_evidence.json", {})
    if not mbd or not orig_capp:
        raise ValueError("Source study lacks unified_semantic_evidence.json or capp_plan.json")

    machines = {m["id"]: m for m in load_catalog("machines.json")}
    tools = {t["id"]: t for t in load_catalog("tools.json")}
    processes = {p["id"]: p for p in load_catalog("process_capabilities.json")}
    orig_ops_by_no = {int(o["operation_no"]): o for o in orig_capp.get("operations", [])}

    edited_rows = payload.get("operations")
    if not isinstance(edited_rows, list) or not edited_rows:
        raise ValueError("operations must be a non-empty list of edited CAPP operation records")

    # Build updated CAPP plan preserving face/PMI traceability
    new_ops: list[dict[str, Any]] = []
    reordered_cnt = 0
    process_changed_cnt = 0
    machine_changed_cnt = 0
    tool_changed_cnt = 0
    param_changed_cnt = 0

    setup_10_nos: list[int] = []
    last_op_by_feature: dict[str, int] = {}

    for idx, row in enumerate(edited_rows, start=1):
        orig_no = int(row.get("original_operation_no") or row.get("no") or row.get("operation_no") or (idx * 10))
        base_op = copy.deepcopy(orig_ops_by_no.get(orig_no) or orig_capp["operations"][min(idx - 1, len(orig_capp["operations"]) - 1)])
        new_no = idx * 10
        if orig_no != new_no:
            reordered_cnt += 1

        req_proc = str(row.get("process") or row.get("process_id") or base_op.get("process_id", "finish_milling"))
        req_name = str(row.get("name") or row.get("operation") or base_op.get("operation", "Finish milling"))
        if req_proc in processes and req_proc != base_op.get("process_id"):
            process_changed_cnt += 1
            base_op["process_id"] = req_proc
            base_op["operation"] = processes[req_proc].get("name", req_name)
        elif req_name in PROCESS_KEYS and PROCESS_KEYS[req_name] != base_op.get("process_id"):
            process_changed_cnt += 1
            base_op["operation"] = req_name
            base_op["process_id"] = PROCESS_KEYS[req_name]

        req_machine_id = row.get("machine_id")
        if req_machine_id and req_machine_id in machines:
            if req_machine_id != (base_op.get("machine") or {}).get("id"):
                machine_changed_cnt += 1
            base_op["machine"] = copy.deepcopy(machines[req_machine_id])

        req_tool_id = row.get("tool_id")
        if req_tool_id and req_tool_id in tools:
            if req_tool_id != (base_op.get("tool") or {}).get("id"):
                tool_changed_cnt += 1
            base_op["tool"] = copy.deepcopy(tools[req_tool_id])

        req_setup = str(row.get("setup") or row.get("setup_id") or base_op.get("setup_id", "SETUP-10"))
        base_op["setup_id"] = req_setup

        if isinstance(row.get("parameters"), dict):
            old_p = dict(base_op.get("parameter_window") or {})
            merged_p = {**old_p, **row["parameters"]}
            if merged_p != old_p:
                param_changed_cnt += 1
            base_op["parameter_window"] = merged_p
            base_op["parameter_source"] = "hitl_engineer_override_with_catalog_baseline"

        # Rebuild valid predecessor references after reordering
        fid = str(base_op.get("feature_id", ""))
        preds: list[int] = []
        if fid in last_op_by_feature:
            preds.append(last_op_by_feature[fid])
        if req_setup != "SETUP-10" and setup_10_nos:
            preds.extend(setup_10_nos)
        base_op["operation_no"] = new_no
        base_op["predecessor_operations"] = sorted(set(preds))
        if req_setup == "SETUP-10":
            setup_10_nos.append(new_no)
        if fid:
            last_op_by_feature[fid] = new_no
        new_ops.append(base_op)

    new_capp = copy.deepcopy(orig_capp)
    new_capp["operations"] = new_ops
    new_capp["planning_strategy"] = "hitl_engineer_revised"
    new_capp["engineer_note"] = str(payload.get("engineer_note") or "").strip()[:2000]
    audit = validate_capp(mbd, new_capp)
    new_capp["constraint_audit"] = audit

    # Create isolated UUID run directory under outputs/runs/
    new_id = uuid.uuid4().hex
    job_dir = runs_root / new_id
    res_dir = job_dir / "result"
    res_dir.mkdir(parents=True, exist_ok=True)

    # Copy read-only upstream geometry/crosswalk carriers so 3D mapping, calculation & surface views all work
    for fname in (
        "source_ap242.stp",
        "source_ap242.step",
        "source_qif.qif",
        "ap242_qif_crosswalk.json",
        "ap242_qif_semantic_conflicts.json",
        "unified_semantic_evidence.json",
        "solver_semantic_mesh.npz",
        "pmi_to_solver_mesh.csv",
        "solver_mesh_mapping_summary.json",
        "capp_candidates.json",
        "feature_evidence_cards.json",
    ):
        src_f = source_folder / fname
        if src_f.is_file():
            shutil.copy2(src_f, res_dir / fname)

    step_file = next(
        (res_dir / n for n in ("source_ap242.stp", "source_ap242.step") if (res_dir / n).is_file()),
        None,
    )
    if step_file is None:
        # Fallback to benchmark AP242 for archived cases if source_ap242 was named differently
        cid = orig_manifest.get("case_id", "")
        cat = read_json(PROJECT_ROOT / "data/benchmark/cases.json", {})
        match_c = next((c for c in cat.get("cases", []) if c["case_id"] == cid), None)
        if match_c:
            src_stp = PROJECT_ROOT / "data/benchmark" / match_c["ap242"]
            step_file = res_dir / ("source_ap242" + src_stp.suffix.lower())
            shutil.copy2(src_stp, step_file)
        else:
            syn_stp = PROJECT_ROOT / "data/benchmark/synthetic_mbd" / f"{cid.lower()}_ap242.stp"
            if syn_stp.is_file():
                step_file = res_dir / "source_ap242.stp"
                shutil.copy2(syn_stp, step_file)
    if step_file is None or not step_file.is_file():
        raise FileNotFoundError("Could not locate nominal AP242 STEP file for SMS recomputation")

    # Build SMS program and apply CAPP-to-SMS cutting/resource modifiers!
    knowledge = KnowledgeStore()
    from tolrag.llm import LLMService
    sms_program = build_sms_program(mbd, new_capp, LLMService(knowledge, provider=None), use_llm=False)

    op_modifiers = {
        int(op["operation_no"]): _cutting_parameter_modifier(op, machines, tools)
        for op in new_ops
    }
    for face_entry in sms_program.get("faces", []):
        op_nos = face_entry.get("operation_nos") or []
        if op_nos:
            last_no = int(op_nos[-1])
            mod_info = op_modifiers.get(last_no)
            if mod_info:
                factor = float(mod_info["combined_amplitude_modifier"])
                face_entry["amplitude_mm"] = round(float(face_entry.get("amplitude_mm", 0.0)) * factor, 8)
                face_entry["hitl_parameter_coupling"] = mod_info
                for om in face_entry.get("operation_models", []):
                    if int(om.get("operation_no", -1)) == last_no:
                        om["amplitude_mm"] = round(float(om.get("amplitude_mm", 0.0)) * factor, 8)
                        om["hitl_parameter_coupling"] = mod_info
    sms_program["calibration_audit"] = audit_program_faces(sms_program.get("faces", []))

    mfg_error = build_manufacturing_error_program(mbd, new_capp, sms_program, model_mode="final_surface")
    dump_json(res_dir / "capp_plan.json", new_capp)
    dump_json(res_dir / "sms_program.json", sms_program)
    dump_json(res_dir / "manufacturing_error_program.json", mfg_error)
    dump_json(res_dir / "unified_evidence_graph.json", unified_evidence_graph(mbd, new_capp, sms_program))

    include_stock_prior = bool(payload.get("include_stock_prior", False))
    skin = generate_skin_model(
        step_file,
        mbd,
        new_capp,
        res_dir,
        sms_program=sms_program,
        include_stock_prior=include_stock_prior,
    )
    vm = simulate_virtual_metrology(mbd, skin, res_dir)
    selfcheck = cross_check_virtual_metrology(sms_program, vm)
    dump_json(res_dir / "sms_selfconsistency.json", selfcheck)
    vm["sms_selfconsistency"] = {k: v for k, v in selfcheck.items() if k != "checks"}
    dump_json(res_dir / "virtual_metrology.json", vm)
    feedback = evaluate_tolerance_feedback(mbd, skin, res_dir, virtual_metrology=vm)

    # Compute expert modification & impact metrics
    orig_seq = [f"{o.get('feature_id')}:{o.get('process_id')}" for o in orig_capp.get("operations", [])]
    new_seq = [f"{o.get('feature_id')}:{o.get('process_id')}" for o in new_ops]
    edit_dist = _levenshtein(orig_seq, new_seq)

    orig_conf = float((orig_vm.get("summary") or {}).get("min_conformance_rate") or 0.0)
    new_conf = float((vm.get("summary") or {}).get("min_conformance_rate") or 0.0)
    orig_rms_um = float((orig_skin.get("summary") or {}).get("rms_deviation_mm") or 0.0) * 1000.0
    new_rms_um = float((skin.get("summary") or {}).get("rms_deviation_mm") or 0.0) * 1000.0

    econ_before = estimate_plan_economics(orig_capp)
    econ_after = estimate_plan_economics(new_capp)

    elapsed = round(time.perf_counter() - t0, 3)
    hitl_audit = {
        "schema": "CAT-M-HITL-Revision-Audit/1.0",
        "revision_run_id": new_id,
        "parent_study_id": source_identifier,
        "case_id": orig_manifest.get("case_id", "HITL"),
        "engineer_note": new_capp["engineer_note"],
        "recompute_seconds": elapsed,
        "expert_edit_metrics": {
            "sequence_levenshtein_distance": edit_dist,
            "normalized_edit_distance": round(edit_dist / max(len(orig_seq), len(new_seq), 1), 4),
            "reordered_operations": reordered_cnt,
            "process_changes": process_changed_cnt,
            "machine_swaps": machine_changed_cnt,
            "tool_swaps": tool_changed_cnt,
            "parameter_adjustments": param_changed_cnt,
            "total_modifications": reordered_cnt + process_changed_cnt + machine_changed_cnt + tool_changed_cnt + param_changed_cnt,
        },
        "impact_delta": {
            "constraint_audit_before": (orig_capp.get("constraint_audit") or {}).get("status"),
            "constraint_audit_after": audit.get("status"),
            "min_conformance_before": round(orig_conf, 4),
            "min_conformance_after": round(new_conf, 4),
            "min_conformance_delta": round(new_conf - orig_conf, 4),
            "rms_deviation_before_um": round(orig_rms_um, 3),
            "rms_deviation_after_um": round(new_rms_um, 3),
            "rms_deviation_delta_um": round(new_rms_um - orig_rms_um, 3),
            "economics_before": econ_before,
            "economics_after": econ_after,
            "cost_delta_usd": round(econ_after["estimated_batch_unit_cost_usd"] - econ_before["estimated_batch_unit_cost_usd"], 2),
        },
    }
    dump_json(res_dir / "hitl_revision_audit.json", hitl_audit)

    # Build updated stage trace & manifest
    stage_trace = copy.deepcopy(orig_manifest.get("stage_trace") or [])
    stage_trace.append({
        "stage": len(stage_trace) + 1,
        "name": "Human-in-the-loop CAPP revision, constraint audit & live SMS/metrology recomputation",
        "status": "completed",
        "seconds": elapsed,
    })
    new_manifest = copy.deepcopy(orig_manifest)
    new_manifest.update({
        "job_id": new_id,
        "parent_study_id": source_identifier,
        "origin": "hitl_engineer_revision",
        "cat_m": {
            **(orig_manifest.get("cat_m") or {}),
            "language": "en",
            "request_mode": "hitl_revision",
        },
        "constraint_audit": audit,
        "virtual_metrology_summary": vm.get("summary", {}),
        "tolerance_feedback_summary": feedback.get("summary", {}),
        "hitl_revision_audit": hitl_audit,
        "stage_trace": stage_trace,
    })
    dump_json(res_dir / "run_manifest.json", new_manifest)

    status_record = {
        "id": new_id,
        "state": "completed",
        "progress": 1.0,
        "message": f"HITL revision recomputed in {elapsed}s (parent: {source_identifier}).",
        "created_at": utcnow(),
        "updated_at": utcnow(),
        "case_id": new_manifest.get("case_id"),
        "execution_mode": "hitl",
        "parent_id": source_identifier,
    }
    atomic_json(job_dir / "status.json", status_record)
    return {
        "new_run_id": new_id,
        "status": status_record,
        "hitl_audit": hitl_audit,
    }
