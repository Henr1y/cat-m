"""SOTA CAPP Paradigm & Multi-LLM Comparison Framework (P0-4).

Benchmarks six CAPP generation paradigms on identical MBD inputs:
1. `feature_heuristic_capp`: Traditional AFR-to-operation lookup without datum/tolerance severity reasoning.
2. `kg_ontology_capp`: Deterministic KG + capability-table rule planner (no LLM).
3. `llm_zeroshot_capp`: Direct zero-shot prompt LLM-CAPP without RAG or deterministic materialization.
4. `llm_cot_capp`: Chain-of-Thought (CoT) LLM-CAPP without deterministic materialization.
5. `llm_react_unmaterialized`: ReAct evidence-retrieval LLM-CAPP without hard materializer gate.
6. `cat_m_constrained_capp`: Full CAT-M bounded tool-calling + deterministic materializer + constraint audit.

Also supports multi-provider execution (`deepseek`, `ark_deepseek`, `openai`,
`qwen`, `gemini`, `local_ollama`) using any provider configured in `.env`.
"""
from __future__ import annotations

import json
import time
from typing import Any

from tolrag.capp_construction import construct_capp_with_llm
from tolrag.config import list_provider_statuses, resolve_provider
from tolrag.evidence_cards import build_evidence_cards
from tolrag.knowledge import KnowledgeStore, load_catalog
from tolrag.llm import LLMService
from tolrag.planning import CAPPPlanner, FEATURE_ROUTES, PROCESS_KEYS, _requirements_by_feature
from tolrag.validation import validate_capp


def _levenshtein(seq_a: list[str], seq_b: list[str]) -> int:
    m, n = len(seq_a), len(seq_b)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev, dp[0] = dp[0], i
        for j in range(1, n + 1):
            cur = dp[j]
            cost = 0 if seq_a[i - 1] == seq_b[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
    return dp[n]


def evaluate_capp_plan_quantitative(
    mbd: dict[str, Any],
    plan_like: dict[str, Any],
    planner: CAPPPlanner,
    reference_ops: list[str] | None = None,
) -> dict[str, Any]:
    """Compute quantitative CAPP quality metrics: coverage, violations, hallucinations, fidelity, edit distance."""
    known_machines = {m["id"] for m in load_catalog("machines.json") if m.get("id")} | {m["name"] for m in load_catalog("machines.json") if m.get("name")}
    known_tools = {t["id"] for t in load_catalog("tools.json") if t.get("id")} | {t["name"] for t in load_catalog("tools.json") if t.get("name")}
    known_features = {f["feature_id"] for f in planner.eligible_features(mbd)}
    known_pmis = {p["pmi_id"] for p in mbd.get("pmi_annotations", [])} | {
        q["pmi_id"] for q in mbd.get("qif_annotations_mapped", [])
    }
    known_processes = set(planner.processes.keys()) | set(PROCESS_KEYS.keys()) | set(PROCESS_KEYS.values())

    ops = plan_like.get("operations", [])
    total_refs = 0
    hallucinated_refs = 0
    datum_order_violations = 0
    rough_finish_violations = 0
    covered_features: set[str] = set()
    covered_pmis: set[str] = set()

    seen_non_datum = False
    datum_fids = {f["feature_id"] for f in planner.eligible_features(mbd) if f.get("datum_labels")}
    last_stage_by_feat: dict[str, int] = {}

    for op in ops:
        fid = str(op.get("feature_id", ""))
        if fid:
            total_refs += 1
            if fid in known_features:
                covered_features.add(fid)
            else:
                hallucinated_refs += 1

        if fid in datum_fids and seen_non_datum:
            datum_order_violations += 1
        elif fid and fid not in datum_fids:
            seen_non_datum = True

        proc = str(op.get("process_id") or op.get("operation") or "")
        if proc:
            total_refs += 1
            if proc not in known_processes:
                hallucinated_refs += 1

        # Rough-after-finish check per feature
        op_label = str(op.get("operation") or op.get("process_id") or "").lower()
        rank = 0 if ("spot" in op_label or "rough" in op_label or op_label == "drilling") else (
            2 if ("honing" in op_label or "grinding" in op_label or "precision" in op_label) else 1
        )
        if fid in last_stage_by_feat and rank < last_stage_by_feat[fid]:
            rough_finish_violations += 1
        if fid:
            last_stage_by_feat[fid] = max(last_stage_by_feat.get(fid, 0), rank)

        m_rec = op.get("machine")
        m_id = m_rec.get("id") if isinstance(m_rec, dict) else (str(m_rec) if m_rec else "")
        if m_id:
            total_refs += 1
            if m_id not in known_machines:
                hallucinated_refs += 1

        t_rec = op.get("tool")
        t_id = t_rec.get("id") if isinstance(t_rec, dict) else (str(t_rec) if t_rec else "")
        if t_id:
            total_refs += 1
            if t_id not in known_tools:
                hallucinated_refs += 1

        for p_item in op.get("pmi_to_guarantee", []):
            pid = p_item.get("pmi_id") if isinstance(p_item, dict) else str(p_item)
            if pid:
                total_refs += 1
                if pid in known_pmis:
                    covered_pmis.add(pid)
                else:
                    hallucinated_refs += 1

    # Also check deterministic audit if structure is compatible
    det_violations = 0
    try:
        audit = validate_capp(mbd, plan_like)
        det_violations = sum(1 for c in audit.get("checks", []) if c.get("status") == "fail")
    except Exception:
        det_violations = 2

    total_violations = datum_order_violations + rough_finish_violations + det_violations
    denom_checks = max(len(ops) + 4, 1)

    pred_seq = [PROCESS_KEYS.get(str(o.get("operation", "")), str(o.get("process_id", "unknown"))) for o in ops]
    norm_edit_dist = None
    if reference_ops:
        ref_seq = [PROCESS_KEYS.get(x, x) for x in reference_ops]
        raw_ed = _levenshtein(pred_seq, ref_seq)
        norm_edit_dist = round(raw_ed / max(len(pred_seq), len(ref_seq), 1), 4)

    auth_pmis = {
        p["pmi_id"] for p in mbd.get("pmi_annotations", [])
        if p.get("mapping_status") == "authoritative_ap242" and p.get("target_feature_ids")
    }
    pmi_cov = len(covered_pmis & auth_pmis) / max(len(auth_pmis), 1)
    feat_cov = len(covered_features) / max(len(known_features), 1)
    hallucination_rate = hallucinated_refs / max(total_refs, 1)
    evidence_fidelity = 1.0 - hallucination_rate
    violation_rate = min(1.0, total_violations / denom_checks)

    return {
        "operation_count": len(ops),
        "feature_coverage_rate": round(feat_cov, 4),
        "pmi_coverage_rate": round(pmi_cov, 4),
        "constraint_violation_rate": round(violation_rate, 4),
        "hallucination_rate": round(hallucination_rate, 4),
        "evidence_fidelity": round(evidence_fidelity, 4),
        "normalized_route_edit_distance": norm_edit_dist,
    }


def run_capp_paradigm(
    paradigm: str,
    mbd: dict[str, Any],
    planner: CAPPPlanner,
    knowledge: KnowledgeStore,
    llm: LLMService,
    candidates: list[dict[str, Any]],
    cards: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run one SOTA CAPP paradigm and return `(plan_dict, execution_meta)`."""
    t0 = time.perf_counter()

    if paradigm == "feature_heuristic_capp":
        # Naive AFR-order single-step lookup without datum sorting or tolerance finishing extension
        grouped = _requirements_by_feature(mbd)
        feats = planner.eligible_features(mbd)
        # Intentionally unsorted by datum/tolerance (raw feature ID order, single last op)
        routes = [
            {"feature_id": f["feature_id"], "operations": [FEATURE_ROUTES.get(f.get("feature_type", ""), ["Semantic target surface finishing"])[-1]]}
            for f in feats
        ]
        # Build naive operations without datum setup separation
        ops = []
        for idx, r in enumerate(routes, start=1):
            f = next(x for x in feats if x["feature_id"] == r["feature_id"])
            op_name = r["operations"][0]
            pkey = PROCESS_KEYS.get(op_name, "finish_milling")
            ops.append({
                "operation_no": idx * 10,
                "setup_id": "SETUP-10",
                "feature_id": f["feature_id"],
                "face_ids": f.get("face_ids", []),
                "operation": op_name,
                "process_id": pkey,
                "machine": planner._select(planner.machines, pkey) or {},
                "tool": planner._select(planner.tools, pkey) or {},
                "pmi_to_guarantee": [{"pmi_id": req["pmi_id"]} for req in grouped.get(f["feature_id"], [])[:1]],
                "predecessor_operations": [],
            })
        return {"operations": ops, "setups": [{"setup_id": "SETUP-10"}]}, {
            "paradigm": paradigm, "llm_used": False, "latency_s": round(time.perf_counter() - t0, 4)
        }

    if paradigm == "kg_ontology_capp":
        selected = next((c for c in candidates if c["planning_strategy"] == "balanced"), candidates[0])
        return selected, {
            "paradigm": paradigm, "llm_used": False, "latency_s": round(time.perf_counter() - t0, 4)
        }

    if paradigm in {"llm_zeroshot_capp", "llm_cot_capp", "llm_react_unmaterialized"}:
        compact_feats = [
            {
                "feature_id": f["feature_id"],
                "feature_type": f.get("feature_type"),
                "datum_labels": f.get("datum_labels", []),
                "face_ids": f.get("face_ids", []),
                "pmi_ids": f.get("pmi_ids", []),
            }
            for f in planner.eligible_features(mbd)
        ]
        if llm.provider is None:
            raise RuntimeError(f"Paradigm {paradigm} requires an active LLM provider")

        if paradigm == "llm_zeroshot_capp":
            prompt = (
                "Generate a complete CAPP process plan in English JSON for the following MBD features. "
                "Output one JSON object: {\"operations\": [{\"operation_no\": 10, \"feature_id\": \"...\", "
                "\"operation\": \"...\", \"process_id\": \"...\", \"machine\": {\"id\": \"...\"}, "
                "\"tool\": {\"id\": \"...\"}, \"pmi_to_guarantee\": [{\"pmi_id\": \"...\"}]}]}.\n\n"
                f"PART SUMMARY:\n{json.dumps(cards.get('part_card', {}))}\n"
                f"FEATURES:\n{json.dumps(compact_feats)}"
            )
        elif paradigm == "llm_cot_capp":
            prompt = (
                "Use step-by-step Chain-of-Thought reasoning in English: (1) identify datum features A/B/C "
                "and place them first, (2) determine roughing-to-finishing sequences from tightest tolerances, "
                "(3) assign process_id, machine id, tool id, and pmi_id. Return one JSON object with "
                "\"cot_reasoning\" (string) and \"operations\" (array of {\"operation_no\", \"feature_id\", "
                "\"operation\", \"process_id\", \"machine\": {\"id\"}, \"tool\": {\"id\"}, \"pmi_to_guarantee\": [{\"pmi_id\"}]}).\n\n"
                f"PART SUMMARY:\n{json.dumps(cards.get('part_card', {}))}\n"
                f"FEATURES:\n{json.dumps(compact_feats)}"
            )
        else:
            # ReAct with local KG/RAG snippet but WITHOUT CAT-M's deterministic materializer or vocabulary gate
            rag_ctx = knowledge.format_context(knowledge.query("datum precedence milling hole tolerance capability", top_k=4))
            allowed_machines = [m["id"] for m in planner.machines]
            allowed_tools = [t["id"] for t in planner.tools]
            prompt = (
                "Act as a ReAct CAPP agent with retrieved KG/RAG evidence. Reason over datum precedence, "
                "rough-to-finish ordering, and catalog IDs, then output one JSON object with \"thought\" and "
                "\"operations\" (each having operation_no, feature_id, operation, process_id, "
                "machine: {id}, tool: {id}, pmi_to_guarantee: [{pmi_id}]).\n\n"
                f"RETRIEVED KG/RAG:\n{rag_ctx}\n"
                f"CATALOG MACHINES: {json.dumps(allowed_machines)}\n"
                f"CATALOG TOOLS: {json.dumps(allowed_tools)}\n"
                f"FEATURES:\n{json.dumps(compact_feats)}"
            )

        raw = llm.invoke(prompt, temperature=0.1)
        parsed = llm.extract_json(raw)
        return parsed, {
            "paradigm": paradigm,
            "llm_used": True,
            "provider": llm.provider.name,
            "model": llm.provider.model,
            "latency_s": round(time.perf_counter() - t0, 4),
            "approx_response_chars": len(raw),
        }

    if paradigm == "cat_m_constrained_capp":
        if llm.provider is None:
            raise RuntimeError("cat_m_constrained_capp requires an active LLM provider")
        constructed, rec = construct_capp_with_llm(
            llm, planner, knowledge, mbd, candidates, cards=cards
        )
        if constructed is None:
            selected_res = llm.select_capp_candidate(candidates, mbd)
            constructed = next(c for c in candidates if c["candidate_id"] == selected_res["selected_candidate_id"])
            used_flag = bool(selected_res.get("used"))
        else:
            used_flag = True
        return constructed, {
            "paradigm": paradigm,
            "llm_used": used_flag,
            "provider": llm.provider.name,
            "model": llm.provider.model,
            "tool_calls": rec.get("tool_call_count", 0),
            "latency_s": round(time.perf_counter() - t0, 4),
        }

    raise ValueError(f"Unknown CAPP paradigm: {paradigm}")
