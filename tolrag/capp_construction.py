"""Tool-calling constrained CAPP construction.

The LLM no longer merely picks one of three enumerated candidates.  It
drives a bounded ReAct-style session against read-only evidence tools
(feature evidence cards, process capability catalog, datum frames, local
KG/RAG) and then submits a route composition decision.  The decision
vocabulary is whitelisted per feature and the submitted plan is compiled
by the deterministic materializer (`CAPPPlanner.compile_plan`) and audited
by `validate_capp`, so the LLM can influence route depth, finishing
extensions and machining order, but can never invent Face/PMI/resource
identities or bypass the constraint audit.

The JSON-in-text protocol works with both Chat Completions and Ark
Responses APIs and does not require native function calling.
"""

from __future__ import annotations

import json
from typing import Any

from .evidence_cards import build_evidence_cards
from .knowledge import KnowledgeStore
from .planning import CAPPPlanner, _requirements_by_feature
from .validation import validate_capp


MAX_TOOL_CALLS = 10
MAX_TURNS = 16
MAX_SUBMIT_REPAIRS = 2
MAX_MALFORMED_NUDGES = 2
TOOL_RESULT_CHAR_CAP = 9000


def _baseline_routes(candidate: dict[str, Any]) -> list[dict[str, Any]]:
    """Collapse an enumerated candidate into the decision-space representation."""

    ordered: dict[str, list[str]] = {}
    for operation in candidate.get("operations", []):
        ordered.setdefault(operation["feature_id"], []).append(operation["operation"])
    return [
        {"feature_id": feature_id, "operations": operations}
        for feature_id, operations in ordered.items()
    ]


class CAPPEvidenceToolbox:
    """Deterministic read-only tools exposed to the LLM session."""

    def __init__(
        self,
        mbd: dict[str, Any],
        planner: CAPPPlanner,
        knowledge: KnowledgeStore,
        cards: dict[str, Any],
        baseline_candidate: dict[str, Any],
    ) -> None:
        self.mbd = mbd
        self.planner = planner
        self.knowledge = knowledge
        self.cards = cards
        self.baseline_candidate = baseline_candidate
        self._grouped = _requirements_by_feature(mbd)
        self._features = {
            item["feature_id"]: item for item in planner.eligible_features(mbd)
        }
        self._cards_by_id = {
            item["feature_id"]: item for item in cards.get("feature_cards", [])
        }

    def descriptions(self) -> list[dict[str, str]]:
        return [
            {
                "tool": "get_part_summary",
                "arguments": "{}",
                "returns": "零件摘要卡：材料、PMI 统计、最严公差、基准系统、跨标准一致性状态",
            },
            {
                "tool": "list_features",
                "arguments": "{}",
                "returns": "全部可规划 MF 的紧凑列表：类型、控制公差、制造难度等级、基准角色、允许工序词汇",
            },
            {
                "tool": "get_feature_card",
                "arguments": '{"feature_id": "MF-1"}',
                "returns": "单个特征的完整证据卡：几何派生标量、全部 PMI/QIF 要求、允许工序词汇",
            },
            {
                "tool": "get_process_capability",
                "arguments": '{"process_id": "reaming"} 或 {}',
                "returns": "工艺能力目录：典型能力（IT 等级、Ra、几何误差量级）与参数研究窗口",
            },
            {
                "tool": "get_datum_frame",
                "arguments": "{}",
                "returns": "AP242 DatumSystem 序列与基准特征定义",
            },
            {
                "tool": "query_knowledge",
                "arguments": '{"query": "reaming hole IT7 tolerance"}',
                "returns": "本地 KG/RAG 检索命中（最多 5 条）",
            },
            {
                "tool": "get_baseline_routes",
                "arguments": "{}",
                "returns": "确定性 balanced 基线的路线骨架，可作为修改起点",
            },
            {
                "tool": "audit_draft_routes",
                "arguments": '{"routes": [{"feature_id": "MF-1", "operations": ["定位中心", "钻孔"]}]}',
                "returns": "对草稿路线做词汇/顺序/覆盖硬校验与约束审计的预演，不结束会话",
            },
        ]

    def call(self, tool: str, arguments: dict[str, Any]) -> dict[str, Any]:
        handler = getattr(self, f"tool_{tool}", None)
        if handler is None:
            return {
                "error": f"unknown tool: {tool}",
                "available_tools": [item["tool"] for item in self.descriptions()],
            }
        try:
            return handler(arguments or {})
        except Exception as exc:  # deterministic tools; surface the reason to the LLM
            return {"error": f"{type(exc).__name__}: {exc}"}

    def tool_get_part_summary(self, _: dict[str, Any]) -> dict[str, Any]:
        return self.cards.get("part_card", {})

    def _allowed(self, feature_id: str) -> list[str]:
        feature = self._features[feature_id]
        return self.planner.allowed_operations(
            feature, self._grouped.get(feature_id, [])
        )

    def tool_list_features(self, _: dict[str, Any]) -> dict[str, Any]:
        rows = []
        for feature_id, feature in self._features.items():
            card = self._cards_by_id.get(feature_id, {})
            rows.append(
                {
                    "feature_id": feature_id,
                    "feature_type": feature.get("feature_type"),
                    "datum_labels": feature.get("datum_labels", []),
                    "controlling_tolerance_mm": card.get("controlling_tolerance_mm"),
                    "manufacturing_severity": card.get("manufacturing_severity"),
                    "requirement_count": len(card.get("requirements", [])),
                    "allowed_operations": self._allowed(feature_id),
                }
            )
        return {"eligible_feature_count": len(rows), "features": rows}

    def tool_get_feature_card(self, arguments: dict[str, Any]) -> dict[str, Any]:
        feature_id = str(arguments.get("feature_id", ""))
        if feature_id not in self._features:
            return {
                "error": f"unknown or non-eligible feature_id: {feature_id}",
                "eligible_feature_ids": sorted(self._features),
            }
        card = dict(self._cards_by_id.get(feature_id, {"feature_id": feature_id}))
        card["allowed_operations"] = self._allowed(feature_id)
        return card

    def tool_get_process_capability(self, arguments: dict[str, Any]) -> dict[str, Any]:
        process_id = arguments.get("process_id")
        rows = []
        for key, item in self.planner.processes.items():
            if process_id and key != process_id:
                continue
            rows.append(
                {
                    "process_id": key,
                    "name": item.get("name"),
                    "typical_capability": item.get("typical_capability", {}),
                    "research_starting_window": item.get("research_starting_window", {}),
                    "source": item.get("source", ""),
                }
            )
        if process_id and not rows:
            return {
                "error": f"unknown process_id: {process_id}",
                "known_process_ids": sorted(self.planner.processes),
            }
        return {"processes": rows}

    def tool_get_datum_frame(self, _: dict[str, Any]) -> dict[str, Any]:
        return {
            "datum_reference_frames": self.mbd.get("datum_reference_frames", []),
            "datum_definitions": [
                {
                    "label": item.get("label"),
                    "face_ids": item.get("face_ids", []),
                    "target_feature_ids": item.get("target_feature_ids", []),
                }
                for item in self.mbd.get("datum_definitions", [])
            ],
        }

    def tool_query_knowledge(self, arguments: dict[str, Any]) -> dict[str, Any]:
        query = str(arguments.get("query", "")).strip()
        if not query:
            return {"error": "query must be a non-empty string"}
        hits = self.knowledge.query(query, top_k=5)
        return {"query": query, "context": self.knowledge.format_context(hits)}

    def tool_get_baseline_routes(self, _: dict[str, Any]) -> dict[str, Any]:
        return {
            "planning_strategy": self.baseline_candidate.get("planning_strategy"),
            "routes": _baseline_routes(self.baseline_candidate),
            "note": "确定性 balanced 基线；可在允许词汇内增删精加工工序或调整特征顺序",
        }

    def tool_audit_draft_routes(self, arguments: dict[str, Any]) -> dict[str, Any]:
        routes = arguments.get("routes")
        if not isinstance(routes, list):
            return {"error": "routes must be an array of {feature_id, operations}"}
        try:
            draft = self.planner.compile_plan(self.mbd, routes)
        except ValueError as exc:
            return {"hard_gate": "rejected", "errors": str(exc).split("; ")}
        audit = validate_capp(self.mbd, draft)
        return {
            "hard_gate": "passed",
            "constraint_audit_status": audit["status"],
            "checks": [
                {"check_id": c["check_id"], "status": c["status"], "message": c["message"]}
                for c in audit["checks"]
            ],
        }


def _initial_prompt(
    toolbox: CAPPEvidenceToolbox,
    cards: dict[str, Any],
    user_note: str,
    material_hint: str,
) -> str:
    contract = {
        "task": (
            "Construct a bounded CAPP route using read-only evidence tools. Decide only the allowed "
            "operation sequence for each eligible feature and the global feature order. "
            "Face, PMI, datum, resource and parameter fields are compiled deterministically. "
            "All reasoning and risk strings must be English."
        ),
        "hard_rules": [
            "Use only allowed_operations in their rough-to-finish relative order.",
            "Every eligible feature needs a non-empty route.",
            "Datum features (SETUP-10) must precede other features.",
            "Check finishing capability against tight tolerances using get_process_capability.",
            "Do not claim measured validation. Explain recommendations, evidence and risks in English.",
        ],
        "response_protocol": {
            "call_tool": '{"action": "call_tool", "tool": "<name>", "arguments": {...}}',
            "submit_plan": (
                '{"action": "submit_plan", "routes": [{"feature_id": "...", "operations": ["...", "..."]}], '
                '"reasoning": "...", "risks": ["..."], "evidence_ids": ["PMI-..", "QC-.."]}'
            ),
            "note": "Return exactly one JSON object per turn, without Markdown fences.",
        },
        "budget": {
            "max_tool_calls": MAX_TOOL_CALLS,
            "hint": "建议先 list_features 与 get_baseline_routes，再对紧公差特征查证据卡与工艺能力，提交前可 audit_draft_routes",
        },
        "user_note": user_note,
        "material_hint": material_hint,
    }
    return (
        "【CAPP 工具调用式受约束构造】\n"
        + json.dumps(contract, ensure_ascii=False)
        + "\n\n【可用工具】\n"
        + json.dumps(toolbox.descriptions(), ensure_ascii=False)
        + "\n\n【零件摘要卡】\n"
        + json.dumps(cards.get("part_card", {}), ensure_ascii=False)
    )


def _render_transcript(initial: str, events: list[dict[str, str]]) -> str:
    lines = [initial]
    for event in events:
        label = "【你此前的响应】" if event["role"] == "assistant" else "【工具返回】"
        lines.append(f"{label}\n{event['content']}")
    lines.append("【下一步】输出一个符合协议的 JSON 对象。")
    return "\n\n".join(lines)


def construct_capp_with_llm(
    llm: Any,
    planner: CAPPPlanner,
    knowledge: KnowledgeStore,
    mbd: dict[str, Any],
    candidates: list[dict[str, Any]],
    *,
    user_note: str = "",
    material_hint: str = "",
    cards: dict[str, Any] | None = None,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """Run the bounded tool-calling construction session.

    Returns ``(plan, record)``.  ``plan`` is ``None`` when construction
    failed and the caller should fall back to schema-constrained candidate
    selection.  ``record`` always carries the full auditable trace.
    """

    if cards is None:
        cards = build_evidence_cards(mbd)
    baseline = next(
        (item for item in candidates if item.get("planning_strategy") == "balanced"),
        candidates[0],
    )
    toolbox = CAPPEvidenceToolbox(mbd, planner, knowledge, cards, baseline)
    initial = _initial_prompt(toolbox, cards, user_note, material_hint)
    events: list[dict[str, str]] = []
    trace: list[dict[str, Any]] = []
    tool_calls = 0
    submit_repairs = 0
    malformed_nudges = 0

    def record(mode: str, *, used: bool, plan: dict[str, Any] | None = None, **extra: Any) -> dict[str, Any]:
        base = {
            "used": used,
            "mode": mode,
            "selected_candidate_id": plan["candidate_id"] if plan else None,
            "tool_call_count": tool_calls,
            "submit_repair_rounds": submit_repairs,
            "trace": trace,
            "evidence_cards_schema": cards.get("schema"),
            "status": llm.status,
        }
        base.update(extra)
        return base

    for turn in range(1, MAX_TURNS + 1):
        try:
            raw = llm.invoke(_render_transcript(initial, events), temperature=0.05)
        except Exception as exc:
            trace.append({"turn": turn, "kind": "llm_error", "error": f"{type(exc).__name__}: {exc}"})
            return None, record(
                "llm_construction_failed_selection_fallback",
                used=False,
                error=f"{type(exc).__name__}: {exc}",
            )
        events.append({"role": "assistant", "content": raw.strip()[:TOOL_RESULT_CHAR_CAP]})
        try:
            action = llm.extract_json(raw)
        except Exception as exc:
            malformed_nudges += 1
            trace.append({"turn": turn, "kind": "malformed", "error": str(exc)})
            if malformed_nudges > MAX_MALFORMED_NUDGES:
                return None, record(
                    "llm_construction_failed_selection_fallback",
                    used=False,
                    error="repeated malformed responses",
                )
            events.append(
                {
                    "role": "tool",
                    "content": json.dumps(
                        {"error": "响应无法解析为单个 JSON 对象，请严格按协议重试", "detail": str(exc)},
                        ensure_ascii=False,
                    ),
                }
            )
            continue

        kind = str(action.get("action", ""))
        if kind == "call_tool":
            tool = str(action.get("tool", ""))
            arguments = action.get("arguments") or {}
            tool_calls += 1
            if tool_calls > MAX_TOOL_CALLS:
                result: dict[str, Any] = {
                    "error": "工具调用预算已用尽，请基于已有证据直接 submit_plan"
                }
            else:
                result = toolbox.call(tool, arguments if isinstance(arguments, dict) else {})
            trace.append(
                {
                    "turn": turn,
                    "kind": "tool_call",
                    "tool": tool,
                    "arguments": arguments,
                    "result_preview": json.dumps(result, ensure_ascii=False)[:600],
                }
            )
            events.append(
                {
                    "role": "tool",
                    "content": json.dumps(result, ensure_ascii=False)[:TOOL_RESULT_CHAR_CAP],
                }
            )
            continue

        if kind == "submit_plan":
            routes = action.get("routes")
            try:
                if not isinstance(routes, list):
                    raise ValueError("routes must be an array of {feature_id, operations}")
                plan = planner.compile_plan(
                    mbd,
                    routes,
                    user_note=user_note,
                    material_hint=material_hint,
                )
                audit = validate_capp(mbd, plan)
                if audit["status"] == "failed":
                    failed = [c for c in audit["checks"] if c["status"] == "fail"]
                    raise ValueError(
                        "constraint audit failed: "
                        + "; ".join(f"{c['check_id']}: {c['message']}" for c in failed)
                    )
            except ValueError as exc:
                submit_repairs += 1
                trace.append({"turn": turn, "kind": "submit_rejected", "errors": str(exc)})
                if submit_repairs > MAX_SUBMIT_REPAIRS:
                    return None, record(
                        "llm_construction_failed_selection_fallback",
                        used=False,
                        error=f"submitted plan repeatedly rejected: {exc}",
                    )
                events.append(
                    {
                        "role": "tool",
                        "content": json.dumps(
                            {
                                "submit_plan": "rejected",
                                "errors": str(exc).split("; "),
                                "instruction": "修复以上问题后重新 submit_plan；词汇与顺序约束不可协商",
                            },
                            ensure_ascii=False,
                        ),
                    }
                )
                continue
            plan["constraint_audit"] = audit
            trace.append(
                {
                    "turn": turn,
                    "kind": "submit_accepted",
                    "constraint_audit_status": audit["status"],
                    "route_feature_count": len(routes),
                    "operation_count": len(plan.get("operations", [])),
                }
            )
            return plan, record(
                "llm_tool_constructed_capp",
                used=True,
                plan=plan,
                reasoning=str(action.get("reasoning", "")),
                risks=list(action.get("risks", [])),
                evidence_ids=list(action.get("evidence_ids", [])),
                constraint_audit_status=audit["status"],
            )

        trace.append({"turn": turn, "kind": "unknown_action", "action": kind})
        events.append(
            {
                "role": "tool",
                "content": json.dumps(
                    {"error": f"未知 action: {kind}", "allowed_actions": ["call_tool", "submit_plan"]},
                    ensure_ascii=False,
                ),
            }
        )

    return None, record(
        "llm_construction_failed_selection_fallback",
        used=False,
        error="turn budget exhausted without an accepted plan",
    )
