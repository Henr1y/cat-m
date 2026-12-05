from __future__ import annotations

import json
from collections import Counter, defaultdict
from typing import Any

from .knowledge import KnowledgeStore, load_catalog


FEATURE_ROUTES: dict[str, list[str]] = {
    "through_hole": ["Spot drilling", "Drilling", "Hole finishing"],
    "blind_hole": ["Spot drilling", "Blind-hole drilling", "Hole finishing"],
    "rectangular_through_slot": ["Through-slot rough milling", "Through-slot finish milling"],
    "rectangular_blind_slot": ["Slot rough milling", "Slot finish milling"],
    "triangular_through_slot": ["Through-slot rough milling", "Through-slot finish milling"],
    "circular_through_slot": ["Through-slot rough milling", "Through-slot finish milling"],
    "v_circular_end_blind_slot": ["Slot rough milling", "Slot finish milling"],
    "h_circular_end_blind_slot": ["Slot rough milling", "Slot finish milling"],
    "rectangular_pocket": ["Pocket rough milling", "Pocket finish milling"],
    "triangular_pocket": ["Pocket rough milling", "Pocket finish milling"],
    "6sides_pocket": ["Pocket rough milling", "Pocket finish milling"],
    "circular_end_pocket": ["Pocket rough milling", "Pocket finish milling"],
    "triangular_passage": ["Passage rough milling", "Passage finish milling"],
    "rectangular_passage": ["Passage rough milling", "Passage finish milling"],
    "6sides_passage": ["Passage rough milling", "Passage finish milling"],
    "rectangular_through_step": ["Step rough milling", "Step finish milling"],
    "2sides_through_step": ["Step rough milling", "Step finish milling"],
    "slanted_through_step": ["Step rough milling", "Step finish milling"],
    "triangular_blind_step": ["Step rough milling", "Step finish milling"],
    "circular_blind_step": ["Step rough milling", "Step finish milling"],
    "rectangular_blind_step": ["Step rough milling", "Step finish milling"],
    "planar_face": ["Datum/plane rough milling", "Datum/plane finish milling"],
    "chamfer": ["Chamfer milling"],
    "round": ["Fillet contour finishing"],
    "Oring": ["Groove finish milling"],
    "cylindrical_surface": ["Cylindrical surface finishing"],
    "conical_surface": ["Conical surface finishing"],
    "spherical_surface": ["Freeform surface finishing"],
    "toroidal_surface": ["Groove finish milling"],
    "semantic_surface": ["Semantic target surface finishing"],
}


PROCESS_KEYS = {
    "Spot drilling": "spot_drilling",
    "Drilling": "drilling",
    "Blind-hole drilling": "drilling",
    "Hole finishing": "reaming",
    "Precision reaming": "reaming",
    "Hole honing": "honing",
    "Through-slot rough milling": "rough_milling",
    "Through-slot finish milling": "finish_milling",
    "Slot rough milling": "rough_milling",
    "Slot finish milling": "finish_milling",
    "Pocket rough milling": "rough_milling",
    "Pocket finish milling": "finish_milling",
    "Passage rough milling": "rough_milling",
    "Passage finish milling": "finish_milling",
    "Step rough milling": "rough_milling",
    "Step finish milling": "finish_milling",
    "Datum/plane rough milling": "rough_milling",
    "Datum/plane finish milling": "finish_milling",
    "Surface grinding": "surface_grinding",
    "Chamfer milling": "chamfer_milling",
    "Fillet contour finishing": "finish_milling",
    "Groove finish milling": "groove_milling",
    "Cylindrical surface finishing": "finish_milling",
    "Conical surface finishing": "finish_milling",
    "Freeform surface finishing": "finish_milling",
    "Semantic target surface finishing": "finish_milling",
}


def _requirements_by_feature(mbd: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in mbd.get("pmi_annotations", []):
        if item.get("mapping_status") != "authoritative_ap242":
            continue
        for feature_id in item.get("target_feature_ids", []):
            grouped[str(feature_id)].append({**item, "source_standard": "AP242"})
    for item in mbd.get("qif_annotations_mapped", []):
        if item.get("cross_standard_status") != "linked":
            continue
        for feature_id in item.get("mapped_manufacturing_feature_ids", []):
            grouped[str(feature_id)].append({**item, "source_standard": "QIF"})
    return grouped


def _minimum_tolerance_mm(requirements: list[dict[str, Any]]) -> float | None:
    values: list[float] = []
    for item in requirements:
        pmi_values = item.get("values", {})
        values.extend(float(value) for value in pmi_values.get("tolerances_mm", []))
        plus_minus = pmi_values.get("plus_minus_tolerance") or {}
        lower = (plus_minus.get("lower") or {}).get("value_mm")
        upper = (plus_minus.get("upper") or {}).get("value_mm")
        if lower is not None and upper is not None:
            values.append(abs(float(upper) - float(lower)))
    positive = [value for value in values if value > 0]
    return min(positive) if positive else None


def _select_datum_frame(mbd: dict[str, Any]) -> dict[str, Any] | None:
    usage = Counter(
        datum_system_id
        for item in mbd.get("pmi_annotations", [])
        for datum_system_id in item.get("values", {}).get("datum_system_ids", [])
    )
    frames = {
        item["step_datum_system_entity_id"]: item
        for item in mbd.get("datum_reference_frames", [])
    }
    if usage:
        return frames.get(usage.most_common(1)[0][0])
    candidates = [item for item in frames.values() if item.get("sequence")]
    return max(candidates, key=lambda item: len(item["sequence"]), default=None)


def _feature_priority(feature: dict[str, Any], requirements: list[dict[str, Any]]) -> tuple[Any, ...]:
    datum_labels = feature.get("datum_labels", [])
    datum_rank = 0 if datum_labels else 1
    tolerance = _minimum_tolerance_mm(requirements)
    return (datum_rank, tolerance if tolerance is not None else 1e9, feature["feature_id"])


class CAPPPlanner:
    """Traceable deterministic baseline around which the LLM may reason."""

    def __init__(self, knowledge: KnowledgeStore) -> None:
        self.knowledge = knowledge
        self.processes = {
            item["id"]: item for item in load_catalog("process_capabilities.json")
        }
        self.machines = load_catalog("machines.json")
        self.tools = load_catalog("tools.json")
        self.fixtures = load_catalog("fixtures.json")

    def _route_for(
        self,
        feature: dict[str, Any],
        requirements: list[dict[str, Any]],
        strategy: str = "balanced",
    ) -> list[str]:
        route = list(FEATURE_ROUTES.get(feature.get("feature_type", ""), ["Semantic target surface finishing"]))
        tolerance = _minimum_tolerance_mm(requirements)
        feature_type = feature.get("feature_type", "")
        if feature_type in {"through_hole", "blind_hole"} and tolerance is not None and tolerance <= 0.01:
            route.append("Hole honing")
        if feature_type == "planar_face" and tolerance is not None and tolerance <= 0.01:
            route.append("Surface grinding")
        if strategy == "quality_first":
            if feature_type in {"through_hole", "blind_hole"} and tolerance is not None:
                if tolerance <= 0.05 and "Precision reaming" not in route:
                    route.append("Precision reaming")
                if tolerance <= 0.015 and "Hole honing" not in route:
                    route.append("Hole honing")
            if feature_type == "planar_face" and tolerance is not None and tolerance <= 0.02:
                route.append("Surface grinding")
        elif strategy == "minimum_steps" and (tolerance is None or tolerance > 0.05):
            route = route[-1:]
        return list(dict.fromkeys(route))

    def allowed_operations(
        self,
        feature: dict[str, Any],
        requirements: list[dict[str, Any]],
    ) -> list[str]:
        """Ordered operation vocabulary the LLM constructor may draw from.

        The list is the union of every strategy-reachable route for this
        feature: the base route plus tolerance-gated finishing extensions.
        Constructed plans must pick a non-empty subsequence in this order,
        so the LLM can neither invent operations nor invert rough/finish.
        """

        vocabulary = list(FEATURE_ROUTES.get(feature.get("feature_type", ""), ["Semantic target surface finishing"]))
        tolerance = _minimum_tolerance_mm(requirements)
        feature_type = feature.get("feature_type", "")
        if feature_type in {"through_hole", "blind_hole"} and tolerance is not None:
            if tolerance <= 0.05:
                vocabulary.append("Precision reaming")
            if tolerance <= 0.015:
                vocabulary.append("Hole honing")
        if feature_type == "planar_face" and tolerance is not None and tolerance <= 0.02:
            vocabulary.append("Surface grinding")
        return list(dict.fromkeys(vocabulary))

    @staticmethod
    def _select(rows: list[dict[str, Any]], process: str) -> dict[str, Any] | None:
        return next((item for item in rows if process in item.get("supported_processes", [])), None)

    def _setup_plan(self, mbd: dict[str, Any], features: list[dict[str, Any]]) -> list[dict[str, Any]]:
        frame = _select_datum_frame(mbd)
        first_fixture = next((item for item in self.fixtures if item["id"] == "precision_machine_vise"), None)
        datum_fixture = next((item for item in self.fixtures if item["id"] == "modular_3_2_1_fixture"), None)
        setups = [
            {
                "setup_id": "SETUP-10",
                "purpose": "Establish initial design datum surfaces from the blank",
                "locating_scheme": "Stable blank surfaces with provisional 3-2-1 location",
                "datum_sequence": [],
                "fixture": first_fixture or {},
                "verification": "Verify alignment, clamping deformation and first-article datum surfaces",
            }
        ]
        if frame:
            setups.append(
                {
                    "setup_id": "SETUP-20",
                    "purpose": "Machine controlled features using the AP242 datum system",
                    "locating_scheme": " → ".join(
                        f"{item['precedence']}:{item['label']} Face {item.get('face_ids', [])}"
                        for item in frame["sequence"]
                    ),
                    "step_datum_system_entity_id": frame["step_datum_system_entity_id"],
                    "datum_sequence": frame["sequence"],
                    "fixture": datum_fixture or {},
                    "verification": "Use the declared datum order for machining and CMM alignment",
                }
            )
        return setups

    @staticmethod
    def eligible_features(mbd: dict[str, Any]) -> list[dict[str, Any]]:
        return [
            item
            for item in mbd.get("machining_features", [])
            if item.get("quality_status", "accepted") == "accepted"
            and item.get("planning_eligible", True)
        ]

    def _build_operations(
        self,
        ordered_routes: list[tuple[dict[str, Any], list[str]]],
        grouped: dict[str, list[dict[str, Any]]],
        has_datum_setup: bool,
    ) -> list[dict[str, Any]]:
        operations: list[dict[str, Any]] = []
        setup_10_operations: list[int] = []
        for feature, route in ordered_routes:
            requirements = grouped.get(feature["feature_id"], [])
            setup_id = "SETUP-10" if feature.get("datum_labels") else ("SETUP-20" if has_datum_setup else "SETUP-10")
            previous_operation: int | None = None
            for operation_name in route:
                process_key = PROCESS_KEYS.get(operation_name, "finish_milling")
                process = self.processes.get(process_key, {})
                machine = self._select(self.machines, process_key)
                tool = self._select(self.tools, process_key)
                operation_no = (len(operations) + 1) * 10
                predecessors: list[int] = []
                if previous_operation is not None:
                    predecessors.append(previous_operation)
                elif setup_id == "SETUP-20":
                    predecessors.extend(setup_10_operations)
                record = {
                    "operation_no": operation_no,
                    "setup_id": setup_id,
                    "feature_id": feature["feature_id"],
                    "feature_type": feature["feature_type"],
                    "recognition_source": feature["recognition_source"],
                    "aagnet_confidence": feature.get("aagnet_confidence"),
                    "face_ids": feature["face_ids"],
                    "step_entity_ids": feature.get("step_entity_ids", []),
                    "operation": operation_name,
                    "process_id": process_key,
                    "predecessor_operations": sorted(set(predecessors)),
                    "machine": {
                        "id": machine.get("id") if machine else None,
                        "name": f"{machine['manufacturer']} {machine['model']}" if machine else "Pending verification",
                        "selection_status": "candidate_not_capacity_verified",
                    },
                    "tool": {
                        "id": tool.get("id") if tool else None,
                        "name": tool.get("name", "Pending verification") if tool else "Pending verification",
                        "selection_fields": tool.get("selection_fields", []) if tool else [],
                        "selection_status": "family_only_no_order_number",
                    },
                    "parameter_window": process.get(
                        "research_starting_window",
                        {"status": "需依据材料、刀具牌号和机床手册核定"},
                    ),
                    "parameter_source": process.get("source", ""),
                    "capability": process.get("typical_capability", {}),
                    "pmi_to_guarantee": [
                        {
                            "pmi_id": item["pmi_id"],
                            "source_standard": item.get("source_standard", "AP242"),
                            "step_pmi_entity_id": item.get("step_pmi_entity_id"),
                            "ap242_type": item.get("ap242_type")
                            or item.get("qif_characteristic_nominal_type"),
                            "raw_text": item["raw_text"],
                            "target_face_ids": item.get("target_face_ids")
                            or item.get("mapped_ap242_face_ids", []),
                            "datum_system_ids": item.get("values", {}).get("datum_system_ids", []),
                        }
                        for item in requirements
                    ],
                    "inspection": process.get(
                        "inspection",
                        "First-article/CMM inspection linked to AP242 PMI and target faces",
                    ),
                    "verification_status": "research_candidate_requires_process_engineer_approval",
                    "traceability": {
                        "ap242_step_entities": feature.get("step_entity_ids", []),
                        "ap242_pmi_ids": [
                            item["pmi_id"]
                            for item in requirements
                            if item.get("source_standard", "AP242") == "AP242"
                        ],
                        "qif_requirement_ids": [
                            item["pmi_id"]
                            for item in requirements
                            if item.get("source_standard") == "QIF"
                        ],
                        "manufacturing_feature_id": feature["feature_id"],
                        "source_fragment_ids": feature.get("member_fragment_ids", []),
                        "aagnet_fragment_ids": [
                            item
                            for item in feature.get("member_fragment_ids", [])
                            if str(item).startswith("AF-")
                        ],
                        "semantic_surface_fragment_ids": [
                            item
                            for item in feature.get("member_fragment_ids", [])
                            if str(item).startswith("SF-")
                        ],
                        "manufacturing_feature_validation": feature.get("validation", {}),
                        "face_join_is_exact": True,
                        "qif_face_ids": feature.get("qif_face_ids", []),
                        "qif_feature_ids": feature.get("qif_feature_ids", []),
                        "qif_characteristic_ids": feature.get("qif_characteristic_ids", []),
                        "semantic_mesh_region_id": feature.get("semantic_mesh_region_id"),
                    },
                }
                operations.append(record)
                previous_operation = operation_no
                if setup_id == "SETUP-10":
                    setup_10_operations.append(operation_no)
        return operations

    def _assemble_plan(
        self,
        mbd: dict[str, Any],
        setups: list[dict[str, Any]],
        operations: list[dict[str, Any]],
        user_note: str,
        material_hint: str,
        strategy: str,
    ) -> dict[str, Any]:
        material = material_hint.strip() or mbd.get("product", {}).get("material") or "Not specified in AP242"
        pmi_text = " ".join(item.get("raw_text", "") for item in mbd.get("pmi_annotations", []))
        qif_text = " ".join(
            item.get("raw_text", "") for item in mbd.get("qif_annotations_mapped", [])
        )
        query = (
            f"{material} STEP AP242 semantic PMI AAGNet "
            + " ".join(item["operation"] for item in operations)
            + " "
            + pmi_text[:1800]
            + " "
            + qif_text[:1200]
            + " CAPP setup fixture machine tool cutting parameter inspection Skin Model Shape "
            + user_note
        )
        rag_hits = self.knowledge.query(query, top_k=12)
        subgraph_seeds = sorted(
            {item.get("process_id", "") for item in operations}
            | {item.get("operation", "") for item in operations}
            | {
                str(feature.get("feature_type", ""))
                for feature in mbd.get("machining_features", [])
                if feature.get("planning_eligible")
            }
            | ({material} if material else set())
        )
        seen_contents = {hit["content"] for hit in rag_hits}
        for hit in self.knowledge.kg_subgraph([term for term in subgraph_seeds if term]):
            if hit["content"] not in seen_contents:
                rag_hits.append(hit)
                seen_contents.add(hit["content"])
        review_features = [
            item
            for item in mbd.get("machining_features", [])
            if item.get("quality_status") == "review"
        ]
        unlinked = [item for item in mbd.get("pmi_annotations", []) if not item.get("target_feature_ids")]
        plan = {
            "schema": "BIT-AP242-CAPP/2.1",
            "status": "research_plan_requires_process_engineer_approval",
            "input_authority": (
                "STEP AP242 semantic MBD (design authority) + QIF MBD quality evidence"
                if mbd.get("qif_mbd")
                else "STEP AP242 semantic MBD"
            ),
            "feature_recognition": (
                "AAGNet with GRC-ID for holes and pockets, followed by CAT-M geometry and quality checks"
                if mbd.get("feature_consolidation_audit", {}).get("instance_decoder")
                else "AAGNet AF evidence + B-Rep/affinity/PMI Manufacturing Feature "
                "Consolidator; CAPP consumes validated MF only"
            ),
            "material": material,
            "setups": setups,
            "operations": operations,
            "review_features": review_features,
            "unlinked_characteristics": unlinked,
            "rag_query": query,
            "rag_hits": rag_hits,
            "user_note": user_note,
            "planning_strategy": strategy,
            "tolerance_oriented_manufacturing": {
                "method": "AP242 PMI/Datum constraints drive setup, sequence and inspection",
                "authoritative_characteristic_count": mbd.get("statistics", {}).get("authoritative_face_mapping_count", 0),
            },
            "manufacturing_oriented_tolerancing": {
                "method": "final process class on each Face parameterizes Skin Model Shape",
                "process_classes": sorted({item["process_id"] for item in operations}),
            },
        }
        plan["markdown"] = self.to_markdown(plan)
        return plan

    def plan(
        self,
        mbd: dict[str, Any],
        user_note: str = "",
        material_hint: str = "",
        strategy: str = "balanced",
    ) -> dict[str, Any]:
        grouped = _requirements_by_feature(mbd)
        features = self.eligible_features(mbd)
        features.sort(key=lambda item: _feature_priority(item, grouped.get(item["feature_id"], [])))
        setups = self._setup_plan(mbd, features)
        ordered_routes = [
            (
                feature,
                self._route_for(
                    feature, grouped.get(feature["feature_id"], []), strategy=strategy
                ),
            )
            for feature in features
        ]
        operations = self._build_operations(ordered_routes, grouped, len(setups) > 1)
        return self._assemble_plan(mbd, setups, operations, user_note, material_hint, strategy)

    def compile_plan(
        self,
        mbd: dict[str, Any],
        route_decisions: list[dict[str, Any]],
        *,
        user_note: str = "",
        material_hint: str = "",
        decision_source: str = "llm_tool_constructed",
    ) -> dict[str, Any]:
        """Materialize an externally decided route composition deterministically.

        ``route_decisions`` carries only whitelisted decisions:
        ``[{"feature_id": ..., "operations": [operation names]}]`` in the
        intended global machining order.  Everything identity-bearing
        (faces, PMI links, machines, tools, parameter windows, setups,
        traceability) is materialized by the same deterministic machinery
        as the enumerated candidates.  Violations raise ``ValueError`` with
        every problem listed so the caller can run a bounded repair loop.
        """

        grouped = _requirements_by_feature(mbd)
        features_by_id = {item["feature_id"]: item for item in self.eligible_features(mbd)}
        errors: list[str] = []
        seen: set[str] = set()
        ordered_routes: list[tuple[dict[str, Any], list[str]]] = []
        for decision in route_decisions:
            feature_id = str(decision.get("feature_id", ""))
            operations = decision.get("operations")
            if feature_id not in features_by_id:
                errors.append(f"unknown or non-eligible feature_id: {feature_id}")
                continue
            if feature_id in seen:
                errors.append(f"duplicated feature_id: {feature_id}")
                continue
            seen.add(feature_id)
            feature = features_by_id[feature_id]
            requirements = grouped.get(feature_id, [])
            vocabulary = self.allowed_operations(feature, requirements)
            if not isinstance(operations, list) or not operations:
                errors.append(f"{feature_id}: operations must be a non-empty array")
                continue
            invalid = [str(op) for op in operations if op not in vocabulary]
            if invalid:
                errors.append(
                    f"{feature_id}: operations {invalid} are outside the allowed vocabulary {vocabulary}"
                )
                continue
            ranks = [vocabulary.index(str(op)) for op in operations]
            if ranks != sorted(ranks) or len(set(ranks)) != len(ranks):
                errors.append(
                    f"{feature_id}: operations must follow the rough-to-finish order of {vocabulary} without repeats"
                )
                continue
            ordered_routes.append((feature, [str(op) for op in operations]))
        missing = sorted(set(features_by_id) - seen)
        if missing:
            errors.append(
                "every planning-eligible manufacturing feature needs a route; missing: "
                + ", ".join(missing)
            )
        datum_positions = [
            index
            for index, (feature, _) in enumerate(ordered_routes)
            if feature.get("datum_labels")
        ]
        non_datum_positions = [
            index
            for index, (feature, _) in enumerate(ordered_routes)
            if not feature.get("datum_labels")
        ]
        if datum_positions and non_datum_positions and max(datum_positions) > min(non_datum_positions):
            errors.append(
                "datum features (SETUP-10) must be machined before non-datum features "
                "because SETUP-20 locates on those datum surfaces"
            )
        if errors:
            raise ValueError("; ".join(errors))
        setups = self._setup_plan(mbd, [feature for feature, _ in ordered_routes])
        operations = self._build_operations(ordered_routes, grouped, len(setups) > 1)
        plan = self._assemble_plan(
            mbd, setups, operations, user_note, material_hint, decision_source
        )
        plan["candidate_id"] = "CAPP-LLM"
        plan["candidate_generation"] = (
            "LLM tool-calling constrained construction compiled by the deterministic materializer"
        )
        return plan

    def plan_candidates(
        self,
        mbd: dict[str, Any],
        user_note: str = "",
        material_hint: str = "",
    ) -> list[dict[str, Any]]:
        """Enumerate bounded route candidates for schema-constrained LLM selection."""

        candidates: list[dict[str, Any]] = []
        for index, strategy in enumerate(("balanced", "quality_first", "minimum_steps"), 1):
            plan = self.plan(
                mbd,
                user_note=user_note,
                material_hint=material_hint,
                strategy=strategy,
            )
            plan["candidate_id"] = f"CAPP-C{index}"
            plan["candidate_generation"] = (
                "bounded process-route enumeration grounded in AP242/QIF feature evidence and local KG/RAG"
            )
            candidates.append(plan)
        return candidates

    @staticmethod
    def to_markdown(plan: dict[str, Any]) -> str:
        from .english import capp_markdown
        return capp_markdown(plan)
