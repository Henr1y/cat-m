from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any


def validate_capp(mbd: dict[str, Any], capp: dict[str, Any]) -> dict[str, Any]:
    """Deterministic research checks; this is not CAM or capability simulation."""

    checks: list[dict[str, Any]] = []

    def add(check_id: str, status: str, message: str, evidence: Any = None) -> None:
        checks.append(
            {
                "check_id": check_id,
                "status": status,
                "message": message,
                "evidence": evidence,
            }
        )

    audit = mbd.get("correspondence_audit", {})
    add(
        "FACE_ORDER_CONTRACT",
        "pass" if audit.get("face_count_contract_passed") else "fail",
        "OCC、AP242 bridge 与 AAGNet Face 数量及顺序契约",
        {
            "occ": audit.get("occ_face_count"),
            "aagnet": audit.get("aagnet_face_count"),
            "surface_type_agreement": audit.get("face_order_surface_type_agreement"),
        },
    )
    semantic_coverage = float(audit.get("ap242_pmi_face_mapping_coverage") or 0.0)
    add(
        "AP242_PMI_FACE_COVERAGE",
        "pass" if semantic_coverage == 1.0 else "warn",
        "AP242 语义 PMI 到 Face 的覆盖率",
        semantic_coverage,
    )
    feature_coverage = float(audit.get("pmi_feature_join_coverage") or 0.0)
    add(
        "PMI_FEATURE_JOIN_COVERAGE",
        "pass" if feature_coverage == 1.0 else "warn",
        "PMI 通过精确 Face ID 连接到已验证整体制造特征 MF 的覆盖率",
        feature_coverage,
    )

    review_features = capp.get("review_features", [])
    add(
        "MANUFACTURING_FEATURE_QUALITY_GATE",
        "warn" if review_features else "pass",
        f"{len(review_features)} 个 MF 未通过模型质量或几何/拓扑硬门控，未进入确定性路线",
        [
            {
                "feature_id": item["feature_id"],
                "feature_type": item["feature_type"],
                "reasons": item.get("quality_reasons", []),
            }
            for item in review_features
        ],
    )

    operations_by_feature: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for operation in capp.get("operations", []):
        operations_by_feature[operation["feature_id"]].append(operation)
    missing_operation: list[str] = []
    for annotation in mbd.get("pmi_annotations", []):
        if annotation.get("mapping_status") != "authoritative_ap242":
            continue
        if not any(
            feature_id in operations_by_feature
            for feature_id in annotation.get("target_feature_ids", [])
        ):
            missing_operation.append(annotation["pmi_id"])
    add(
        "PMI_OPERATION_COVERAGE",
        "pass" if not missing_operation else "fail",
        "每条权威 AP242 PMI 至少由一道候选工序覆盖",
        missing_operation,
    )

    known_operations = {item["operation_no"] for item in capp.get("operations", [])}
    invalid_predecessors = [
        {"operation": item["operation_no"], "predecessor": predecessor}
        for item in capp.get("operations", [])
        for predecessor in item.get("predecessor_operations", [])
        if predecessor not in known_operations or predecessor >= item["operation_no"]
    ]
    add(
        "OPERATION_PRECEDENCE",
        "pass" if not invalid_predecessors else "fail",
        "所有工序前置关系必须指向更早且存在的工序",
        invalid_predecessors,
    )

    resource_gaps = [
        item["operation_no"]
        for item in capp.get("operations", [])
        if not item.get("machine", {}).get("id") or not item.get("tool", {}).get("id")
    ]
    add(
        "RESOURCE_CANDIDATE_COMPLETENESS",
        "pass" if not resource_gaps else "warn",
        "机床与刀具族候选完整性；仍不代表能力已验证",
        resource_gaps,
    )

    parameter_without_source = [
        item["operation_no"]
        for item in capp.get("operations", [])
        if item.get("parameter_window") and not item.get("parameter_source")
    ]
    add(
        "PARAMETER_PROVENANCE",
        "pass" if not parameter_without_source else "warn",
        "所有切削参数窗口必须保留来源",
        parameter_without_source,
    )

    statuses = Counter(item["status"] for item in checks)
    overall = "failed" if statuses["fail"] else (
        "research_baseline_with_warnings" if statuses["warn"] else "research_baseline_passed"
    )
    return {
        "schema": "BIT-CAPP-Constraint-Audit/1.0",
        "status": overall,
        "checks": checks,
        "summary": dict(statuses),
        "scope_boundary": (
            "这里只验证语义追溯、覆盖、顺序和资源字段。刀具可达性、碰撞、夹紧变形、"
            "机床动态精度、过程能力、时间和成本仍需 CAM/CAE/试验模块。"
        ),
    }
