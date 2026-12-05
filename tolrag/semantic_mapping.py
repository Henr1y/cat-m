from __future__ import annotations

from pathlib import Path
from typing import Any

from .config import AAGNET_MAX_INSTANCE_FACE_RATIO, AAGNET_MIN_CONFIDENCE
from .feature_consolidation import consolidate_manufacturing_features
from .pmi_visualization import export_interactive_pmi_glb
from .schemas import FaceDescriptor, dump_json


SURFACE_FEATURE_TYPES = {
    "plane": "planar_face",
    "cylinder": "cylindrical_surface",
    "cone": "conical_surface",
    "sphere": "spherical_surface",
    "torus": "toroidal_surface",
}

_AAGNET_PRIMITIVE_SURFACES = {"plane", "cylinder", "cone", "sphere", "torus"}


def _aagnet_surface_family(surface_type: str) -> str:
    """Match AAGNet's five primitive one-hot channels plus ``other``."""

    return surface_type if surface_type in _AAGNET_PRIMITIVE_SURFACES else "other"


def _face_step_ids(face_ids: list[int], face_to_step: dict[int, int]) -> list[int]:
    return sorted({face_to_step[face] for face in face_ids if face in face_to_step})


def _feature_records(
    aagnet: dict[str, Any],
    descriptors: list[FaceDescriptor],
    face_bridge: dict[str, Any],
    semantic_target_faces: set[int],
) -> list[dict[str, Any]]:
    face_to_step = {
        int(key): int(value)
        for key, value in face_bridge.get("face_to_step_entity", {}).items()
    }
    by_face = {item.face_id: item for item in descriptors}
    features: list[dict[str, Any]] = []
    for instance in aagnet.get("instances", []):
        face_ids = sorted({int(value) for value in instance.get("face_ids", [])})
        confidence = float(instance.get("confidence", 0.0))
        face_ratio = len(face_ids) / max(int(aagnet.get("summary", {}).get("num_faces", 0)), 1)
        quality_reasons: list[str] = []
        if confidence < AAGNET_MIN_CONFIDENCE:
            quality_reasons.append(
                f"confidence {confidence:.4f} < {AAGNET_MIN_CONFIDENCE:.2f}"
            )
        if face_ratio > AAGNET_MAX_INSTANCE_FACE_RATIO:
            quality_reasons.append(
                f"face ratio {face_ratio:.3f} > {AAGNET_MAX_INSTANCE_FACE_RATIO:.2f}"
            )
        quality_status = "accepted" if not quality_reasons else "review"
        feature_id = f"AF-{int(instance.get('instance_id', len(features))):03d}"
        features.append(
            {
                "feature_id": feature_id,
                "feature_type": instance.get("feature_type", "unknown"),
                "face_ids": face_ids,
                "step_entity_ids": _face_step_ids(face_ids, face_to_step),
                "face_step_entity_map": {
                    str(face): face_to_step[face]
                    for face in face_ids
                    if face in face_to_step
                },
                "bottom_face_ids": [int(value) for value in instance.get("bottom_face_ids", [])],
                "aagnet_confidence": confidence,
                "instance_face_ratio": round(face_ratio, 6),
                "quality_status": quality_status,
                "quality_reasons": quality_reasons,
                "model_quality_status": quality_status,
                "model_quality_reasons": list(quality_reasons),
                "instance_decoder": instance.get("instance_decoder"),
                "recognition_source": instance.get("instance_decoder") or "AAGNet",
                "surface_types": sorted(
                    {by_face[face].surface_type for face in face_ids if face in by_face}
                ),
                "characteristic_sizes_mm": sorted(
                    {
                        size
                        for face in face_ids
                        if face in by_face
                        for size in by_face[face].characteristic_sizes_mm
                    }
                ),
                "pmi_ids": [],
                "datum_labels": [],
                "provenance": {
                    "method": instance.get("instance_decoder") or "AAGNet instance segmentation",
                    "face_order": face_bridge.get("face_order_contract"),
                },
            }
        )
    return features


def _join_semantics_to_features(
    mbd: dict[str, Any], features: list[dict[str, Any]]
) -> None:
    for feature in features:
        feature["pmi_ids"] = []
        feature["datum_labels"] = []
    for annotation in mbd.get("pmi_annotations", []):
        target_faces = set(map(int, annotation.get("target_face_ids", [])))
        links: list[dict[str, Any]] = []
        for feature in features:
            shared = sorted(target_faces & set(feature.get("face_ids", [])))
            if not shared:
                continue
            links.append(
                {
                    "feature_id": feature["feature_id"],
                    "feature_type": feature["feature_type"],
                    "shared_face_ids": shared,
                    "step_entity_ids": sorted(
                        {
                            int(feature.get("face_step_entity_map", {})[str(face)])
                            for face in shared
                            if str(face) in feature.get("face_step_entity_map", {})
                        }
                    ),
                    "recognition_source": feature["recognition_source"],
                    "aagnet_confidence": feature.get("aagnet_confidence"),
                }
            )
            feature["pmi_ids"].append(annotation["pmi_id"])
        accepted_links = [
            item
            for item in links
            if next(
                feature
                for feature in features
                if feature["feature_id"] == item["feature_id"]
            ).get("quality_status")
            == "accepted"
        ]
        review_links = [item for item in links if item not in accepted_links]
        annotation["target_feature_ids"] = [
            item["feature_id"] for item in accepted_links
        ]
        annotation["target_feature_id"] = (
            accepted_links[0]["feature_id"] if len(accepted_links) == 1 else None
        )
        annotation["feature_association_evidence"] = accepted_links
        annotation["aagnet_review_candidates"] = review_links
        annotation["feature_mapping_status"] = (
            "deterministic_face_join_to_validated_manufacturing_feature"
            if accepted_links
            else "unresolved_no_validated_manufacturing_feature"
        )
        annotation["association_scientific_status"] = {
            "pmi_to_face": annotation.get("mapping_status"),
            "face_to_feature": annotation["feature_mapping_status"],
            "aagnet_is_inference": any(
                "AAGNet" in item["recognition_source"] for item in accepted_links
            ),
            "geometric_similarity_was_used": False,
            "manufacturing_feature_hard_gate_passed": bool(accepted_links),
        }

    for datum in mbd.get("datum_definitions", []):
        target_faces = set(map(int, datum.get("face_ids", [])))
        linked = [
            feature
            for feature in features
            if target_faces & set(feature.get("face_ids", []))
            and feature.get("quality_status") == "accepted"
        ]
        datum["target_feature_ids"] = [feature["feature_id"] for feature in linked]
        for feature in linked:
            feature["datum_labels"].append(datum["label"])

    for feature in features:
        feature["pmi_ids"] = sorted(set(feature["pmi_ids"]))
        feature["datum_labels"] = sorted(set(feature["datum_labels"]))


def _part_graph(
    mbd: dict[str, Any],
    aagnet_fragments: list[dict[str, Any]],
    semantic_fragments: list[dict[str, Any]],
    features: list[dict[str, Any]],
    descriptors: list[FaceDescriptor],
    face_bridge: dict[str, Any],
) -> dict[str, Any]:
    part_id = "PART-001"
    nodes: list[dict[str, Any]] = [
        {
            "id": part_id,
            "kind": "part",
            "label": mbd.get("product", {}).get("part_name", "AP242 part"),
        }
    ]
    edges: list[dict[str, Any]] = []
    face_to_step = {
        int(key): int(value)
        for key, value in face_bridge.get("face_to_step_entity", {}).items()
    }
    for descriptor in descriptors:
        face_node_id = f"FACE-{descriptor.face_id:04d}"
        nodes.append(
            {
                "id": face_node_id,
                "kind": "brep_face",
                "label": f"Face {descriptor.face_id} / {descriptor.surface_type}",
                "face_id": descriptor.face_id,
                "step_entity_id": face_to_step.get(descriptor.face_id),
                "surface_type": descriptor.surface_type,
                "surface_parameters": descriptor.surface_parameters,
            }
        )
    for fragment in aagnet_fragments + semantic_fragments:
        nodes.append(
            {
                "id": fragment["feature_id"],
                "kind": (
                    "aagnet_geometric_fragment"
                    if fragment["feature_id"].startswith("AF-")
                    else "semantic_surface_fragment"
                ),
                "label": fragment["feature_type"],
                "face_ids": fragment["face_ids"],
                "quality_status": fragment.get("quality_status"),
            }
        )
        for face_id in fragment.get("face_ids", []):
            edges.append(
                {
                    "source": fragment["feature_id"],
                    "relation": "contains_brep_face",
                    "target": f"FACE-{int(face_id):04d}",
                    "evidence": fragment["recognition_source"],
                }
            )
    for feature in features:
        nodes.append(
            {
                "id": feature["feature_id"],
                "kind": "manufacturing_feature",
                "label": feature["feature_type"],
                "face_ids": feature["face_ids"],
                "quality_status": feature.get("quality_status"),
                "planning_eligible": feature.get("planning_eligible"),
            }
        )
        edges.append(
            {
                "source": part_id,
                "relation": "has_manufacturing_feature",
                "target": feature["feature_id"],
                "evidence": feature["recognition_source"],
            }
        )
        for fragment_id in feature.get("member_fragment_ids", []):
            edges.append(
                {
                    "source": feature["feature_id"],
                    "relation": "consolidated_from",
                    "target": fragment_id,
                    "evidence": feature.get("provenance", {}),
                }
            )
    for datum in mbd.get("datum_definitions", []):
        datum_id = datum["datum_id"]
        nodes.append(
            {
                "id": datum_id,
                "kind": "datum",
                "label": datum["label"],
                "face_ids": datum["face_ids"],
            }
        )
        for feature_id in datum.get("target_feature_ids", []):
            edges.append(
                {
                    "source": datum_id,
                    "relation": "represented_by_feature",
                    "target": feature_id,
                    "evidence": "AP242 semantic target Face join",
                }
            )
    for annotation in mbd.get("pmi_annotations", []):
        nodes.append(
            {
                "id": annotation["pmi_id"],
                "kind": "pmi",
                "label": annotation["raw_text"],
                "face_ids": annotation["target_face_ids"],
            }
        )
        for feature_id in annotation.get("target_feature_ids", []):
            edges.append(
                {
                    "source": annotation["pmi_id"],
                    "relation": "constrains",
                    "target": feature_id,
                    "evidence": "AP242 semantic path + exact Face ID join",
                }
            )
        for datum in annotation.get("values", {}).get("datum_sequence", []):
            target = next(
                (
                    item["datum_id"]
                    for item in mbd.get("datum_definitions", [])
                    if item["label"] == datum.get("label")
                ),
                None,
            )
            if target:
                edges.append(
                    {
                        "source": annotation["pmi_id"],
                        "relation": "references_datum",
                        "target": target,
                        "precedence": datum.get("precedence"),
                        "evidence": "AP242 DatumSystem order",
                    }
                )
    return {
        "schema": "BIT-Product-Manufacturing-Graph/2.0",
        "nodes": nodes,
        "edges": edges,
        "statistics": {"node_count": len(nodes), "edge_count": len(edges)},
    }


def build_manufacturing_mbd(
    step_path: Path,
    parsed: dict[str, Any],
    aagnet: dict[str, Any],
    descriptors: list[FaceDescriptor],
    output_dir: Path,
) -> dict[str, Any]:
    mbd = parsed
    face_bridge = mbd["validation"]["face_bridge"]
    expected = int(face_bridge.get("face_count", 0))
    aagnet_faces = int(aagnet.get("summary", {}).get("num_faces", -1))
    if expected != len(descriptors) or expected != aagnet_faces:
        raise RuntimeError(
            "Face 顺序契约失败："
            f"OCC bridge={expected}, descriptors={len(descriptors)}, AAGNet={aagnet_faces}"
        )
    aag_surfaces = list(aagnet.get("surface_labels", []))
    comparable = min(len(aag_surfaces), len(descriptors))
    descriptor_surface_families = [
        _aagnet_surface_family(item.surface_type) for item in descriptors
    ]
    surface_matches = sum(
        aag_surfaces[index] == descriptor_surface_families[index]
        for index in range(comparable)
    )
    surface_agreement = round(surface_matches / max(comparable, 1), 6)
    if comparable != expected or surface_matches != expected:
        mismatches = [
            {
                "face_id": index,
                "occ_surface": descriptors[index].surface_type,
                "expected_aagnet_family": descriptor_surface_families[index],
                "aagnet_surface": aag_surfaces[index] if index < len(aag_surfaces) else None,
            }
            for index in range(expected)
            if index >= len(aag_surfaces)
            or aag_surfaces[index] != descriptor_surface_families[index]
        ]
        raise RuntimeError(
            "OCC/AAGNet Face 顺序的归一化曲面类型审计失败；"
            f"agreement={surface_agreement}, mismatches={mismatches[:12]}"
        )
    target_faces = {
        int(face)
        for item in mbd.get("pmi_annotations", [])
        for face in item.get("target_face_ids", [])
    } | {
        int(face)
        for item in mbd.get("datum_definitions", [])
        for face in item.get("face_ids", [])
    }
    aagnet_fragments = _feature_records(
        aagnet, descriptors, face_bridge, target_faces
    )
    features, semantic_fragments, consolidation_audit = (
        consolidate_manufacturing_features(
            aagnet_fragments,
            descriptors,
            face_bridge,
            mbd,
            aagnet,
        )
    )
    _join_semantics_to_features(mbd, features)
    graph = _part_graph(
        mbd,
        aagnet_fragments,
        semantic_fragments,
        features,
        descriptors,
        face_bridge,
    )
    visualization, annotation_view = export_interactive_pmi_glb(
        step_path,
        mbd.get("pmi_annotations", []),
        features,
        descriptors,
        output_dir / "ap242_mbd_pmi.glb",
    )
    face_to_step = {
        int(key): int(value)
        for key, value in face_bridge.get("face_to_step_entity", {}).items()
    }
    mbd["faces"] = [
        {**item.to_dict(), "step_entity_id": face_to_step.get(item.face_id)}
        for item in descriptors
    ]
    mbd["aagnet_fragments"] = aagnet_fragments
    mbd["semantic_surface_fragments"] = semantic_fragments
    mbd["manufacturing_features"] = features
    # Compatibility alias for Skin/LLM modules.  It now intentionally points to
    # validated whole MF records, never to raw AF fragments.
    mbd["machining_features"] = features
    mbd["feature_consolidation_audit"] = consolidation_audit
    mbd["product_manufacturing_graph"] = graph
    mbd["visualization_path"] = str(visualization)
    mbd["representation"] = {
        "geometry_authority": step_path.name,
        "semantic_pmi": "ap242_mbd_semantics.json",
        "visual_pmi": visualization.name,
        "annotation_views": [annotation_view],
        "profile": "AP242 semantic MBD with AF evidence and validated MF overlay",
        "native_ap242_modified": False,
        "note": (
            "原始 AP242 保持权威；GLB 将 B-Rep、经几何硬门控的 MF 特征颜色和"
            "从 AP242 语义路径提取的 PMI 引出线置于同一可旋转场景。"
        ),
    }
    linked = sum(bool(item.get("target_feature_ids")) for item in mbd["pmi_annotations"])
    mbd["statistics"].update(
        {
            "aagnet_feature_count": len(aagnet_fragments),
            "aagnet_fragment_count": len(aagnet_fragments),
            "manufacturing_feature_count": len(features),
            "accepted_manufacturing_feature_count": sum(
                item["quality_status"] == "accepted" for item in features
            ),
            "semantic_surface_feature_count": len(semantic_fragments),
            "pmi_feature_join_count": linked,
            "pmi_feature_join_coverage": round(
                linked / max(len(mbd["pmi_annotations"]), 1), 6
            ),
        }
    )
    mbd["correspondence_audit"] = {
        "face_count_contract_passed": True,
        "occ_face_count": expected,
        "aagnet_face_count": aagnet_faces,
        "face_order_surface_type_agreement": surface_agreement,
        "surface_type_comparison": (
            "per-face exact comparison after mapping OCC non-primitive surfaces "
            "(for example BSpline/Bezier) to AAGNet's documented 'other' channel"
        ),
        "step_entity_face_bridge_coverage": face_bridge.get("coverage"),
        "ap242_pmi_face_mapping_coverage": mbd["statistics"].get(
            "semantic_face_mapping_coverage"
        ),
        "pmi_feature_join_coverage": mbd["statistics"]["pmi_feature_join_coverage"],
        "manufacturing_feature_consolidation": consolidation_audit,
        "forced_geometric_similarity_matches": 0,
        "scientific_interpretation": (
            "PMI→Face 来自 AP242 语义引用；AF→Face 与 MF→AF 均保留证据；"
            "PMI 只连接通过几何/拓扑硬门控的 MF。AAGNet 类别本身仍属于模型推理结果。"
        ),
    }
    dump_json(output_dir / "product_manufacturing_graph.json", graph)
    dump_json(output_dir / "feature_consolidation_audit.json", consolidation_audit)
    dump_json(output_dir / "ap242_mbd_semantics.json", mbd)
    return mbd
