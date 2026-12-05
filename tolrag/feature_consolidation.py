from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any

from .config import FEATURE_CONSOLIDATION_AFFINITY
from .schemas import FaceDescriptor


SURFACE_FEATURE_TYPES = {
    "plane": "planar_face",
    "cylinder": "cylindrical_surface",
    "cone": "conical_surface",
    "sphere": "spherical_surface",
    "torus": "toroidal_surface",
}

HOLE_TYPES = {"through_hole", "blind_hole"}
POCKET_TYPES = {
    "triangular_pocket",
    "rectangular_pocket",
    "6sides_pocket",
    "circular_end_pocket",
}
SLOT_TYPES = {
    "triangular_through_slot",
    "rectangular_through_slot",
    "circular_through_slot",
    "rectangular_blind_slot",
    "v_circular_end_blind_slot",
    "h_circular_end_blind_slot",
}
STEP_TYPES = {
    "rectangular_through_step",
    "2sides_through_step",
    "slanted_through_step",
    "triangular_blind_step",
    "circular_blind_step",
    "rectangular_blind_step",
}
PASSAGE_TYPES = {"triangular_passage", "rectangular_passage", "6sides_passage"}
SURFACE_TYPES = set(SURFACE_FEATURE_TYPES.values()) | {"semantic_surface"}


class _UnionFind:
    def __init__(self, values: list[str]) -> None:
        self.parent = {value: value for value in values}

    def find(self, value: str) -> str:
        root = value
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[value] != value:
            parent = self.parent[value]
            self.parent[value] = root
            value = parent
        return root

    def union(self, left: str, right: str) -> None:
        left_root = self.find(left)
        right_root = self.find(right)
        if left_root != right_root:
            self.parent[right_root] = left_root


def _family(feature_type: str) -> str:
    if feature_type in HOLE_TYPES:
        return "hole"
    if feature_type in POCKET_TYPES | SLOT_TYPES | STEP_TYPES | PASSAGE_TYPES:
        return "prismatic_recess"
    if feature_type in {"chamfer", "round", "Oring"}:
        return "edge_or_groove"
    if feature_type in SURFACE_TYPES:
        return "semantic_surface"
    return feature_type or "unknown"


def _merge_compatible(left: dict[str, Any], right: dict[str, Any]) -> bool:
    left_type = str(left.get("feature_type", ""))
    right_type = str(right.get("feature_type", ""))
    if left_type == right_type:
        return True
    left_family = _family(left_type)
    right_family = _family(right_type)
    return left_family == right_family == "prismatic_recess"


def _normal_key(parameters: dict[str, Any]) -> tuple[float, float, float] | None:
    normal = parameters.get("normal")
    if not isinstance(normal, list) or len(normal) != 3:
        return None
    # Opposite normals represent the same plane-axis family for this test.
    values = [round(abs(float(value)), 5) for value in normal]
    return tuple(values)


def _connected(face_ids: list[int], edges: list[list[int]]) -> bool:
    if len(face_ids) <= 1:
        return True
    allowed = set(face_ids)
    adjacency: dict[int, set[int]] = defaultdict(set)
    for source, target in edges:
        source = int(source)
        target = int(target)
        if source in allowed and target in allowed:
            adjacency[source].add(target)
            adjacency[target].add(source)
    visited = {face_ids[0]}
    frontier = [face_ids[0]]
    while frontier:
        current = frontier.pop()
        new = adjacency[current] - visited
        visited.update(new)
        frontier.extend(new)
    return visited == allowed


def _validate_geometry(
    feature_type: str,
    face_ids: list[int],
    bottom_face_ids: list[int],
    by_face: dict[int, FaceDescriptor],
    edges: list[list[int]],
) -> dict[str, Any]:
    descriptors = [by_face[face_id] for face_id in face_ids if face_id in by_face]
    surfaces = Counter(item.surface_type for item in descriptors)
    plane_axes = {
        key
        for item in descriptors
        if item.surface_type == "plane"
        for key in [_normal_key(item.surface_parameters)]
        if key is not None
    }
    topology_connected = _connected(face_ids, edges)
    checks: list[dict[str, Any]] = []

    def check(check_id: str, passed: bool, detail: str, hard: bool = True) -> None:
        checks.append(
            {
                "check_id": check_id,
                "passed": bool(passed),
                "hard_gate": hard,
                "detail": detail,
            }
        )

    check(
        "BREP_FACE_EXISTS",
        len(descriptors) == len(face_ids) and bool(face_ids),
        f"resolved={len(descriptors)}, declared={len(face_ids)}",
    )
    check(
        "TOPOLOGICAL_CONNECTIVITY",
        topology_connected,
        "组成面必须在 AAG/B-Rep 邻接图内连通",
    )

    if feature_type in HOLE_TYPES:
        check(
            "HOLE_HAS_REVOLUTION_WALL",
            bool(surfaces["cylinder"] or surfaces["cone"]),
            f"cylinder={surfaces['cylinder']}, cone={surfaces['cone']}",
        )
        if feature_type == "blind_hole":
            check(
                "BLIND_HOLE_HAS_BOTTOM_EVIDENCE",
                bool(bottom_face_ids) or bool(surfaces["plane"]),
                f"model_bottom_faces={bottom_face_ids}, plane_faces={surfaces['plane']}",
            )
    elif feature_type in POCKET_TYPES | SLOT_TYPES:
        check(
            "RECESS_HAS_FLOOR_AND_WALLS",
            len(face_ids) >= 2
            and bool(surfaces["plane"])
            and (len(plane_axes) >= 2 or bool(surfaces["cylinder"] or surfaces["cone"])),
            f"faces={len(face_ids)}, plane_axes={len(plane_axes)}, surfaces={dict(surfaces)}",
        )
    elif feature_type in STEP_TYPES:
        check(
            "STEP_HAS_NONPARALLEL_PLANES",
            len(face_ids) >= 2 and len(plane_axes) >= 2,
            f"faces={len(face_ids)}, plane_axes={len(plane_axes)}",
        )
    elif feature_type in PASSAGE_TYPES:
        check(
            "PASSAGE_HAS_MULTIPLE_BOUNDARY_FACES",
            len(face_ids) >= 2,
            f"faces={len(face_ids)}",
        )
    elif feature_type == "round":
        check(
            "ROUND_HAS_CURVED_SURFACE",
            bool(surfaces["cylinder"] or surfaces["torus"] or surfaces["bspline"]),
            f"surfaces={dict(surfaces)}",
        )
    elif feature_type == "Oring":
        check(
            "ORING_HAS_ROTATIONAL_SURFACE",
            bool(surfaces["torus"] or surfaces["cylinder"]),
            f"surfaces={dict(surfaces)}",
        )
    elif feature_type == "chamfer":
        check(
            "CHAMFER_SURFACE_PLAUSIBLE",
            bool(surfaces["cone"] or surfaces["plane"]),
            f"surfaces={dict(surfaces)}",
        )
    elif feature_type == "planar_face":
        check("PLANAR_FACE", surfaces["plane"] == len(face_ids), f"surfaces={dict(surfaces)}")
    elif feature_type == "cylindrical_surface":
        check("CYLINDRICAL_FACE", surfaces["cylinder"] == len(face_ids), f"surfaces={dict(surfaces)}")
    elif feature_type == "conical_surface":
        check("CONICAL_FACE", surfaces["cone"] == len(face_ids), f"surfaces={dict(surfaces)}")
    elif feature_type == "spherical_surface":
        check("SPHERICAL_FACE", surfaces["sphere"] == len(face_ids), f"surfaces={dict(surfaces)}")
    elif feature_type == "toroidal_surface":
        check("TOROIDAL_FACE", surfaces["torus"] == len(face_ids), f"surfaces={dict(surfaces)}")
    elif feature_type == "semantic_surface":
        check("SEMANTIC_TARGET_FACE", bool(face_ids), f"faces={face_ids}")
    else:
        check("SUPPORTED_MANUFACTURING_CLASS", False, f"unsupported={feature_type}")

    failed = [item for item in checks if item["hard_gate"] and not item["passed"]]
    return {
        "status": "accepted" if not failed else "review",
        "checks": checks,
        "failed_hard_gates": [item["check_id"] for item in failed],
        "surface_inventory": dict(sorted(surfaces.items())),
        "plane_axis_family_count": len(plane_axes),
        "topology_connected": topology_connected,
    }


def _face_roles(
    feature_type: str,
    face_ids: list[int],
    bottom_face_ids: list[int],
    by_face: dict[int, FaceDescriptor],
) -> dict[str, Any]:
    bottom = sorted(set(bottom_face_ids) & set(face_ids))
    if feature_type in HOLE_TYPES:
        walls = [
            face_id
            for face_id in face_ids
            if by_face.get(face_id) and by_face[face_id].surface_type in {"cylinder", "cone"}
        ]
    elif feature_type in POCKET_TYPES | SLOT_TYPES | STEP_TYPES | PASSAGE_TYPES:
        walls = [face_id for face_id in face_ids if face_id not in bottom]
    else:
        walls = []
    candidate_floor = []
    if feature_type in POCKET_TYPES | SLOT_TYPES | STEP_TYPES and not bottom:
        planes = [by_face[face_id] for face_id in face_ids if by_face.get(face_id) and by_face[face_id].surface_type == "plane"]
        if planes:
            candidate_floor = [max(planes, key=lambda item: item.area_mm2).face_id]
    controlled = face_ids if feature_type in SURFACE_TYPES else []
    assigned = set(bottom) | set(walls) | set(controlled)
    return {
        "bottom_faces": bottom,
        "wall_faces": sorted(walls),
        "controlled_surface_faces": sorted(controlled),
        "candidate_floor_faces": sorted(candidate_floor),
        "other_faces": sorted(set(face_ids) - assigned),
        "role_basis": (
            "AAGNet bottom head + analytic surface type; candidate_floor is a clearly "
            "labelled largest-planar-face heuristic and is not treated as authoritative"
        ),
    }


def _semantic_refs(mbd: dict[str, Any], face_ids: list[int]) -> tuple[list[str], list[str]]:
    faces = set(face_ids)
    pmi_ids = [
        item["pmi_id"]
        for item in mbd.get("pmi_annotations", [])
        if faces & set(map(int, item.get("target_face_ids", [])))
    ]
    datum_labels = [
        item["label"]
        for item in mbd.get("datum_definitions", [])
        if faces & set(map(int, item.get("face_ids", [])))
    ]
    return sorted(set(pmi_ids)), sorted(set(datum_labels))


def _choose_type(fragments: list[dict[str, Any]]) -> str:
    votes: Counter[str] = Counter()
    for fragment in fragments:
        weight = max(float(fragment.get("aagnet_confidence") or 0.0), 0.01) * max(
            len(fragment.get("face_ids", [])), 1
        )
        votes[str(fragment.get("feature_type", "unknown"))] += weight
    return votes.most_common(1)[0][0]


def consolidate_manufacturing_features(
    aagnet_fragments: list[dict[str, Any]],
    descriptors: list[FaceDescriptor],
    face_bridge: dict[str, Any],
    mbd: dict[str, Any],
    aagnet: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Convert face-level AAGNet fragments into auditable whole features.

    The merge is deliberately conservative: only B-Rep-adjacent fragments in
    the same manufacturing family and with sufficient raw instance affinity are
    unioned.  Every resulting MF then passes class-specific geometry hard gates.
    AP242 target faces left without an accepted MF receive an explicit semantic
    surface fallback, so PMI remains traceable without promoting a wrong neural
    class into CAPP.
    """

    by_face = {item.face_id: item for item in descriptors}
    face_to_step = {
        int(key): int(value)
        for key, value in face_bridge.get("face_to_step_entity", {}).items()
    }
    fragments_by_id = {item["feature_id"]: item for item in aagnet_fragments}
    fragment_by_face = {
        int(face_id): item["feature_id"]
        for item in aagnet_fragments
        for face_id in item.get("face_ids", [])
    }
    union = _UnionFind(list(fragments_by_id))
    used_links: list[dict[str, Any]] = []
    for link in aagnet.get("model_evidence", {}).get("adjacent_face_affinities", []):
        faces = list(map(int, link.get("face_ids", [])))
        if len(faces) != 2 or float(link.get("affinity", 0.0)) < FEATURE_CONSOLIDATION_AFFINITY:
            continue
        left_id = fragment_by_face.get(faces[0])
        right_id = fragment_by_face.get(faces[1])
        if not left_id or not right_id or left_id == right_id:
            continue
        left = fragments_by_id[left_id]
        right = fragments_by_id[right_id]
        if left.get("instance_decoder") or right.get("instance_decoder"):
            continue
        if (
            left.get("model_quality_status") == "accepted"
            and right.get("model_quality_status") == "accepted"
            and _merge_compatible(left, right)
        ):
            union.union(left_id, right_id)
            used_links.append(
                {
                    "fragment_ids": sorted([left_id, right_id]),
                    "face_ids": faces,
                    "affinity": float(link["affinity"]),
                }
            )

    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for fragment_id, fragment in fragments_by_id.items():
        groups[union.find(fragment_id)].append(fragment)

    manufacturing_features: list[dict[str, Any]] = []
    for group in sorted(groups.values(), key=lambda rows: min(row["feature_id"] for row in rows)):
        decoder = group[0].get("instance_decoder")
        feature_type = _choose_type(group)
        face_ids = sorted(
            {int(face_id) for item in group for face_id in item.get("face_ids", [])}
        )
        bottom_face_ids = sorted(
            {int(face_id) for item in group for face_id in item.get("bottom_face_ids", [])}
        )
        validation = _validate_geometry(
            feature_type, face_ids, bottom_face_ids, by_face, aagnet.get("edges", [])
        )
        preliminary_failures = sorted(
            {
                reason
                for item in group
                if item.get("model_quality_status") != "accepted"
                for reason in item.get("model_quality_reasons", [])
            }
        )
        if preliminary_failures:
            validation["status"] = "review"
            validation["failed_hard_gates"].append("AAGNET_MODEL_QUALITY")
        pmi_ids, datum_labels = _semantic_refs(mbd, face_ids)
        confidence_values = [
            float(item["aagnet_confidence"])
            for item in group
            if item.get("aagnet_confidence") is not None
        ]
        mf_id = f"MF-{len(manufacturing_features) + 1:03d}"
        feature = {
            "feature_id": mf_id,
            "feature_type": feature_type,
            "manufacturing_family": _family(feature_type),
            "member_fragment_ids": sorted(item["feature_id"] for item in group),
            "face_ids": face_ids,
            "step_entity_ids": sorted({face_to_step[face] for face in face_ids if face in face_to_step}),
            "face_step_entity_map": {
                str(face): face_to_step[face] for face in face_ids if face in face_to_step
            },
            "face_roles": _face_roles(feature_type, face_ids, bottom_face_ids, by_face),
            "bottom_face_ids": bottom_face_ids,
            "source_classes": [
                {
                    "fragment_id": item["feature_id"],
                    "class": item["feature_type"],
                    "confidence": item.get("aagnet_confidence"),
                }
                for item in sorted(group, key=lambda row: row["feature_id"])
            ],
            "aagnet_confidence": (
                round(sum(confidence_values) / len(confidence_values), 6)
                if confidence_values
                else None
            ),
            "quality_status": validation["status"],
            "quality_reasons": preliminary_failures + validation["failed_hard_gates"],
            "planning_eligible": validation["status"] == "accepted",
            "recognition_source": decoder or "AAGNet + Manufacturing Feature Consolidator",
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
            "pmi_ids": pmi_ids,
            "datum_labels": datum_labels,
            "validation": validation,
            "provenance": {
                "method": decoder or "conservative affinity + B-Rep topology consolidation",
                "affinity_threshold": (aagnet.get("model_evidence", {}).get("decoder", {}).get("threshold")
                                       if decoder else FEATURE_CONSOLIDATION_AFFINITY),
                "face_order": face_bridge.get("face_order_contract"),
                "merge_links": [
                    link
                    for link in used_links
                    if set(link["fragment_ids"]) <= set(item["feature_id"] for item in group)
                ],
            },
        }
        if decoder:
            from New_AAGNET.roles import resolve_roles

            feature["face_roles"] = resolve_roles(feature_type, face_ids, bottom_face_ids, by_face,
                                                  feature["face_roles"])
        manufacturing_features.append(feature)
        for fragment in group:
            fragment["manufacturing_feature_id"] = mf_id
            fragment["manufacturing_validation"] = validation
            if validation["status"] != "accepted":
                fragment["quality_status"] = "review"
                fragment["quality_reasons"] = sorted(
                    set(fragment.get("quality_reasons", []))
                    | set(validation["failed_hard_gates"])
                )

    accepted_faces = {
        int(face_id)
        for feature in manufacturing_features
        if feature["quality_status"] == "accepted"
        for face_id in feature["face_ids"]
    }
    target_faces = {
        int(face_id)
        for item in mbd.get("pmi_annotations", [])
        for face_id in (item.get("target_face_ids") or [])
    } | {
        int(face_id)
        for item in mbd.get("datum_definitions", [])
        for face_id in (item.get("face_ids") or [])
    }
    semantic_fragments: list[dict[str, Any]] = []
    for face_id in sorted(target_faces - accepted_faces):
        descriptor = by_face.get(face_id)
        if descriptor is None:
            continue
        sf_id = f"SF-{face_id:03d}"
        feature_type = SURFACE_FEATURE_TYPES.get(descriptor.surface_type, "semantic_surface")
        pmi_ids, datum_labels = _semantic_refs(mbd, [face_id])
        semantic_fragment = {
            "feature_id": sf_id,
            "feature_type": feature_type,
            "face_ids": [face_id],
            "step_entity_ids": [face_to_step[face_id]] if face_id in face_to_step else [],
            "recognition_source": "AP242 semantic target surface fallback",
            "quality_status": "accepted",
            "quality_reasons": [],
            "pmi_ids": pmi_ids,
            "datum_labels": datum_labels,
            "provenance": {
                "method": "exact AP242 target Face",
                "reason": "no geometry-consistent accepted AAGNet manufacturing feature covers this Face",
            },
        }
        semantic_fragments.append(semantic_fragment)
        validation = _validate_geometry(
            feature_type, [face_id], [], by_face, aagnet.get("edges", [])
        )
        mf_id = f"MF-{len(manufacturing_features) + 1:03d}"
        manufacturing_features.append(
            {
                "feature_id": mf_id,
                "feature_type": feature_type,
                "manufacturing_family": "semantic_surface",
                "member_fragment_ids": [sf_id],
                "face_ids": [face_id],
                "step_entity_ids": semantic_fragment["step_entity_ids"],
                "face_step_entity_map": (
                    {str(face_id): face_to_step[face_id]} if face_id in face_to_step else {}
                ),
                "face_roles": _face_roles(feature_type, [face_id], [], by_face),
                "bottom_face_ids": [],
                "source_classes": [],
                "aagnet_confidence": None,
                "quality_status": validation["status"],
                "quality_reasons": validation["failed_hard_gates"],
                "planning_eligible": validation["status"] == "accepted",
                "recognition_source": "AP242 semantic target surface fallback",
                "surface_types": [descriptor.surface_type],
                "characteristic_sizes_mm": descriptor.characteristic_sizes_mm,
                "pmi_ids": pmi_ids,
                "datum_labels": datum_labels,
                "validation": validation,
                "provenance": semantic_fragment["provenance"],
            }
        )
        semantic_fragment["manufacturing_feature_id"] = mf_id

    audit = {
        "schema": "BIT-Manufacturing-Feature-Consolidation-Audit/1.0",
        "method": "B-Rep adjacency + AAGNet raw affinity + analytic geometry + AP242 PMI/Datum",
        "affinity_threshold": FEATURE_CONSOLIDATION_AFFINITY,
        "raw_aagnet_fragment_count": len(aagnet_fragments),
        "semantic_surface_fallback_count": len(semantic_fragments),
        "manufacturing_feature_count": len(manufacturing_features),
        "accepted_manufacturing_feature_count": sum(
            item["quality_status"] == "accepted" for item in manufacturing_features
        ),
        "review_manufacturing_feature_count": sum(
            item["quality_status"] != "accepted" for item in manufacturing_features
        ),
        "merged_feature_count": sum(
            len(item["member_fragment_ids"]) > 1 for item in manufacturing_features
        ),
        "merge_links_used": used_links,
        "scientific_boundary": (
            "MF 是保守的候选加工特征，不是 CAM 已验证结果；候选底面启发式不会作为"
            "权威语义。只有通过硬门控且 planning_eligible 的 MF 才能进入 CAPP。"
        ),
    }
    decoder_info = aagnet.get("model_evidence", {}).get("decoder")
    if decoder_info:
        audit["instance_decoder"] = dict(decoder_info)
    return manufacturing_features, semantic_fragments, audit
