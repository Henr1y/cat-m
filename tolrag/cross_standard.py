from __future__ import annotations

import math
from collections import Counter, defaultdict
from itertools import permutations, product
from pathlib import Path
from typing import Any

import numpy as np
import trimesh
from scipy.optimize import linear_sum_assignment

from .input_modes import (
    AUTHORITY_CONTRACT,
    INPUT_MODE_AP242_ONLY,
    INPUT_MODE_PAIRED,
    empty_qif_mbd,
    mode_contract,
)
from .qif_geometry import load_face_meshes
from .schemas import FaceDescriptor, dump_json
from .step_geometry import mesh_step_faces, normalize_scene


STATUS_COLORS = {
    "exact": [15, 77, 146, 255],
    "semantically_equivalent": [66, 148, 158, 255],
    "partial": [232, 193, 52, 255],
    "ambiguous": [182, 67, 66, 255],
    "unmapped": [207, 206, 206, 255],
}


def _surface_family(value: str) -> str:
    lowered = str(value or "").lower()
    aliases = {
        "plane": "plane",
        "cylinder": "cylinder",
        "cone": "cone",
        "sphere": "sphere",
        "torus": "torus",
        "nurbs": "other",
        "bspline": "other",
        "bezier": "other",
        "offset": "other",
        "revolution": "other",
        "extrusion": "other",
        "other": "other",
    }
    return aliases.get(lowered, "other")


def _mesh_descriptor(mesh: trimesh.Trimesh) -> dict[str, Any]:
    bounds = np.asarray(mesh.bounds, dtype=float)
    areas = np.asarray(mesh.area_faces, dtype=float)
    centres = np.asarray(mesh.triangles_center, dtype=float)
    total = float(areas.sum())
    if len(centres) and total > 1e-12:
        centroid = np.average(centres, axis=0, weights=areas)
        normal = np.average(np.asarray(mesh.face_normals), axis=0, weights=areas)
    else:
        centroid = np.asarray(mesh.vertices, dtype=float).mean(axis=0)
        normal = np.asarray([0.0, 0.0, 1.0])
    norm = float(np.linalg.norm(normal))
    normal = normal / norm if norm > 1e-12 else np.asarray([0.0, 0.0, 1.0])
    return {
        "centroid": centroid,
        "bbox": bounds,
        "extent": bounds[1] - bounds[0],
        "area": max(total, 1e-12),
        "normal": normal,
    }


def _step_descriptor(record: FaceDescriptor, mesh: trimesh.Trimesh | None) -> dict[str, Any]:
    bbox = np.asarray(record.bbox_mm, dtype=float).reshape(2, 3)
    normal = record.surface_parameters.get("normal") or record.surface_parameters.get("axis")
    if normal is None and mesh is not None:
        normal = _mesh_descriptor(mesh)["normal"]
    normal_array = np.asarray(
        [0.0, 0.0, 1.0] if normal is None else normal, dtype=float
    )
    norm = float(np.linalg.norm(normal_array))
    if norm > 1e-12:
        normal_array /= norm
    return {
        "face_id": int(record.face_id),
        "surface_type": record.surface_type,
        "surface_family": _surface_family(record.surface_type),
        "centroid": np.asarray(record.centroid_mm, dtype=float),
        "bbox": bbox,
        "extent": bbox[1] - bbox[0],
        "area": max(float(record.area_mm2), 1e-12),
        "normal": normal_array,
    }


def _global_bounds(records: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
    reliable = [item for item in records if not item.get("geometry_approximate")]
    selected = reliable if len(reliable) >= max(3, int(0.5 * len(records))) else records
    lower = np.min(np.vstack([item["bbox"][0] for item in selected]), axis=0)
    upper = np.max(np.vstack([item["bbox"][1] for item in selected]), axis=0)
    return lower, upper


def _normalized_geometry(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    lower, upper = _global_bounds(records)
    extent = np.maximum(upper - lower, 1e-9)
    area_sum = max(sum(float(item["area"]) for item in records), 1e-12)
    result = []
    for item in records:
        result.append(
            {
                **item,
                "centroid_normalized": (item["centroid"] - lower) / extent,
                "bbox_center_normalized": (item["bbox"].mean(axis=0) - lower) / extent,
                "extent_normalized": item["extent"] / extent,
                "area_fraction": float(item["area"]) / area_sum,
            }
        )
    return result


def _cost_components(left: dict[str, Any], right: dict[str, Any]) -> dict[str, float]:
    centroid = float(
        np.linalg.norm(left["centroid_normalized"] - right["centroid_normalized"])
    )
    bbox_center = float(
        np.linalg.norm(
            left["bbox_center_normalized"] - right["bbox_center_normalized"]
        )
    )
    extent = float(
        np.linalg.norm(left["extent_normalized"] - right["extent_normalized"])
    )
    area = abs(
        math.log(
            max(float(left["area_fraction"]), 1e-15)
            / max(float(right["area_fraction"]), 1e-15)
        )
    )
    normal = 1.0 - abs(float(np.clip(np.dot(left["normal"], right["normal"]), -1.0, 1.0)))
    surface_mismatch = float(left["surface_family"] != right["surface_family"])
    approximate = float(right.get("geometry_approximate", False))
    # Bounding boxes come from the analytic/trimmed geometry on both sides and
    # are much less sensitive to tessellation density than vertex centroids or
    # triangulated areas.  The latter remain supporting evidence, not authority.
    total = (
        5.0 * bbox_center
        + 1.0 * centroid
        + 2.0 * extent
        + 0.25 * area
        + 0.10 * normal
        + 2.5 * surface_mismatch
        + 0.45 * approximate
    )
    return {
        "bbox_center": bbox_center,
        "centroid": centroid,
        "extent": extent,
        "area_log_ratio": area,
        "normal": normal,
        "surface_mismatch": surface_mismatch,
        "qif_geometry_approximate": approximate,
        "total": total,
    }


def _align_qif_coordinates(
    step_records: list[dict[str, Any]],
    qif_records: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Register normalized QIF axes using signed permutations only.

    This intentionally avoids free-form ICP: the benchmark should expose a
    coordinate-system discrepancy, not conceal shape disagreement by deforming
    one model onto the other.
    """

    step_centres = np.vstack([item["bbox_center_normalized"] for item in step_records])
    step_extents = np.vstack([item["extent_normalized"] for item in step_records])
    step_families = [item["surface_family"] for item in step_records]
    qif_centres = np.vstack([item["bbox_center_normalized"] for item in qif_records])
    qif_extents = np.vstack([item["extent_normalized"] for item in qif_records])
    qif_families = np.asarray([item["surface_family"] for item in qif_records], dtype=object)
    best: tuple[float, tuple[int, int, int], tuple[int, int, int]] | None = None
    for permutation in permutations(range(3)):
        permuted_centres = qif_centres[:, permutation]
        permuted_extents = qif_extents[:, permutation]
        for signs in product((-1, 1), repeat=3):
            transformed_centres = permuted_centres.copy()
            for axis, sign in enumerate(signs):
                if sign < 0:
                    transformed_centres[:, axis] = 1.0 - transformed_centres[:, axis]
            nearest_scores = []
            for index, family in enumerate(step_families):
                candidates = np.flatnonzero(qif_families == family)
                if len(candidates) == 0:
                    nearest_scores.append(3.0)
                    continue
                centre_distance = np.linalg.norm(
                    transformed_centres[candidates] - step_centres[index], axis=1
                )
                extent_distance = np.linalg.norm(
                    permuted_extents[candidates] - step_extents[index], axis=1
                )
                nearest_scores.append(float(np.min(centre_distance + 0.4 * extent_distance)))
            score = float(np.median(nearest_scores) + 0.2 * np.mean(nearest_scores))
            if best is None or score < best[0]:
                best = (score, tuple(permutation), tuple(signs))
    assert best is not None
    score, permutation, signs = best
    transformed = []
    for item in qif_records:
        copy = dict(item)
        for key in ("centroid_normalized", "bbox_center_normalized"):
            value = np.asarray(item[key])[list(permutation)].copy()
            for axis, sign in enumerate(signs):
                if sign < 0:
                    value[axis] = 1.0 - value[axis]
            copy[key] = value
        copy["extent_normalized"] = np.asarray(item["extent_normalized"])[list(permutation)]
        copy["normal"] = np.asarray(item["normal"])[list(permutation)] * np.asarray(signs)
        transformed.append(copy)
    return transformed, {
        "method": "normalized signed-axis permutation registration; no non-rigid deformation or ICP",
        "axis_permutation": list(permutation),
        "axis_signs": list(signs),
        "registration_score": round(score, 8),
        "identity_transform": permutation == (0, 1, 2) and signs == (1, 1, 1),
    }


def _mapping_status(components: dict[str, float], margin: float) -> str:
    if components["surface_mismatch"]:
        return "unmapped" if components["total"] > 2.8 else "ambiguous"
    if components.get("qif_geometry_approximate"):
        return "partial" if components["total"] <= 1.15 else "ambiguous"
    if (
        components["bbox_center"] <= 1e-4
        and components["extent"] <= 1e-4
    ):
        return "exact"
    if components["total"] <= 0.30 and (margin >= 0.01 or components["total"] <= 0.05):
        return "semantically_equivalent"
    if components["total"] <= 0.85 and margin >= 0.008:
        return "partial"
    return "ambiguous" if components["total"] <= 2.2 else "unmapped"


def _confidence(cost: float, margin: float) -> float:
    separation = margin / (margin + 0.08) if margin > 0 else 0.0
    return round(float(math.exp(-max(cost, 0.0)) * (0.55 + 0.45 * separation)), 6)


def _identity_audit(
    step_records: list[dict[str, Any]],
    qif_records: list[dict[str, Any]],
) -> dict[str, Any]:
    step_lower, step_upper = _global_bounds(step_records)
    qif_lower, qif_upper = _global_bounds(qif_records)
    step_extent = step_upper - step_lower
    qif_extent = qif_upper - qif_lower
    sorted_extent_error = float(
        np.linalg.norm(np.sort(step_extent) - np.sort(qif_extent))
        / max(float(np.linalg.norm(np.sort(step_extent))), 1e-9)
    )
    valid = np.abs(np.sort(qif_extent)) > 1e-12
    estimated_scale = float(
        np.median(np.sort(step_extent)[valid] / np.sort(qif_extent)[valid])
    ) if np.any(valid) else 1.0
    scale_aligned_error = float(
        np.linalg.norm(np.sort(step_extent) - np.sort(qif_extent) * estimated_scale)
        / max(float(np.linalg.norm(np.sort(step_extent))), 1e-9)
    )
    left = Counter(item["surface_family"] for item in step_records)
    right = Counter(item["surface_family"] for item in qif_records)
    keys = sorted(set(left) | set(right))
    overlap = sum(min(left[key], right[key]) for key in keys)
    union = sum(max(left[key], right[key]) for key in keys)
    face_ratio = min(len(step_records), len(qif_records)) / max(len(step_records), len(qif_records), 1)
    histogram_overlap = overlap / max(union, 1)
    if scale_aligned_error <= 0.02 and histogram_overlap >= 0.98 and face_ratio == 1.0:
        status = "passed"
    elif scale_aligned_error <= 0.05 and histogram_overlap >= 0.75 and face_ratio >= 0.70:
        status = "passed_with_topology_variation"
    else:
        status = "review"
    return {
        "status": status,
        "ap242_face_count": len(step_records),
        "qif_face_count": len(qif_records),
        "face_count_ratio": round(face_ratio, 6),
        "surface_histogram_overlap": round(histogram_overlap, 6),
        "bbox_sorted_extent_relative_error": round(sorted_extent_error, 6),
        "ap242_bbox_extent": [round(float(value), 6) for value in step_extent],
        "qif_bbox_extent": [round(float(value), 6) for value in qif_extent],
        "estimated_qif_to_ap242_linear_scale": round(estimated_scale, 9),
        "scale_aligned_bbox_extent_relative_error": round(scale_aligned_error, 6),
        "ap242_surface_families": dict(left),
        "qif_surface_families": dict(right),
        "interpretation": (
            "This gate checks part-level geometric compatibility. Equal filenames or equal face "
            "indices are never used as proof of identity."
        ),
    }


def _qif_links(qif_mbd: dict[str, Any]) -> tuple[dict[int, list[str]], dict[int, list[str]]]:
    features_by_face: dict[int, list[str]] = defaultdict(list)
    characteristics_by_face: dict[int, list[str]] = defaultdict(list)
    feature_by_id = {item["feature_id"]: item for item in qif_mbd.get("machining_features", [])}
    for feature in feature_by_id.values():
        for face_id in feature.get("face_ids", []):
            features_by_face[int(face_id)].append(feature["feature_id"])
    for characteristic in qif_mbd.get("pmi_annotations", []):
        for face_id in characteristic.get("target_face_ids", []):
            characteristics_by_face[int(face_id)].append(characteristic["pmi_id"])
    return dict(features_by_face), dict(characteristics_by_face)


def _characteristic_tolerance_mm(item: dict[str, Any]) -> float | None:
    values = item.get("values", {})
    candidates = [
        abs(float(value))
        for value in values.get("tolerances_mm", [])
        if isinstance(value, (int, float)) and float(value) != 0
    ]
    if candidates:
        return min(candidates)
    plus_minus = values.get("plus_minus_tolerance") or {}
    lower = (plus_minus.get("lower") or {}).get("value_mm")
    upper = (plus_minus.get("upper") or {}).get("value_mm")
    if lower is not None and upper is not None:
        width = abs(float(upper) - float(lower))
        return width if width > 0 else None
    return None


def _characteristic_type_name(item: dict[str, Any]) -> str:
    raw = str(
        item.get("ap242_type")
        or item.get("qif_characteristic_nominal_type")
        or item.get("category")
        or ""
    ).strip().upper()
    # The two standards use different identifiers for the same semantic type.
    import re
    raw = re.sub(r'CHARACTERISTICNOMINAL$|_TOLERANCE$', '', raw)
    raw = re.sub(r'[^A-Z0-9]', '', raw)
    return {'SURFACEPROFILE': 'PROFILEOFSURFACE', 'LINEPROFILE': 'PROFILEOFLINE',
            'POSITIONAL': 'POSITION', 'CYLINDRICITY': 'CYLINDRICITY'}.get(raw, raw)


def _datum_sequence(item: dict[str, Any]) -> tuple[str, ...]:
    sequence = (item.get("values") or {}).get("datum_sequence") or []
    normalized = []
    def normalize(value):
        if isinstance(value, dict):
            # Native IDs and Face IDs differ across standards; compare semantic
            # labels in the declared order, including non-default modifiers.
            components = value.get('datum_components') or []
            label = ('(' + '+'.join(normalize(component) for component in components) + ')'
                     if components else str(value.get('label') or '').strip())
            modifier = str(value.get('material_modifier') or value.get('material_condition') or 'NONE').upper()
            if label and modifier not in {'', 'NONE', 'RFS', 'REGARDLESS_OF_FEATURE_SIZE'}:
                label += ':' + modifier
        else:
            label = str(value).strip()
        return label

    for value in sequence:
        label = normalize(value)
        if label:
            normalized.append(label)
    return tuple(normalized)


def wrap_conflict_audit(
    input_mode: str,
    comparisons: list[dict[str, Any]],
    *,
    ap242_characteristic_count: int = 0,
) -> dict[str, Any]:
    """Formal cross-standard conflict audit shared by paired and degraded modes."""

    counts = Counter(item["status"] for item in comparisons)
    if input_mode == INPUT_MODE_AP242_ONLY and not comparisons:
        counts = Counter({"qif_absent": ap242_characteristic_count})
    blocking_statuses = {
        "conflict_review",
        "type_mismatch",
        "datum_sequence_mismatch",
    }
    blocking = [item for item in comparisons if item["status"] in blocking_statuses]
    contract = mode_contract(input_mode)
    return {
        "schema": "BIT-AP242-QIF-Semantic-Conflict-Audit/1.1",
        "input_mode": input_mode,
        "capability_mode": contract["capability_mode"],
        "authority_contract": contract["authority_contract"],
        "summary": dict(counts),
        "blocking_conflict_count": len(blocking),
        "compared_count": len(comparisons),
        "ap242_characteristic_count": ap242_characteristic_count,
        "comparisons": comparisons,
        "resolution_policy": contract["authority_contract"]["conflict_policy"],
        "scientific_boundary": contract["scientific_boundary"],
    }


def _export_semantic_mesh(
    step_meshes: list[trimesh.Trimesh | None],
    primary_by_step: dict[int, dict[str, Any]],
    output_dir: Path,
) -> dict[str, Any]:
    scene = trimesh.Scene()
    vertices: list[np.ndarray] = []
    triangles: list[np.ndarray] = []
    triangle_ap242: list[np.ndarray] = []
    triangle_qif: list[np.ndarray] = []
    triangle_status: list[np.ndarray] = []
    offset = 0
    status_codes = {name: index for index, name in enumerate(STATUS_COLORS)}
    for face_id, source in enumerate(step_meshes):
        if source is None:
            continue
        mapping = primary_by_step.get(face_id, {})
        status = mapping.get("status", "unmapped")
        qif_face_id = int(mapping.get("qif_face_id", -1))
        mesh = source.copy()
        mesh.visual.face_colors = np.tile(
            np.asarray(STATUS_COLORS[status], dtype=np.uint8), (len(mesh.faces), 1)
        )
        scene.add_geometry(mesh, node_name=f"ap242_face_{face_id}__qif_face_{qif_face_id}__{status}")
        vertices.append(np.asarray(source.vertices, dtype=np.float64))
        triangles.append(np.asarray(source.faces, dtype=np.int64) + offset)
        triangle_ap242.append(np.full(len(source.faces), face_id, dtype=np.int64))
        triangle_qif.append(np.full(len(source.faces), qif_face_id, dtype=np.int64))
        triangle_status.append(np.full(len(source.faces), status_codes[status], dtype=np.int8))
        offset += len(source.vertices)
    if not vertices:
        raise ValueError("AP242 mesh contains no tessellated faces")
    normalize_scene(scene)
    glb_path = output_dir / "unified_semantic_mesh.glb"
    scene.export(glb_path)
    npz_path = output_dir / "unified_semantic_mesh.npz"
    np.savez_compressed(
        npz_path,
        vertices=np.vstack(vertices),
        triangles=np.vstack(triangles),
        triangle_ap242_face_ids=np.concatenate(triangle_ap242),
        triangle_qif_face_ids=np.concatenate(triangle_qif),
        triangle_mapping_status=np.concatenate(triangle_status),
        mapping_status_names=np.asarray(list(status_codes), dtype="U32"),
    )
    return {
        "visualization_path": str(glb_path),
        "mesh_cache_path": str(npz_path),
        "vertex_count": int(sum(len(item) for item in vertices)),
        "triangle_count": int(sum(len(item) for item in triangles)),
        "triangle_semantics": (
            "Triangle -> AP242 Face -> QIF Face -> QIF Feature/Characteristic; "
            "status codes are stored in mapping_status_names."
        ),
    }


def associate_ap242_qif(
    step_path: Path | str,
    descriptors: list[FaceDescriptor],
    qif_mbd: dict[str, Any],
    qif_mesh_cache: Path | str,
    output_dir: Path,
) -> dict[str, Any]:
    """Associate AP242 and QIF faces without assuming equal topology or face order."""

    output_dir.mkdir(parents=True, exist_ok=True)
    _, step_meshes = mesh_step_faces(step_path)
    qif_meshes = load_face_meshes(qif_mesh_cache)
    cache_payload = np.load(qif_mesh_cache, allow_pickle=False)
    approximate_qif_faces = set(
        int(value) for value in cache_payload.get("approximate_face_ids", np.asarray([], dtype=int))
    )
    qif_face_records = {int(item["face_id"]): item for item in qif_mbd.get("faces", [])}
    step_records = _normalized_geometry(
        [_step_descriptor(item, step_meshes[item.face_id]) for item in descriptors]
    )
    qif_raw: list[dict[str, Any]] = []
    for face_id, mesh in sorted(qif_meshes.items()):
        stats = _mesh_descriptor(mesh)
        qif_raw.append(
            {
                "face_id": int(face_id),
                "surface_type": qif_face_records.get(face_id, {}).get("surface_type", "unknown"),
                "surface_family": _surface_family(
                    qif_face_records.get(face_id, {}).get("surface_type", "unknown")
                ),
                "geometry_approximate": face_id in approximate_qif_faces,
                **stats,
            }
        )
    qif_records = _normalized_geometry(qif_raw)
    if not step_records or not qif_records:
        raise ValueError("Cannot associate empty AP242/QIF face collections")
    qif_records, coordinate_alignment = _align_qif_coordinates(step_records, qif_records)

    cost = np.zeros((len(step_records), len(qif_records)), dtype=float)
    components: dict[tuple[int, int], dict[str, float]] = {}
    for i, left in enumerate(step_records):
        for j, right in enumerate(qif_records):
            item = _cost_components(left, right)
            components[(i, j)] = item
            cost[i, j] = item["total"]
    row_indices, col_indices = linear_sum_assignment(cost)
    features_by_face, characteristics_by_face = _qif_links(qif_mbd)
    assigned_qif = set(int(value) for value in col_indices)
    primary_rows: list[dict[str, Any]] = []
    primary_by_step: dict[int, dict[str, Any]] = {}
    qif_to_step: dict[int, list[int]] = defaultdict(list)

    for i, j in zip(row_indices.tolist(), col_indices.tolist()):
        ordered = np.sort(cost[i])
        margin = float(ordered[1] - ordered[0]) if len(ordered) > 1 else float("inf")
        details = components[(i, j)]
        status = _mapping_status(details, margin)
        step_face = int(step_records[i]["face_id"])
        qif_face = int(qif_records[j]["face_id"])
        candidates = np.argsort(cost[i])[: min(5, len(qif_records))]
        record = {
            "ap242_face_id": step_face,
            "qif_face_id": qif_face,
            "status": status,
            "confidence": _confidence(details["total"], margin),
            "score": round(float(details["total"]), 8),
            "score_margin": round(margin, 8),
            "surface_family": step_records[i]["surface_family"],
            "score_components": {key: round(float(value), 8) for key, value in details.items()},
            "qif_feature_ids": sorted(features_by_face.get(qif_face, [])),
            "qif_characteristic_ids": sorted(characteristics_by_face.get(qif_face, [])),
            "qif_geometry_approximate": bool(qif_records[j].get("geometry_approximate")),
            "candidate_qif_faces": [
                {
                    "qif_face_id": int(qif_records[index]["face_id"]),
                    "score": round(float(cost[i, index]), 8),
                "surface_family": qif_records[index]["surface_family"],
                    "qif_geometry_approximate": bool(
                        qif_records[index].get("geometry_approximate")
                    ),
                }
                for index in candidates
            ],
            "method": "KNN-style local candidates + geometry/topology cost + Hungarian primary assignment",
        }
        primary_rows.append(record)
        primary_by_step[step_face] = record
        if status != "unmapped":
            qif_to_step[qif_face].append(step_face)

    secondary_rows: list[dict[str, Any]] = []
    for j, qif_record in enumerate(qif_records):
        if j in assigned_qif:
            continue
        order = np.argsort(cost[:, j])
        i = int(order[0])
        details = components[(i, j)]
        margin = float(cost[order[1], j] - cost[order[0], j]) if len(order) > 1 else float("inf")
        status = _mapping_status(details, margin)
        if status in {"exact", "semantically_equivalent"}:
            status = "partial"
        step_face = int(step_records[i]["face_id"])
        qif_face = int(qif_record["face_id"])
        secondary_rows.append(
            {
                "ap242_face_id": step_face,
                "qif_face_id": qif_face,
                "status": status,
                "confidence": _confidence(details["total"], margin),
                "score": round(float(details["total"]), 8),
                "score_margin": round(margin, 8),
                "surface_family": step_records[i]["surface_family"],
                "qif_feature_ids": sorted(features_by_face.get(qif_face, [])),
                "qif_characteristic_ids": sorted(characteristics_by_face.get(qif_face, [])),
                "qif_geometry_approximate": bool(qif_record.get("geometry_approximate")),
                "method": "secondary one-to-many topology-split association",
            }
        )
        if status != "unmapped":
            qif_to_step[qif_face].append(step_face)

    status_counts = Counter(item["status"] for item in primary_rows)
    primary_mapped = sum(item["status"] != "unmapped" for item in primary_rows)
    qif_mapped = len(qif_to_step)
    np.savez_compressed(
        output_dir / "face_association_costs.npz",
        cost_matrix=cost,
        ap242_face_ids=np.asarray([item["face_id"] for item in step_records], dtype=np.int64),
        qif_face_ids=np.asarray([item["face_id"] for item in qif_records], dtype=np.int64),
    )
    semantic_mesh = _export_semantic_mesh(step_meshes, primary_by_step, output_dir)
    result = {
        "schema": "BIT-AP242-QIF-Crosswalk/1.1",
        "input_mode": INPUT_MODE_PAIRED,
        "capability_mode": "full",
        "identity_audit": _identity_audit(step_records, qif_records),
        "coordinate_alignment": coordinate_alignment,
        "association": {
            "method": (
                "normalized centroid KNN candidates, surface-family/area/extent/normal scoring, "
                "Hungarian one-to-one primary assignment, then topology-split secondary association"
            ),
            "primary": primary_rows,
            "secondary": secondary_rows,
            "status_counts": dict(status_counts),
            "ap242_primary_mapping_coverage": round(primary_mapped / max(len(step_records), 1), 6),
            "qif_face_mapping_coverage": round(qif_mapped / max(len(qif_records), 1), 6),
            "exact_or_equivalent_coverage": round(
                sum(item["status"] in {"exact", "semantically_equivalent"} for item in primary_rows)
                / max(len(step_records), 1),
                6,
            ),
            "forced_assignment_policy": "unmapped is retained; no low-score match is promoted to exact",
        },
        "qif_face_to_ap242_faces": {
            str(key): sorted(set(value)) for key, value in sorted(qif_to_step.items())
        },
        "semantic_mesh": semantic_mesh,
        "cost_matrix_path": str(output_dir / "face_association_costs.npz"),
        "mode_contract": mode_contract(INPUT_MODE_PAIRED),
    }
    dump_json(output_dir / "ap242_qif_crosswalk.json", result)
    return result


def build_ap242_only_crosswalk(
    step_path: Path | str,
    descriptors: list[FaceDescriptor],
    output_dir: Path,
) -> dict[str, Any]:
    """Record the AP242-only degraded identity without inventing QIF associations."""

    output_dir.mkdir(parents=True, exist_ok=True)
    _, step_meshes = mesh_step_faces(step_path)
    semantic_mesh = _export_semantic_mesh(step_meshes, {}, output_dir)
    identity = {
        "status": "qif_absent",
        "ap242_face_count": len(descriptors),
        "qif_face_count": 0,
        "face_count_ratio": 0.0,
        "surface_histogram_overlap": 0.0,
        "bbox_sorted_extent_relative_error": None,
        "ap242_bbox_extent": None,
        "qif_bbox_extent": None,
        "scientific_interpretation": (
            "QIF was not supplied. No cross-standard identity gate was executed; "
            "AP242 remains the sole design authority."
        ),
    }
    result = {
        "schema": "BIT-AP242-QIF-Crosswalk/1.1",
        "input_mode": INPUT_MODE_AP242_ONLY,
        "capability_mode": "degraded",
        "identity_audit": identity,
        "coordinate_alignment": {
            "method": "not_applicable_qif_absent",
            "identity_transform": True,
        },
        "association": {
            "method": "not_applicable_qif_absent",
            "primary": [],
            "secondary": [],
            "status_counts": {"qif_absent": len(descriptors)},
            "ap242_primary_mapping_coverage": 0.0,
            "qif_face_mapping_coverage": 0.0,
            "exact_or_equivalent_coverage": 0.0,
            "forced_assignment_policy": (
                "QIF was not provided; no low-score or geometric-similarity match was invented"
            ),
        },
        "qif_face_to_ap242_faces": {},
        "semantic_mesh": semantic_mesh,
        "cost_matrix_path": None,
        "mode_contract": mode_contract(INPUT_MODE_AP242_ONLY),
    }
    dump_json(output_dir / "ap242_qif_crosswalk.json", result)
    return result


def fuse_qif_semantics(
    ap242_mbd: dict[str, Any],
    qif_mbd: dict[str, Any],
    crosswalk: dict[str, Any],
    output_dir: Path,
) -> dict[str, Any]:
    """Attach QIF evidence to validated AP242 manufacturing features without changing authority."""

    qif_to_ap = {
        int(key): [int(value) for value in values]
        for key, values in crosswalk.get("qif_face_to_ap242_faces", {}).items()
    }
    ap_to_qif: dict[int, list[int]] = defaultdict(list)
    for qif_face, ap_faces in qif_to_ap.items():
        for ap_face in ap_faces:
            ap_to_qif[ap_face].append(qif_face)
    qif_features = {item["feature_id"]: item for item in qif_mbd.get("machining_features", [])}
    qif_annotations = {item["pmi_id"]: item for item in qif_mbd.get("pmi_annotations", [])}
    face_to_qif_features: dict[int, set[str]] = defaultdict(set)
    face_to_qif_characteristics: dict[int, set[str]] = defaultdict(set)
    for feature in qif_features.values():
        for qif_face in feature.get("face_ids", []):
            for ap_face in qif_to_ap.get(int(qif_face), []):
                face_to_qif_features[ap_face].add(feature["feature_id"])
    for annotation in qif_annotations.values():
        for qif_face in annotation.get("target_face_ids", []):
            for ap_face in qif_to_ap.get(int(qif_face), []):
                face_to_qif_characteristics[ap_face].add(annotation["pmi_id"])

    manufacturing_features = ap242_mbd.get("machining_features", [])
    for feature in manufacturing_features:
        faces = [int(value) for value in feature.get("face_ids", [])]
        feature["qif_face_ids"] = sorted({value for face in faces for value in ap_to_qif.get(face, [])})
        feature["qif_feature_ids"] = sorted(
            {value for face in faces for value in face_to_qif_features.get(face, set())}
        )
        feature["qif_characteristic_ids"] = sorted(
            {value for face in faces for value in face_to_qif_characteristics.get(face, set())}
        )
        feature["semantic_mesh_region_id"] = f"MR-{feature['feature_id']}"
        feature["cross_standard_mapping_status"] = (
            "linked" if feature["qif_face_ids"] else "unmapped"
        )

    mapped_qif_annotations: list[dict[str, Any]] = []
    for annotation in qif_annotations.values():
        ap_faces = sorted(
            {
                ap_face
                for qif_face in annotation.get("target_face_ids", [])
                for ap_face in qif_to_ap.get(int(qif_face), [])
            }
        )
        target_mf = sorted(
            {
                feature["feature_id"]
                for feature in manufacturing_features
                if set(feature.get("face_ids", [])) & set(ap_faces)
            }
        )
        mapped_qif_annotations.append(
            {
                **annotation,
                "mapped_ap242_face_ids": ap_faces,
                "mapped_manufacturing_feature_ids": target_mf,
                "cross_standard_status": "linked" if ap_faces else "unmapped",
            }
        )

    ap242_annotations = ap242_mbd.get("pmi_annotations", [])
    conflict_rows = []
    for qif_item in mapped_qif_annotations:
        qif_faces = set(qif_item.get("mapped_ap242_face_ids", []))
        candidates = [
            item
            for item in ap242_annotations
            if qif_faces & set(item.get("target_face_ids", []))
            and item.get("category") == qif_item.get("category")
        ]
        candidates.sort(
            key=lambda item: len(qif_faces & set(item.get("target_face_ids", []))),
            reverse=True,
        )
        # Sharing a face does not establish characteristic identity. Prefer
        # matching type and exact face support; ambiguous matches remain unknown.
        qtype = _characteristic_type_name(qif_item)
        candidates = [item for item in candidates if _characteristic_type_name(item) == qtype]
        exact = [item for item in candidates if set(item.get('target_face_ids', [])) == qif_faces]
        if exact:
            candidates = exact
        ambiguous = len(candidates) > 1
        ap_item = candidates[0] if candidates else None
        qif_tolerance = _characteristic_tolerance_mm(qif_item)
        ap_tolerance = _characteristic_tolerance_mm(ap_item or {})
        qif_type = _characteristic_type_name(qif_item)
        ap_type = _characteristic_type_name(ap_item or {})
        qif_datums = _datum_sequence(qif_item)
        ap_datums = _datum_sequence(ap_item or {})
        if ambiguous:
            status = 'ambiguous_characteristic_pair_requires_review'
        elif ap_item is None:
            status = "qif_only_evidence"
        elif qif_type and ap_type and qif_type != ap_type:
            status = "type_mismatch"
        elif qif_datums and ap_datums and qif_datums != ap_datums:
            status = "datum_sequence_mismatch"
        elif qif_tolerance is None or ap_tolerance is None:
            status = "not_numerically_comparable"
        else:
            relative = abs(qif_tolerance - ap_tolerance) / max(
                abs(qif_tolerance), abs(ap_tolerance), 1e-12
            )
            status = "consistent" if relative <= 1e-6 else "conflict_review"
        conflict_rows.append(
            {
                "qif_characteristic_id": qif_item.get("pmi_id"),
                "ap242_characteristic_id": (ap_item or {}).get("pmi_id"),
                "shared_ap242_face_ids": sorted(
                    qif_faces & set((ap_item or {}).get("target_face_ids", []))
                ),
                "qif_tolerance_mm": qif_tolerance,
                "ap242_tolerance_mm": ap_tolerance,
                "qif_type": qif_type or None,
                "ap242_type": ap_type or None,
                "qif_datum_sequence": list(qif_datums),
                "ap242_datum_sequence": list(ap_datums),
                "status": status,
                "resolution_policy": AUTHORITY_CONTRACT["conflict_policy"],
            }
        )
    semantic_conflict_audit = wrap_conflict_audit(
        INPUT_MODE_PAIRED,
        conflict_rows,
        ap242_characteristic_count=len(ap242_annotations),
    )

    evidence_packages = []
    for feature in manufacturing_features:
        feature_id = feature["feature_id"]
        qif_ids = set(feature.get("qif_characteristic_ids", []))
        evidence_packages.append(
            {
                "evidence_package_id": f"EP-{feature_id}",
                "manufacturing_feature_id": feature_id,
                "feature_type": feature.get("feature_type"),
                "ap242_face_ids": feature.get("face_ids", []),
                "ap242_step_entity_ids": feature.get("step_entity_ids", []),
                "qif_face_ids": feature.get("qif_face_ids", []),
                "qif_feature_ids": feature.get("qif_feature_ids", []),
                "semantic_mesh_region_id": feature.get("semantic_mesh_region_id"),
                "ap242_characteristics": [
                    item for item in ap242_annotations if feature_id in item.get("target_feature_ids", [])
                ],
                "qif_characteristics": [
                    qif_annotations[item] for item in sorted(qif_ids) if item in qif_annotations
                ],
                "mapping_status": feature.get("cross_standard_mapping_status"),
                "authority_contract": {
                    "geometry_and_design_pmi": "AP242",
                    "quality_semantic_evidence": "QIF MBD",
                    "conflict_policy": "report conflict; QIF never silently overwrites AP242",
                },
            }
        )

    ap242_mbd["qif_mbd"] = {
        "source": qif_mbd.get("source"),
        "product": qif_mbd.get("product"),
        "validation": qif_mbd.get("validation"),
        "statistics": qif_mbd.get("statistics"),
        "research_semantics": qif_mbd.get("research_semantics"),
    }
    ap242_mbd["cross_standard"] = crosswalk
    ap242_mbd["qif_annotations_mapped"] = mapped_qif_annotations
    ap242_mbd["ap242_qif_semantic_conflict_audit"] = semantic_conflict_audit
    ap242_mbd["feature_evidence_packages"] = evidence_packages
    ap242_mbd["statistics"]["qif_characteristic_count"] = len(mapped_qif_annotations)
    ap242_mbd["statistics"]["qif_characteristic_mapping_coverage"] = round(
        sum(bool(item["mapped_ap242_face_ids"]) for item in mapped_qif_annotations)
        / max(len(mapped_qif_annotations), 1),
        6,
    )
    ap242_mbd["correspondence_audit"]["ap242_qif_identity_status"] = crosswalk[
        "identity_audit"
    ]["status"]
    ap242_mbd["correspondence_audit"]["ap242_qif_exact_or_equivalent_coverage"] = crosswalk[
        "association"
    ]["exact_or_equivalent_coverage"]
    ap242_mbd["correspondence_audit"]["input_mode"] = INPUT_MODE_PAIRED
    ap242_mbd["input_mode"] = INPUT_MODE_PAIRED
    dump_json(output_dir / "unified_semantic_evidence.json", ap242_mbd)
    dump_json(output_dir / "feature_evidence_packages.json", evidence_packages)
    dump_json(output_dir / "ap242_qif_semantic_conflicts.json", semantic_conflict_audit)
    return ap242_mbd


def fuse_ap242_only_semantics(
    ap242_mbd: dict[str, Any],
    crosswalk: dict[str, Any],
    output_dir: Path,
) -> dict[str, Any]:
    """Build evidence packages when QIF quality semantics are intentionally absent."""

    manufacturing_features = ap242_mbd.get("machining_features", [])
    ap242_annotations = ap242_mbd.get("pmi_annotations", [])
    for feature in manufacturing_features:
        feature["qif_face_ids"] = []
        feature["qif_feature_ids"] = []
        feature["qif_characteristic_ids"] = []
        feature["semantic_mesh_region_id"] = f"MR-{feature['feature_id']}"
        feature["cross_standard_mapping_status"] = "qif_absent"

    evidence_packages = []
    contract = mode_contract(INPUT_MODE_AP242_ONLY)["authority_contract"]
    for feature in manufacturing_features:
        feature_id = feature["feature_id"]
        evidence_packages.append(
            {
                "evidence_package_id": f"EP-{feature_id}",
                "manufacturing_feature_id": feature_id,
                "feature_type": feature.get("feature_type"),
                "ap242_face_ids": feature.get("face_ids", []),
                "ap242_step_entity_ids": feature.get("step_entity_ids", []),
                "qif_face_ids": [],
                "qif_feature_ids": [],
                "semantic_mesh_region_id": feature.get("semantic_mesh_region_id"),
                "ap242_characteristics": [
                    item
                    for item in ap242_annotations
                    if feature_id in item.get("target_feature_ids", [])
                ],
                "qif_characteristics": [],
                "mapping_status": "qif_absent",
                "authority_contract": {
                    "geometry_and_design_pmi": "AP242",
                    "quality_semantic_evidence": "absent",
                    "conflict_policy": contract["conflict_policy"],
                },
            }
        )

    qif_stub = empty_qif_mbd()
    semantic_conflict_audit = wrap_conflict_audit(
        INPUT_MODE_AP242_ONLY,
        [],
        ap242_characteristic_count=len(ap242_annotations),
    )
    ap242_mbd["qif_mbd"] = {
        "source": qif_stub["source"],
        "product": qif_stub["product"],
        "validation": qif_stub["validation"],
        "statistics": qif_stub["statistics"],
        "research_semantics": qif_stub["research_semantics"],
    }
    ap242_mbd["cross_standard"] = crosswalk
    ap242_mbd["qif_annotations_mapped"] = []
    ap242_mbd["ap242_qif_semantic_conflict_audit"] = semantic_conflict_audit
    ap242_mbd["feature_evidence_packages"] = evidence_packages
    ap242_mbd["statistics"]["qif_characteristic_count"] = 0
    ap242_mbd["statistics"]["qif_characteristic_mapping_coverage"] = 0.0
    ap242_mbd["correspondence_audit"]["ap242_qif_identity_status"] = "qif_absent"
    ap242_mbd["correspondence_audit"]["ap242_qif_exact_or_equivalent_coverage"] = 0.0
    ap242_mbd["correspondence_audit"]["input_mode"] = INPUT_MODE_AP242_ONLY
    ap242_mbd["input_mode"] = INPUT_MODE_AP242_ONLY
    dump_json(output_dir / "unified_semantic_evidence.json", ap242_mbd)
    dump_json(output_dir / "feature_evidence_packages.json", evidence_packages)
    dump_json(output_dir / "ap242_qif_semantic_conflicts.json", semantic_conflict_audit)
    return ap242_mbd
