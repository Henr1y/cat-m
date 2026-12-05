from __future__ import annotations

import csv
import colorsys
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import trimesh
from matplotlib.lines import Line2D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from .input_modes import INPUT_MODE_AP242_ONLY, INPUT_MODE_PAIRED
from .schemas import dump_json
from .step_geometry import normalize_scene


def discover_solver_assets(case_dir: Path | str) -> tuple[Path | None, Path | None]:
    """Return (ANSYS DAT, triangle→QIF mapping) if both audited files exist."""

    folder = Path(case_dir)
    if not folder.is_dir():
        return None, None
    mapping = folder / "triangle_face_mapping.csv"
    meshes = sorted(
        path
        for path in folder.glob("*.dat")
        if path.is_file() and path.stat().st_size > 0
    )
    if mapping.is_file() and mapping.stat().st_size > 0 and meshes:
        return meshes[0], mapping
    return None, None


SEMANTIC_COLORS: dict[str, tuple[int, int, int, int]] = {
    "unselected": (236, 239, 242, 255),
    "dimension": (45, 159, 168, 255),
    "gdt": (222, 145, 48, 255),
    "datum": (38, 96, 168, 255),
    "gdt_and_datum": (124, 75, 156, 255),
    "dimension_and_datum": (48, 133, 102, 255),
    "unmapped": (190, 194, 199, 255),
}


def _qif_face_color(face_id: int) -> tuple[int, int, int, int]:
    """Stable categorical color; color is a Face partition label, not a PMI type."""

    hue = ((int(face_id) * 0.618033988749895) % 1.0)
    saturation = 0.54 + 0.14 * ((int(face_id) % 5) / 4.0)
    value = 0.72 + 0.18 * ((int(face_id) % 7) / 6.0)
    red, green, blue = colorsys.hsv_to_rgb(hue, saturation, value)
    return (int(red * 255), int(green * 255), int(blue * 255), 255)


def parse_ansys_tet10(path: Path | str) -> dict[str, np.ndarray]:
    """Read a Workbench MAPDL NBLOCK plus compact SOLID187 EBLOCK.

    Only the four corner nodes are required to recover the linear exterior
    triangular skin. The midside nodes remain in the source DAT and are not
    silently interpreted as extra surface triangles.
    """

    source = Path(path)
    lines = source.read_text(encoding="utf-8", errors="ignore").splitlines()
    node_start = next(
        (index for index, line in enumerate(lines) if line.strip().lower().startswith("nblock,")),
        None,
    )
    if node_start is None:
        raise ValueError(f"NBLOCK was not found in {source}")
    node_end = next(
        (index for index in range(node_start + 2, len(lines)) if lines[index].strip() == "-1"),
        None,
    )
    if node_end is None:
        raise ValueError(f"NBLOCK terminator was not found in {source}")
    node_rows: list[tuple[int, float, float, float]] = []
    for line in lines[node_start + 2 : node_end]:
        values = line.split()
        if len(values) >= 4:
            node_rows.append((int(values[0]), float(values[1]), float(values[2]), float(values[3])))
    if not node_rows:
        raise ValueError(f"NBLOCK is empty in {source}")

    element_start = next(
        (
            index
            for index, line in enumerate(lines)
            if line.strip().lower().startswith("eblock,11,compact")
        ),
        None,
    )
    if element_start is None:
        raise ValueError(f"compact SOLID187 EBLOCK was not found in {source}")
    element_end = next(
        (index for index in range(element_start + 2, len(lines)) if lines[index].strip() == "-1"),
        None,
    )
    if element_end is None:
        raise ValueError(f"EBLOCK terminator was not found in {source}")
    element_rows: list[list[int]] = []
    for line in lines[element_start + 2 : element_end]:
        values = line.split()
        if len(values) >= 11:
            element_rows.append([int(value) for value in values[:11]])
    if not element_rows:
        raise ValueError(f"EBLOCK is empty in {source}")

    nodes = np.asarray(node_rows, dtype=np.float64)
    elements = np.asarray(element_rows, dtype=np.int64)
    node_ids = nodes[:, 0].astype(np.int64)
    order = np.argsort(node_ids)
    sorted_ids = node_ids[order]
    corner_ids = elements[:, 1:5]
    locations = np.searchsorted(sorted_ids, corner_ids)
    if np.any(locations >= len(sorted_ids)) or not np.array_equal(sorted_ids[locations], corner_ids):
        raise ValueError("Some SOLID187 corner nodes were not found in NBLOCK")
    corner_indices = order[locations]

    all_faces = np.vstack(
        (
            corner_indices[:, [0, 1, 2]],
            corner_indices[:, [0, 3, 1]],
            corner_indices[:, [1, 3, 2]],
            corner_indices[:, [2, 3, 0]],
        )
    )
    all_owners = np.repeat(elements[:, 0], 4)
    _, inverse, counts = np.unique(np.sort(all_faces, axis=1), axis=0, return_inverse=True, return_counts=True)
    exterior = counts[inverse] == 1
    return {
        "node_ids": node_ids,
        "vertices": nodes[:, 1:4].astype(np.float64),
        "elements": elements,
        "triangles": all_faces[exterior].astype(np.int64),
        "triangle_owner_element_ids": all_owners[exterior].astype(np.int64),
    }


def _read_triangle_face_mapping(path: Path, triangle_count: int) -> dict[str, np.ndarray]:
    qif_face_ids = np.full(triangle_count, -1, dtype=np.int64)
    owner_ids = np.full(triangle_count, -1, dtype=np.int64)
    residuals = np.full(triangle_count, np.nan, dtype=np.float64)
    surface_rows = np.full(triangle_count, -1, dtype=np.int64)
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            index = int(row["SurfaceTriangle"]) - 1
            if not 0 <= index < triangle_count:
                raise ValueError(f"SurfaceTriangle {index + 1} is outside the solver mesh")
            face_value = str(row.get("QIFFaceId", "")).strip()
            qif_face_ids[index] = int(float(face_value)) if face_value and face_value.lower() != "nan" else -1
            owner_ids[index] = int(float(row.get("OwnerSolidElement") or -1))
            residuals[index] = float(row.get("Residual") or "nan")
            surface_rows[index] = int(float(row.get("SurfaceRow") or -1))
    return {
        "triangle_qif_face_ids": qif_face_ids,
        "triangle_owner_element_ids": owner_ids,
        "triangle_mapping_residual_mm": residuals,
        "triangle_qif_surface_rows": surface_rows,
    }


def _semantic_index_ap242(ap242_mbd: dict[str, Any]) -> dict[int, dict[str, list[Any]]]:
    indexed: dict[int, dict[str, list[Any]]] = defaultdict(
        lambda: {"feature_ids": [], "characteristic_ids": [], "categories": [], "datum_labels": []}
    )
    for feature in ap242_mbd.get("machining_features", []):
        for face_id in feature.get("face_ids", []):
            indexed[int(face_id)]["feature_ids"].append(feature.get("feature_id"))
    for item in ap242_mbd.get("pmi_annotations", []):
        for face_id in item.get("target_face_ids", []):
            indexed[int(face_id)]["characteristic_ids"].append(item.get("pmi_id"))
            indexed[int(face_id)]["categories"].append(item.get("category", "dimension"))
    for item in ap242_mbd.get("datum_definitions", []):
        for face_id in item.get("face_ids", []):
            indexed[int(face_id)]["datum_labels"].append(item.get("label"))
    for record in indexed.values():
        for key in record:
            record[key] = sorted({value for value in record[key] if value not in {None, ""}}, key=str)
    return dict(indexed)


def _semantic_index(qif_mbd: dict[str, Any]) -> dict[int, dict[str, list[Any]]]:
    indexed: dict[int, dict[str, list[Any]]] = defaultdict(
        lambda: {"feature_ids": [], "characteristic_ids": [], "categories": [], "datum_labels": []}
    )
    for feature in qif_mbd.get("machining_features", []):
        for face_id in feature.get("face_ids", []):
            indexed[int(face_id)]["feature_ids"].append(feature.get("feature_id"))
    for item in qif_mbd.get("pmi_annotations", []):
        for face_id in item.get("target_face_ids", []):
            indexed[int(face_id)]["characteristic_ids"].append(item.get("pmi_id"))
            indexed[int(face_id)]["categories"].append(item.get("category", "dimension"))
    for item in qif_mbd.get("datum_definitions", []):
        for face_id in item.get("face_ids", []):
            indexed[int(face_id)]["datum_labels"].append(item.get("label"))
    for record in indexed.values():
        for key in record:
            record[key] = sorted({value for value in record[key] if value not in {None, ""}}, key=str)
    return dict(indexed)


def _semantic_class(record: dict[str, list[Any]] | None) -> str:
    if not record:
        return "unselected"
    categories = set(record.get("categories", []))
    has_datum = bool(record.get("datum_labels"))
    if has_datum and "gdt" in categories:
        return "gdt_and_datum"
    if has_datum and categories:
        return "dimension_and_datum"
    if has_datum:
        return "datum"
    if "gdt" in categories:
        return "gdt"
    if categories:
        return "dimension"
    return "unselected"


def _export_glb(
    vertices: np.ndarray,
    triangles: np.ndarray,
    face_colors: np.ndarray,
    path: Path,
    name: str,
) -> None:
    mesh = trimesh.Trimesh(vertices=vertices, faces=triangles, process=False)
    mesh.visual.face_colors = face_colors
    scene = trimesh.Scene()
    scene.add_geometry(mesh, node_name=name)
    normalize_scene(scene)
    scene.export(path)


def _equal_axes(ax: Any, vertices: np.ndarray) -> None:
    lower = vertices.min(axis=0)
    upper = vertices.max(axis=0)
    center = (lower + upper) / 2.0
    extent = np.maximum(upper - lower, 1e-9)
    padded = extent * 1.02
    ax.set_xlim(center[0] - padded[0] / 2.0, center[0] + padded[0] / 2.0)
    ax.set_ylim(center[1] - padded[1] / 2.0, center[1] + padded[1] / 2.0)
    ax.set_zlim(center[2] - padded[2] / 2.0, center[2] + padded[2] / 2.0)
    # zoom kept at 1.0: values above ~1.1 crop the silhouette for elongated
    # parts once the projected diagonal exceeds the axes box.
    ax.set_box_aspect(
        (extent[0], extent[1], max(extent[2], float(extent.max()) * 0.16)),
        zoom=1.0,
    )
    ax.set_proj_type("ortho")
    ax.set_axis_off()


def _save_mapping_figure(
    vertices: np.ndarray,
    triangles: np.ndarray,
    qif_face_ids: np.ndarray,
    semantic_classes: np.ndarray,
    summary: dict[str, Any],
    output_dir: Path,
    *,
    partition_label: str = "QIF Face",
) -> list[str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans", "Liberation Sans"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
        }
    )
    polygon_vertices = vertices[triangles]
    mapped_ids, mapped_counts = np.unique(qif_face_ids[qif_face_ids >= 0], return_counts=True)
    dominant_face = int(mapped_ids[int(np.argmax(mapped_counts))]) if len(mapped_ids) else -1
    partition_colors = np.asarray(
        [
            (49, 79, 160, 255)
            if int(face_id) == dominant_face
            else (_qif_face_color(int(face_id)) if face_id >= 0 else SEMANTIC_COLORS["unmapped"])
            for face_id in qif_face_ids
        ],
        dtype=np.float64,
    ) / 255.0
    semantic_colors = np.asarray(
        [SEMANTIC_COLORS.get(str(value), SEMANTIC_COLORS["unselected"]) for value in semantic_classes],
        dtype=np.float64,
    ) / 255.0

    fig = plt.figure(figsize=(7.2, 3.05))
    grid = fig.add_gridspec(1, 2, wspace=0.02)
    for index, (colors, title) in enumerate(
        (
            (partition_colors, f"a  {partition_label} partition ({summary.get('mapped_partition_face_count', summary['mapped_qif_face_count'])} Faces)"),
            (semantic_colors, f"b  Multi-label PMI/Datum mesh ({summary['semantic_triangle_count']:,} triangles)"),
        )
    ):
        ax = fig.add_subplot(grid[0, index], projection="3d")
        collection = Poly3DCollection(
            polygon_vertices,
            facecolors=colors,
            edgecolors=(0.18, 0.18, 0.18, 0.72),
            linewidths=0.08,
        )
        collection.set_rasterized(True)
        ax.add_collection3d(collection)
        _equal_axes(ax, vertices)
        ax.view_init(elev=27, azim=-38)
        ax.set_title(title, loc="left", fontsize=8, fontweight="bold", pad=2)
    handles = [
        Line2D([0], [0], marker="s", lw=0, markersize=6, markerfacecolor=np.asarray(color) / 255.0, label=label)
        for label, color in (
            ("Dimension", SEMANTIC_COLORS["dimension"]),
            ("GD&T", SEMANTIC_COLORS["gdt"]),
            ("Datum", SEMANTIC_COLORS["datum"]),
            ("Overlap", SEMANTIC_COLORS["gdt_and_datum"]),
            ("Mapped, not selected", SEMANTIC_COLORS["unselected"]),
        )
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.035),
        ncol=5,
        frameon=False,
        fontsize=6.2,
    )
    source_label = "ANSYS SOLID187 surface mesh" if summary["mesh_role"] == "solver_mesh" else "CAD surface-mesh proxy (not ANSYS)"
    mode_label = "AP242-only degraded mode" if summary.get("input_mode") == INPUT_MODE_AP242_ONLY else "QIF nominal semantics"
    fig.suptitle(
        f"{summary['case_id']} — {mode_label} projected to {source_label}",
        y=0.99,
        fontsize=9.2,
        fontweight="bold",
    )
    fig.text(
        0.5,
        0.008,
        "Color in panel a identifies QIF Face partitions; panel b uses semantic classes. No measurement deviation is implied.",
        ha="center",
        fontsize=5.8,
        color="#4D4D4D",
    )
    fig.subplots_adjust(left=0.005, right=0.995, top=0.89, bottom=0.13)
    base = output_dir / "mapped_mesh_result"
    destinations = [base.with_suffix(suffix) for suffix in (".svg", ".pdf", ".png", ".tiff")]
    fig.savefig(destinations[0], bbox_inches="tight")
    fig.savefig(destinations[1], bbox_inches="tight")
    fig.savefig(destinations[2], dpi=600, bbox_inches="tight")
    fig.savefig(destinations[3], dpi=600, bbox_inches="tight")
    paths = [str(destination) for destination in destinations]
    plt.close(fig)
    return paths


def build_solver_semantic_mesh(
    *,
    case_id: str,
    qif_mbd: dict[str, Any],
    crosswalk: dict[str, Any],
    output_dir: Path,
    ansys_dat: Path | str | None = None,
    triangle_face_mapping: Path | str | None = None,
    ap242_mbd: dict[str, Any] | None = None,
    input_mode: str = INPUT_MODE_PAIRED,
) -> dict[str, Any]:
    """Project Feature/Characteristic/Datum semantics onto a triangle mesh.

    When a verified ANSYS DAT and triangle-to-QIF-Face mapping are available
    *and* the run is in paired AP242+QIF mode, they are authoritative for the
    solver-mesh result. AP242-only mode cannot consume that mapping: it is
    QIF-Face indexed. In that degraded mode the AP242 surface tessellation is
    retained as an explicitly labelled nominal proxy.
    """

    output_dir.mkdir(parents=True, exist_ok=True)
    ansys_source = Path(ansys_dat) if ansys_dat else None
    mapping_source = Path(triangle_face_mapping) if triangle_face_mapping else None
    ap242_only = input_mode == INPUT_MODE_AP242_ONLY
    if (
        not ap242_only
        and ansys_source
        and mapping_source
        and ansys_source.is_file()
        and mapping_source.is_file()
    ):
        parsed = parse_ansys_tet10(ansys_source)
        vertices = parsed["vertices"]
        triangles = parsed["triangles"]
        imported = _read_triangle_face_mapping(mapping_source, len(triangles))
        qif_face_ids = imported["triangle_qif_face_ids"]
        owner_ids = imported["triangle_owner_element_ids"]
        residuals = imported["triangle_mapping_residual_mm"]
        ap242_face_ids = np.full(len(triangles), -1, dtype=np.int64)
        mesh_role = "solver_mesh"
        mapping_method = "MATLAB bounded analytic QIF surface assignment imported with full triangle provenance"
        engine = "ANSYS Workbench/MAPDL SOLID187 + MATLAB"
        source_files = {"ansys_dat": str(ansys_source), "triangle_face_mapping": str(mapping_source)}
        solid_element_count = int(len(parsed["elements"]))
        node_count = int(len(parsed["vertices"]))
    else:
        cache = Path(crosswalk["semantic_mesh"]["mesh_cache_path"])
        payload = np.load(cache, allow_pickle=False)
        vertices = np.asarray(payload["vertices"], dtype=np.float64)
        triangles = np.asarray(payload["triangles"], dtype=np.int64)
        qif_face_ids = np.asarray(payload["triangle_qif_face_ids"], dtype=np.int64)
        ap242_face_ids = np.asarray(payload["triangle_ap242_face_ids"], dtype=np.int64)
        owner_ids = np.full(len(triangles), -1, dtype=np.int64)
        residuals = np.full(len(triangles), np.nan, dtype=np.float64)
        mesh_role = "nominal_surface_mesh_proxy"
        mapping_method = "AP242 Face tessellation -> AP242/QIF cross-standard face association"
        engine = "OpenCASCADE nominal surface tessellation (not ANSYS)"
        source_files = {"semantic_mesh_cache": str(cache)}
        solid_element_count = 0
        node_count = int(len(vertices))

    if ap242_only:
        semantics = _semantic_index_ap242(ap242_mbd or {})
        lookup_ids = ap242_face_ids
        partition_ids = ap242_face_ids
        partition_label = "AP242 Face"
    else:
        semantics = _semantic_index(qif_mbd)
        lookup_ids = qif_face_ids
        partition_ids = qif_face_ids
        partition_label = "QIF Face"
    semantic_classes = np.asarray(
        [
            _semantic_class(semantics.get(int(face_id))) if face_id >= 0 else "unmapped"
            for face_id in lookup_ids
        ],
        dtype="U32",
    )
    mapped_ids, mapped_counts = np.unique(partition_ids[partition_ids >= 0], return_counts=True)
    dominant_face = int(mapped_ids[int(np.argmax(mapped_counts))]) if len(mapped_ids) else -1
    partition_colors = np.asarray(
        [
            (49, 79, 160, 255)
            if int(face_id) == dominant_face
            else (_qif_face_color(int(face_id)) if face_id >= 0 else SEMANTIC_COLORS["unmapped"])
            for face_id in partition_ids
        ],
        dtype=np.uint8,
    )
    semantic_colors = np.asarray(
        [SEMANTIC_COLORS.get(str(value), SEMANTIC_COLORS["unselected"]) for value in semantic_classes],
        dtype=np.uint8,
    )

    _export_glb(vertices, triangles, partition_colors, output_dir / "qif_face_partition_mesh.glb", "qif_face_partition")
    _export_glb(vertices, triangles, semantic_colors, output_dir / "pmi_datum_mapped_mesh.glb", "pmi_datum_mapped_mesh")
    np.savez_compressed(
        output_dir / "solver_semantic_mesh.npz",
        vertices=vertices,
        triangles=triangles,
        triangle_qif_face_ids=qif_face_ids,
        triangle_ap242_face_ids=ap242_face_ids,
        triangle_owner_element_ids=owner_ids,
        triangle_mapping_residual_mm=residuals,
        triangle_semantic_class=semantic_classes,
    )

    csv_path = output_dir / "pmi_to_solver_mesh.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as stream:
        fields = [
            "SurfaceTriangle",
            "OwnerSolidElement",
            "AP242FaceId",
            "QIFFaceId",
            "ResidualMm",
            "FeatureIds",
            "CharacteristicIds",
            "CharacteristicCategories",
            "DatumLabels",
            "SemanticClass",
        ]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for index, face_id in enumerate(lookup_ids):
            record = semantics.get(int(face_id), {}) if face_id >= 0 else {}
            writer.writerow(
                {
                    "SurfaceTriangle": index + 1,
                    "OwnerSolidElement": int(owner_ids[index]),
                    "AP242FaceId": int(ap242_face_ids[index]),
                    "QIFFaceId": int(qif_face_ids[index]),
                    "ResidualMm": "" if not np.isfinite(residuals[index]) else f"{residuals[index]:.12g}",
                    "FeatureIds": ";".join(map(str, record.get("feature_ids", []))),
                    "CharacteristicIds": ";".join(map(str, record.get("characteristic_ids", []))),
                    "CharacteristicCategories": ";".join(map(str, record.get("categories", []))),
                    "DatumLabels": ";".join(map(str, record.get("datum_labels", []))),
                    "SemanticClass": str(semantic_classes[index]),
                }
            )

    selected = semantic_classes != "unselected"
    selected &= semantic_classes != "unmapped"
    valid_residuals = residuals[np.isfinite(residuals)]
    summary = {
        "schema": "BIT-QIF-to-Solver-Mesh/1.1",
        "case_id": case_id,
        "status": "completed",
        "input_mode": input_mode,
        "capability_mode": "degraded" if ap242_only else "full",
        "mesh_role": mesh_role,
        "source_engine": engine,
        "mapping_method": (
            "AP242 Face tessellation coloured by AP242 PMI/Datum (QIF absent)"
            if ap242_only
            else mapping_method
        ),
        "source_files": source_files,
        "node_count": node_count,
        "solid_element_count": solid_element_count,
        "exterior_triangle_count": int(len(triangles)),
        "assigned_triangle_count": int(np.sum(lookup_ids >= 0)),
        "unassigned_triangle_count": int(np.sum(lookup_ids < 0)),
        "mapped_qif_face_count": int(len(set(qif_face_ids[qif_face_ids >= 0].tolist()))),
        "mapped_ap242_face_count": int(len(set(ap242_face_ids[ap242_face_ids >= 0].tolist()))),
        "mapped_partition_face_count": int(len(mapped_ids)),
        "semantic_triangle_count": int(np.sum(selected)),
        "semantic_triangle_fraction": round(float(np.mean(selected)), 6),
        "semantic_class_triangle_counts": {
            str(name): int(np.sum(semantic_classes == name))
            for name in sorted(set(semantic_classes.tolist()))
        },
        "median_mapping_residual_mm": (
            round(float(np.median(valid_residuals)), 9) if len(valid_residuals) else None
        ),
        "max_mapping_residual_mm": (
            round(float(np.max(valid_residuals)), 9) if len(valid_residuals) else None
        ),
        "measurement_results_used": False,
        "interpretation_boundary": (
            "AP242-only degraded mode: triangles carry native AP242 Face/PMI/Datum labels. "
            "No QIF quality semantics and no QIF-indexed ANSYS carrier are claimed."
            if ap242_only
            else (
                "This is nominal QIF Feature/Characteristic/Datum association on mesh triangles. "
                "It is not a measured deviation field and is not an SMS validation result."
            )
        ),
        "artifacts": {
            "face_partition_glb": "qif_face_partition_mesh.glb",
            "semantic_mesh_glb": "pmi_datum_mapped_mesh.glb",
            "mesh_cache": "solver_semantic_mesh.npz",
            "mapping_table": "pmi_to_solver_mesh.csv",
            "figure": "figures/mapped_mesh_result.png",
        },
    }
    figure_paths = _save_mapping_figure(
        vertices,
        triangles,
        partition_ids,
        semantic_classes,
        summary,
        output_dir / "figures",
        partition_label=partition_label,
    )
    summary["figure_paths"] = figure_paths
    dump_json(output_dir / "solver_mesh_mapping_summary.json", summary)
    (output_dir / "solver_mesh_figure_contract.json").write_text(
        json.dumps(
            {
                "core_conclusion": (
                    "AP242 PMI/Datum labels are projected to the native tessellation because QIF was not provided."
                    if ap242_only
                    else (
                        "QIF nominal Feature/Characteristic/Datum semantics are traceably projected to "
                        "individual surface triangles before CAPP and SMS reasoning."
                    )
                ),
                "archetype": "paired 3D evidence view",
                "backend": "Python/matplotlib and trimesh",
                "target": "CAD/high-impact manufacturing manuscript",
                "integrity": "all triangles retained; no downsampling; proxy mode explicitly labelled",
                "reviewer_risk": (
                    "QIF Results are absent; semantic selection cannot be interpreted as measured surface error."
                ),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return summary
