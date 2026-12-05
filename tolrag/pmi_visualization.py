from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import trimesh
from PIL import Image, ImageDraw, ImageFont
from trimesh.visual.material import PBRMaterial
from trimesh.visual.texture import TextureVisuals

from .step_geometry import mesh_step_faces, normalize_scene
from .schemas import FaceDescriptor


PMI_BLUE = "#1747e8"
TARGET_ORANGE = "#ff8a00"
BASE_FACE = "#ecc4d8"
SW_BODY_COLOR = (153, 158, 181, 255)
SW_PMI_TARGET_COLOR = (224, 216, 119, 255)
CATEGORY_FACE_COLORS = {
    "gdt": "#f59aac",
    "dimension": "#a9c7ff",
    "radius": "#cfb4ff",
    "surface_roughness": "#9ce7ed",
    "thread": "#ffd48a",
}
FEATURE_TYPE_COLORS = {
    "through_hole": (72, 187, 120, 255),
    "blind_hole": (39, 174, 96, 255),
    "circular_passage": (44, 184, 169, 255),
    "circular_blind_step": (20, 149, 166, 255),
    "rectangular_pocket": (101, 145, 225, 255),
    "rectangular_passage": (70, 123, 210, 255),
    "rectangular_blind_slot": (84, 110, 207, 255),
    "rectangular_through_slot": (104, 87, 205, 255),
    "chamfer": (247, 190, 61, 255),
    "round": (211, 117, 220, 255),
    "Oring": (229, 107, 170, 255),
    "stock": (205, 211, 219, 255),
}
FEATURE_PALETTE = (
    (83, 163, 223, 255),
    (77, 190, 138, 255),
    (239, 170, 65, 255),
    (187, 112, 214, 255),
    (233, 111, 128, 255),
    (61, 178, 184, 255),
)
GDT_SYMBOLS = {
    "position": "⌖",
    "circularity": "○",
    "roundness": "○",
    "cylindricity": "⌭",
    "flatness": "▱",
    "straightness": "—",
    "parallelism": "∥",
    "perpendicularity": "⊥",
    "angularity": "∠",
    "circular runout": "↗",
    "total runout": "⌰",
    "profile": "⌒",
    "surface profile": "⌒",
    "line profile": "⌒",
}


def _annotation_dict(value: Any) -> dict[str, Any]:
    return value.to_dict() if hasattr(value, "to_dict") else dict(value)


def _informative_dimension(text: str) -> bool:
    stripped = text.strip()
    return len(stripped) >= 3 and (
        any(character.isalpha() for character in stripped)
        or any(character in stripped for character in ".+-Ø⌀RrXx")
    )


def _select_annotations(annotations: list[Any], limit: int = 10) -> list[dict[str, Any]]:
    accepted = [
        _annotation_dict(item)
        for item in annotations
        if _annotation_dict(item).get("mapping_status")
        in {"accepted", "authoritative_ap242"}
        and _annotation_dict(item).get("target_face_ids")
    ]
    priority = {
        "gdt": 0,
        "thread": 1,
        "surface_roughness": 2,
        "radius": 3,
        "dimension": 4,
    }
    accepted.sort(
        key=lambda item: (
            priority.get(item.get("category", ""), 9),
            item.get("source_region_index", 0),
        )
    )
    selected: list[dict[str, Any]] = []
    seen: set[tuple[Any, ...]] = set()
    for item in accepted:
        raw_text = str(item.get("raw_text", "")).strip()
        if item.get("category") == "dimension" and not _informative_dimension(
            raw_text
        ):
            continue
        key = (
            ("ap242", item.get("pmi_id"))
            if item.get("mapping_status") == "authoritative_ap242"
            else (
                item.get("category"),
                raw_text.lower(),
                tuple(item.get("target_face_ids", [])),
            )
        )
        if key in seen:
            continue
        seen.add(key)
        selected.append(item)
        if len(selected) >= limit:
            break

    # Sparse drawings may only contain short nominal dimensions.  Include a
    # few of them after the GD&T callouts instead of returning an empty view.
    if len(selected) < min(4, limit):
        for item in accepted:
            key = (
                ("ap242", item.get("pmi_id"))
                if item.get("mapping_status") == "authoritative_ap242"
                else (
                    item.get("category"),
                    str(item.get("raw_text", "")).strip().lower(),
                    tuple(item.get("target_face_ids", [])),
                )
            )
            if key in seen:
                continue
            seen.add(key)
            selected.append(item)
            if len(selected) >= min(4, limit):
                break
    return selected


def _gdt_text(item: dict[str, Any]) -> str:
    values = item.get("values", {})
    characteristics = values.get("geometric_characteristics", [])
    if isinstance(characteristics, str):
        characteristics = [characteristics]
    characteristic = str(characteristics[0]) if characteristics else "GD&T"
    symbol = GDT_SYMBOLS.get(characteristic.lower(), characteristic)
    tolerances = values.get("tolerances", [])
    if isinstance(tolerances, str):
        tolerances = [tolerances]
    datums = values.get("datum_references", [])
    if isinstance(datums, str):
        datums = [datums]
    cells = [symbol]
    cells.extend(str(value) for value in tolerances if str(value).strip())
    cells.extend(str(value) for value in datums if str(value).strip())
    if len(cells) == 1:
        cells.append(str(item.get("raw_text", "")).strip() or "unparsed")
    return "  |  ".join(cells)


def _dimension_text(item: dict[str, Any]) -> str:
    values = item.get("values", {})
    nominal = values.get("nominal") or {}
    value = nominal.get("value")
    unit = str(nominal.get("unit", "")).strip()
    if value is None:
        return str(item.get("raw_text", "")).strip() or "DIMENSION"

    name = str(item.get("name", "")).strip().lower()
    prefix = "⌀" if "diameter" in name else ("R" if "radius" in name else "")
    text = f"{prefix}{float(value):g}"
    tolerance = values.get("plus_minus_tolerance") or {}
    lower = (tolerance.get("lower") or {}).get("value")
    upper = (tolerance.get("upper") or {}).get("value")
    if lower is not None and upper is not None:
        lower_value = float(lower)
        upper_value = float(upper)
        if abs(abs(lower_value) - abs(upper_value)) <= 1e-12:
            text += f" ±{abs(upper_value):g}"
        else:
            text += f" {lower_value:+g}/{upper_value:+g}"
    if unit:
        text += f" {unit}"
    return text


def _callout_text(item: dict[str, Any]) -> str:
    category = str(item.get("category", "")).lower()
    raw_text = str(item.get("raw_text", "")).strip()
    if category == "gdt":
        first_line = _gdt_text(item)
    elif category == "dimension":
        first_line = _dimension_text(item)
    elif category == "radius":
        first_line = f"RADIUS  |  {raw_text}"
    elif category == "thread":
        first_line = f"THREAD  |  {raw_text}"
    elif category == "surface_roughness":
        first_line = f"SURFACE  |  {raw_text}"
    else:
        first_line = raw_text or category.upper()
    faces = ",".join(map(str, item.get("target_face_ids", [])[:6]))
    if len(item.get("target_face_ids", [])) > 6:
        faces += ",…"
    second_line = (
        f"{item.get('pmi_id', 'PMI')}  ·  "
        f"{item.get('target_feature_id') or ','.join(item.get('target_feature_ids', [])) or 'Face'}  ·  Faces {faces}"
    )
    return f"{first_line}\n{second_line}"


def _annotation_target(
    item: dict[str, Any], descriptors: dict[int, FaceDescriptor]
) -> np.ndarray:
    centers = [
        descriptors[int(face_id)].centroid_mm
        for face_id in item.get("target_face_ids", [])
        if int(face_id) in descriptors
    ]
    if not centers:
        return np.zeros(3, dtype=float)
    return np.asarray(centers, dtype=float).mean(axis=0)


def _feature_color(feature: dict[str, Any], index: int) -> tuple[int, int, int, int]:
    feature_type = str(feature.get("feature_type", "unknown"))
    return FEATURE_TYPE_COLORS.get(
        feature_type,
        FEATURE_PALETTE[index % len(FEATURE_PALETTE)],
    )


def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    candidates = [
        Path("C:/Windows/Fonts/seguisym.ttf"),
        Path("C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf"),
        Path("C:/Windows/Fonts/msyhbd.ttc" if bold else "C:/Windows/Fonts/msyh.ttc"),
    ]
    for candidate in candidates:
        if candidate.is_file():
            try:
                return ImageFont.truetype(str(candidate), size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def _fit_font(
    draw: ImageDraw.ImageDraw,
    text: str,
    max_width: int,
    preferred_size: int,
    minimum_size: int,
    *,
    bold: bool = False,
) -> ImageFont.FreeTypeFont:
    for size in range(preferred_size, minimum_size - 1, -2):
        font = _font(size, bold=bold)
        bounds = draw.textbbox((0, 0), text, font=font)
        if bounds[2] - bounds[0] <= max_width:
            return font
    return _font(minimum_size, bold=bold)


def _label_texture(
    item: dict[str, Any],
    feature_type: str,
    feature_color: tuple[int, int, int, int],
) -> Image.Image:
    """Build a compact SolidWorks-like engineering annotation plate."""
    width, height = 1024, 196
    image = Image.new("RGBA", (width, height), (248, 250, 254, 255))
    draw = ImageDraw.Draw(image)
    blue = (23, 71, 232, 255)
    muted = (63, 78, 110, 255)
    draw.rectangle(
        (4, 4, width - 5, height - 5),
        fill=(248, 250, 254, 255),
        outline=blue,
        width=5,
    )
    draw.rectangle((7, 7, 15, height - 8), fill=feature_color)
    first_line, _ = _callout_text(item).split("\n", 1)
    first_font = _fit_font(
        draw,
        first_line,
        width - 70,
        preferred_size=54,
        minimum_size=30,
        bold=True,
    )
    draw.text((34, 19), first_line, font=first_font, fill=blue)
    draw.line((28, 101, width - 24, 101), fill=(174, 192, 244, 255), width=2)
    trace_label = (
        f"{item.get('pmi_id', 'PMI')}  ·  {feature_type}  ·  semantic STEP face link"
    )
    draw.text((34, 121), trace_label, font=_font(27), fill=muted)
    return image


def _textured_label(
    center: np.ndarray,
    width: float,
    height: float,
    texture: Image.Image,
) -> trimesh.Trimesh:
    """Create independently textured front/back plates with readable text.

    A single ``doubleSided`` textured face is mirrored when viewed from behind.
    Separate vertices let the back plate reverse U coordinates, so the label is
    readable from either side while the saved annotation view opens on +Z.
    """
    half_width = width * 0.5
    half_height = height * 0.5
    epsilon = max(width * 1e-5, 1e-7)
    corners = np.asarray(
        [
            [-half_width, -half_height, 0.0],
            [half_width, -half_height, 0.0],
            [half_width, half_height, 0.0],
            [-half_width, half_height, 0.0],
        ],
        dtype=float,
    )
    front = corners + center + [0.0, 0.0, epsilon]
    back = corners + center + [0.0, 0.0, -epsilon]
    vertices = np.vstack([front, back])
    mesh = trimesh.Trimesh(
        vertices=vertices,
        faces=np.asarray(
            [[0, 1, 2], [0, 2, 3], [4, 6, 5], [4, 7, 6]],
            dtype=np.int64,
        ),
        process=False,
    )
    material = PBRMaterial(
        baseColorFactor=[1.0, 1.0, 1.0, 1.0],
        baseColorTexture=texture,
        metallicFactor=0.0,
        roughnessFactor=1.0,
        doubleSided=False,
        alphaMode="OPAQUE",
    )
    mesh.visual = TextureVisuals(
        uv=np.asarray(
            [
                # Trimesh -> glTF -> Babylon keeps these texture coordinates;
                # V=0 must therefore be assigned to the physical bottom edge.
                # The previous V=1 bottom mapping rendered every PMI label
                # vertically upside-down in Gradio's Babylon viewer.
                [0, 0], [1, 0], [1, 1], [0, 1],
                # Back plate also reverses U so text remains readable after a
                # 180-degree model rotation, while using the corrected V axis.
                [1, 0], [0, 0], [0, 1], [1, 1],
            ],
            dtype=float,
        ),
        material=material,
    )
    return mesh


def _solid_material(color: tuple[int, int, int, int]) -> PBRMaterial:
    return PBRMaterial(
        baseColorFactor=[channel / 255.0 for channel in color],
        metallicFactor=0.02,
        roughnessFactor=0.58,
        doubleSided=True,
    )


def _leader_segment(
    start: np.ndarray,
    end: np.ndarray,
    radius: float,
) -> trimesh.Trimesh | None:
    if float(np.linalg.norm(end - start)) <= 1e-8:
        return None
    mesh = trimesh.creation.cylinder(
        radius=radius,
        sections=12,
        segment=np.asarray([start, end], dtype=float),
    )
    mesh.visual.material = _solid_material((23, 71, 232, 255))
    return mesh


def _arrowhead(
    base: np.ndarray,
    tip: np.ndarray,
    radius: float,
) -> trimesh.Trimesh | None:
    direction = tip - base
    length = float(np.linalg.norm(direction))
    if length <= 1e-8:
        return None
    transform = trimesh.geometry.align_vectors([0.0, 0.0, 1.0], direction)
    if transform is None:
        return None
    transform[:3, 3] = base
    mesh = trimesh.creation.cone(
        radius=radius,
        height=length,
        sections=18,
        transform=transform,
    )
    mesh.visual.material = _solid_material((23, 71, 232, 255))
    return mesh


def export_interactive_pmi_glb(
    step_path: Path | str,
    annotations: list[Any],
    features: list[dict[str, Any]],
    descriptors: list[FaceDescriptor],
    output_path: Path,
    limit: int = 24,
) -> tuple[Path, dict[str, Any]]:
    """Embed graphical PMI and AAGNet feature semantics in one rotatable GLB."""
    _, meshes = mesh_step_faces(step_path)
    descriptor_map = {item.face_id: item for item in descriptors}
    selected = _select_annotations(annotations, limit=limit)
    feature_map = {
        str(feature.get("feature_id")): feature for feature in features
    }

    feature_colors: dict[str, tuple[int, int, int, int]] = {}
    face_features: dict[int, str] = {}
    for index, feature in enumerate(features):
        feature_id = str(feature.get("feature_id"))
        color = _feature_color(feature, index)
        feature_colors[feature_id] = color
        for face_id in feature.get("face_ids", []):
            face_features[int(face_id)] = feature_id

    scene = trimesh.Scene()
    all_vertices: list[np.ndarray] = []
    default_color = SW_BODY_COLOR
    pmi_target_faces = {
        int(face_id)
        for item in selected
        for face_id in item.get("target_face_ids", [])
    }
    for face_id, mesh in enumerate(meshes):
        if mesh is None:
            continue
        all_vertices.append(np.asarray(mesh.vertices, dtype=float))
        feature_id = face_features.get(face_id)
        color = SW_PMI_TARGET_COLOR if face_id in pmi_target_faces else default_color
        painted = mesh.copy()
        painted.visual.material = _solid_material(color)
        suffix = feature_id or "unassigned"
        scene.add_geometry(
            painted,
            node_name=f"brep_face_{face_id}__feature_{suffix}",
        )

    if all_vertices:
        vertices = np.vstack(all_vertices)
        minimum = vertices.min(axis=0)
        maximum = vertices.max(axis=0)
    else:
        minimum = np.asarray([-1.0, -1.0, -1.0], dtype=float)
        maximum = np.asarray([1.0, 1.0, 1.0], dtype=float)
    center = (minimum + maximum) * 0.5
    extent = max(float(np.max(maximum - minimum)), 1.0)
    label_width = 0.34 * extent
    label_height = 0.066 * extent
    label_z = maximum[2] + 0.14 * extent
    leader_radius = max(0.0022 * extent, 0.03)
    marker_radius = max(0.009 * extent, 0.10)
    arrow_length = max(0.026 * extent, 0.20)

    positioned: list[tuple[dict[str, Any], np.ndarray]] = [
        (item, _annotation_target(item, descriptor_map)) for item in selected
    ]
    left = sorted(
        [entry for entry in positioned if entry[1][0] <= center[0]],
        key=lambda entry: entry[1][1],
        reverse=True,
    )
    right = sorted(
        [entry for entry in positioned if entry[1][0] > center[0]],
        key=lambda entry: entry[1][1],
        reverse=True,
    )
    while len(left) > len(right) + 1:
        right.append(left.pop())
    while len(right) > len(left) + 1:
        left.append(right.pop())

    graphical_ids: list[str] = []

    def add_side(
        entries: list[tuple[dict[str, Any], np.ndarray]],
        side: str,
    ) -> None:
        if not entries:
            return
        y_padding = 0.10 * extent
        y_positions = np.linspace(
            maximum[1] + y_padding,
            minimum[1] - y_padding,
            len(entries),
        )
        side_sign = -1.0 if side == "left" else 1.0
        label_x = (
            minimum[0] - 0.06 * extent - label_width * 0.5
            if side == "left"
            else maximum[0] + 0.06 * extent + label_width * 0.5
        )
        for (item, target), label_y in zip(entries, y_positions):
            pmi_id = str(item.get("pmi_id", "PMI"))
            target_feature_ids = item.get("target_feature_ids", [])
            feature_id = str(
                item.get("target_feature_id")
                or ",".join(target_feature_ids)
                or "unassigned"
            )
            feature = feature_map.get(
                item.get("target_feature_id")
                or (target_feature_ids[0] if target_feature_ids else ""),
                {},
            )
            feature_type = str(feature.get("feature_type", "unknown"))
            feature_color = feature_colors.get(feature_id, default_color)
            label_center = np.asarray([label_x, label_y, label_z], dtype=float)
            label = _textured_label(
                label_center,
                label_width,
                label_height,
                _label_texture(item, feature_type, feature_color),
            )
            scene.add_geometry(
                label,
                node_name=f"graphical_pmi_{pmi_id}__label__feature_{feature_id}",
            )

            label_edge = label_center.copy()
            label_edge[0] -= side_sign * label_width * 0.5
            elbow = np.asarray([target[0], label_y, label_z], dtype=float)
            direction = target - elbow
            direction_norm = float(np.linalg.norm(direction))
            if direction_norm > arrow_length:
                arrow_base = target - direction / direction_norm * arrow_length
            else:
                arrow_base = elbow
            segments = ((label_edge, elbow), (elbow, arrow_base))
            for segment_index, (start, end) in enumerate(segments):
                leader = _leader_segment(start, end, leader_radius)
                if leader is not None:
                    scene.add_geometry(
                        leader,
                        node_name=(
                            f"graphical_pmi_{pmi_id}__leader_{segment_index}"
                        ),
                    )
            arrow = _arrowhead(
                arrow_base,
                target,
                radius=leader_radius * 3.2,
            )
            if arrow is not None:
                scene.add_geometry(
                    arrow,
                    node_name=f"graphical_pmi_{pmi_id}__arrow",
                )
            marker = trimesh.creation.icosphere(
                subdivisions=2,
                radius=marker_radius,
            )
            marker.apply_translation(target)
            marker.visual.material = _solid_material((255, 138, 0, 255))
            scene.add_geometry(
                marker,
                node_name=(
                    f"graphical_pmi_{pmi_id}__target__feature_{feature_id}"
                ),
            )
            graphical_ids.append(pmi_id)

    add_side(left, "left")
    add_side(right, "right")

    normalize_scene(scene)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    scene.export(output_path)
    annotation_view = {
        "id": "MBD_0",
        "name": "Main graphical PMI annotation view",
        "artifact": output_path.name,
        "view_direction": [0.0, 0.0, -1.0],
        "up_direction": [0.0, 1.0, 0.0],
        "style": "SolidWorks-inspired MBD annotation view",
        "label_readability": "independent front/back UV; no mirrored back-face text",
        "displayed_pmi_ids": graphical_ids,
        "graphical_elements": [
            "textured_label_plane",
            "leader_line",
            "arrowhead",
            "target_marker",
            "feature_face_color",
        ],
        "association": "AP242 PMI ID -> STEP Entity -> OCC/AAGNet Face ID -> accepted feature",
        "feature_color_legend": {
            feature_id: {
                "feature_type": str(feature_map.get(feature_id, {}).get("feature_type", "unknown")),
                "rgba": list(color),
            }
            for feature_id, color in feature_colors.items()
        },
    }
    return output_path, annotation_view


def export_annotated_pmi_view(
    step_path: Path | str,
    annotations: list[Any],
    descriptors: list[FaceDescriptor],
    output_path: Path,
    title: str | None = None,
) -> Path:
    """Render a NIST-style 3D MBD sheet with semantic PMI callouts."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import proj3d
    from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection

    _, meshes = mesh_step_faces(step_path)
    descriptor_map = {item.face_id: item for item in descriptors}
    selected = _select_annotations(annotations)
    highlighted_faces: dict[int, str] = {}
    for item in selected:
        color = CATEGORY_FACE_COLORS.get(item.get("category", ""), "#f4b1c0")
        for face_id in item.get("target_face_ids", []):
            highlighted_faces[int(face_id)] = color

    fig = plt.figure(figsize=(15.5, 9.5), dpi=160, facecolor="white")
    ax = fig.add_subplot(111, projection="3d")
    ax.set_facecolor("white")
    all_vertices: list[np.ndarray] = []
    for face_id, mesh in enumerate(meshes):
        if mesh is None:
            continue
        vertices = np.asarray(mesh.vertices, dtype=float)
        all_vertices.append(vertices)
        polygons = vertices[np.asarray(mesh.faces, dtype=int)]
        collection = Poly3DCollection(
            polygons,
            facecolor=highlighted_faces.get(face_id, BASE_FACE),
            edgecolor="none",
            linewidth=0.0,
            alpha=0.96,
        )
        ax.add_collection3d(collection)
        # Show B-Rep face boundaries without exposing every tessellation
        # triangle.  Edges used by only one triangle are the boundary of this
        # individual topological face.
        sorted_edges = np.sort(np.asarray(mesh.edges, dtype=int), axis=1)
        boundary_edges, counts = np.unique(
            sorted_edges, axis=0, return_counts=True
        )
        boundary_edges = boundary_edges[counts == 1]
        if len(boundary_edges):
            ax.add_collection3d(
                Line3DCollection(
                    vertices[boundary_edges],
                    colors="#303744",
                    linewidths=0.42,
                    alpha=0.88,
                )
            )

    if all_vertices:
        vertices = np.vstack(all_vertices)
        minimum = vertices.min(axis=0)
        maximum = vertices.max(axis=0)
    else:
        minimum = np.asarray([-1.0, -1.0, -1.0])
        maximum = np.asarray([1.0, 1.0, 1.0])
    center = (minimum + maximum) * 0.5
    ranges = np.maximum(maximum - minimum, 1e-6)
    extent = float(ranges.max())
    padding = extent * 0.10
    ax.set_xlim(center[0] - extent * 0.58 - padding, center[0] + extent * 0.58 + padding)
    ax.set_ylim(center[1] - extent * 0.58 - padding, center[1] + extent * 0.58 + padding)
    ax.set_zlim(center[2] - extent * 0.42, center[2] + extent * 0.62)
    ax.set_box_aspect((1.25, 1.0, 0.84), zoom=1.18)
    ax.view_init(elev=34, azim=-48)
    ax.set_axis_off()

    display_title = title or "PMI / MBD Annotated View"
    fig.text(
        0.025,
        0.955,
        display_title,
        color="#1f6d3a",
        fontsize=22,
        fontweight="semibold",
        ha="left",
        va="top",
    )
    fig.text(
        0.027,
        0.912,
        "Semantic PMI mapped to STEP B-Rep faces · blue leaders show the "
        "annotation-to-face association",
        color=PMI_BLUE,
        fontsize=10,
        ha="left",
        va="top",
    )

    fig.canvas.draw()
    projected: list[tuple[dict[str, Any], np.ndarray, float, float]] = []
    for item in selected:
        target = _annotation_target(item, descriptor_map)
        x2d, y2d, _ = proj3d.proj_transform(*target, ax.get_proj())
        projected.append((item, target, float(x2d), float(y2d)))

    left = sorted(
        [entry for entry in projected if entry[2] < 0],
        key=lambda entry: entry[3],
        reverse=True,
    )
    right = sorted(
        [entry for entry in projected if entry[2] >= 0],
        key=lambda entry: entry[3],
        reverse=True,
    )
    # Balance pathological views where all target faces project to one side.
    while len(left) > len(right) + 2:
        right.append(left.pop())
    while len(right) > len(left) + 2:
        left.append(right.pop())

    def add_side(entries, x_fraction: float) -> None:
        if not entries:
            return
        y_positions = np.linspace(0.82, 0.16, len(entries))
        for (item, target, x2d, y2d), y_fraction in zip(entries, y_positions):
            ax.scatter(
                [target[0]],
                [target[1]],
                [target[2]],
                color=TARGET_ORANGE,
                s=25,
                depthshade=False,
                zorder=20,
            )
            ax.annotate(
                _callout_text(item),
                xy=(x2d, y2d),
                xycoords="data",
                xytext=(x_fraction, float(y_fraction)),
                textcoords=ax.transAxes,
                color=PMI_BLUE,
                fontsize=8.6,
                fontweight="semibold",
                ha="left",
                va="center",
                linespacing=1.35,
                bbox={
                    "boxstyle": "square,pad=0.32",
                    "fc": "white",
                    "ec": PMI_BLUE,
                    "lw": 0.9,
                    "alpha": 0.96,
                },
                arrowprops={
                    "arrowstyle": "-|>",
                    "color": PMI_BLUE,
                    "lw": 1.0,
                    "shrinkA": 2,
                    "shrinkB": 2,
                    "connectionstyle": "angle3",
                },
                annotation_clip=False,
                zorder=30,
            )

    add_side(left, 0.015)
    add_side(right, 0.72)

    if not selected:
        fig.text(
            0.5,
            0.08,
            "No accepted PMI-to-face association. Review the mapping audit table.",
            ha="center",
            color="#b42318",
            fontsize=12,
        )
    else:
        fig.text(
            0.025,
            0.035,
            f"Displayed {len(selected)} accepted semantic PMI callouts. "
            "All mappings and candidates remain available in mbd_pmi.json.",
            color="#4b5563",
            fontsize=9,
            ha="left",
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    return output_path
