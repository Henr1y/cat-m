from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np
import trimesh
from OCC.Core.BRep import BRep_Tool
from OCC.Core.BRepAdaptor import BRepAdaptor_Surface
from OCC.Core.BRepBndLib import brepbndlib_Add
from OCC.Core.BRepGProp import brepgprop_SurfaceProperties
from OCC.Core.BRepMesh import BRepMesh_IncrementalMesh
from OCC.Core.Bnd import Bnd_Box
from OCC.Core.GProp import GProp_GProps
from OCC.Core.GeomAbs import (
    GeomAbs_BezierSurface,
    GeomAbs_BSplineSurface,
    GeomAbs_Cone,
    GeomAbs_Cylinder,
    GeomAbs_OffsetSurface,
    GeomAbs_OtherSurface,
    GeomAbs_Plane,
    GeomAbs_Sphere,
    GeomAbs_SurfaceOfExtrusion,
    GeomAbs_SurfaceOfRevolution,
    GeomAbs_Torus,
)
from OCC.Core.STEPControl import STEPControl_Reader
from OCC.Core.TopAbs import TopAbs_REVERSED
from OCC.Core.TopLoc import TopLoc_Location
from OCC.Core.TopoDS import TopoDS_Solid
from OCC.Extend.TopologyUtils import TopologyExplorer
from trimesh.visual.material import PBRMaterial

from .schemas import FaceDescriptor


SURFACE_TYPES = {
    GeomAbs_Plane: "plane",
    GeomAbs_Cylinder: "cylinder",
    GeomAbs_Cone: "cone",
    GeomAbs_Sphere: "sphere",
    GeomAbs_Torus: "torus",
    GeomAbs_BezierSurface: "bezier",
    GeomAbs_BSplineSurface: "bspline",
    GeomAbs_SurfaceOfRevolution: "revolution",
    GeomAbs_SurfaceOfExtrusion: "extrusion",
    GeomAbs_OffsetSurface: "offset",
    GeomAbs_OtherSurface: "other",
}


def select_manufacturing_solid(shape):
    """Select the single product solid and report excluded presentation geometry.

    AP242 ``OneShape`` is frequently a Compound because semantic/graphic PMI adds
    auxiliary representation items.  AAGNet, the OCC face bridge and every
    downstream face ID must all enumerate the same manufacturing Solid rather
    than every Face exposed by that presentation Compound.
    """

    root_faces = list(TopologyExplorer(shape).faces())
    if isinstance(shape, TopoDS_Solid):
        solid = shape
        selection = "STEPControl_Reader.OneShape is TopoDS_Solid"
    else:
        solids = list(TopologyExplorer(shape).solids())
        if len(solids) != 1:
            raise ValueError(
                "当前 AAGNet 研究范围只支持单实体棱柱零件；"
                f"STEP 顶层模型中检测到 {len(solids)} 个 Solid。"
            )
        solid = solids[0]
        selection = "unique TopoDS_Solid selected from AP242 root Compound"

    solid_faces = list(TopologyExplorer(solid).faces())
    root_positions: list[int] = []
    ambiguous: list[int] = []
    for solid_face_id, solid_face in enumerate(solid_faces):
        matches = [
            root_face_id
            for root_face_id, root_face in enumerate(root_faces)
            if solid_face.IsSame(root_face)
        ]
        if len(matches) == 1:
            root_positions.append(matches[0])
        else:
            ambiguous.append(solid_face_id)

    if ambiguous:
        raise RuntimeError(
            "无法将唯一制造 Solid 的 Face 无歧义地映射回 AP242 顶层表示；"
            f"异常 Solid Face IDs={ambiguous[:20]}"
        )

    selected_root_ids = set(root_positions)
    return solid, {
        "selection": selection,
        "root_face_count": len(root_faces),
        "manufacturing_face_count": len(solid_faces),
        "excluded_non_solid_face_count": max(len(root_faces) - len(solid_faces), 0),
        "solid_face_to_root_face": {
            solid_face_id: root_face_id
            for solid_face_id, root_face_id in enumerate(root_positions)
        },
        "excluded_root_face_ids": [
            root_face_id
            for root_face_id in range(len(root_faces))
            if root_face_id not in selected_root_ids
        ],
        "solid_faces_preserve_root_subsequence": root_positions == sorted(root_positions),
    }


def load_step_shape(step_path: Path | str):
    reader = STEPControl_Reader()
    if reader.ReadFile(str(step_path)) != 1:
        raise ValueError(f"无法读取 STEP: {step_path}")
    reader.TransferRoots()
    solid, _ = select_manufacturing_solid(reader.OneShape())
    return solid


def build_step_face_bridge(step_path: Path | str) -> dict[str, Any]:
    """Map STEP entity labels to the exact face order consumed by AAGNet.

    ``Interface_InterfaceModel.Number`` is not the Part 21 ``#id``.  The
    latter is recovered from ``StringLabel``; using the internal model number
    would silently produce plausible but incorrect PMI/Face associations.
    """

    reader = STEPControl_Reader()
    if reader.ReadFile(str(step_path)) != 1:
        raise ValueError(f"无法读取 STEP：{step_path}")
    reader.TransferRoots()
    root_shape = reader.OneShape()
    shape, solid_selection = select_manufacturing_solid(root_shape)
    transfer = reader.WS().TransferReader()
    model = reader.WS().Model()
    face_to_step: dict[int, int] = {}
    step_to_faces: dict[int, list[int]] = {}
    unresolved: list[int] = []
    for face_id, face in enumerate(TopologyExplorer(shape).faces()):
        entity = transfer.EntityFromShapeResult(face, 1)
        if entity is None:
            unresolved.append(face_id)
            continue
        label = model.StringLabel(entity).ToCString()
        match = re.fullmatch(r"#(\d+)", str(label).strip())
        if not match:
            unresolved.append(face_id)
            continue
        step_id = int(match.group(1))
        face_to_step[face_id] = step_id
        step_to_faces.setdefault(step_id, []).append(face_id)
    face_count = len(list(TopologyExplorer(shape).faces()))
    return {
        "method": "Open CASCADE TransferReader Part21 StringLabel",
        "face_order_contract": (
            "AAGNet gAAG nodes and this bridge both use Open CASCADE "
            "TopologyExplorer order of the same uniquely selected manufacturing Solid"
        ),
        "solid_selection": solid_selection,
        "face_count": face_count,
        "mapped_face_count": len(face_to_step),
        "coverage": round(len(face_to_step) / max(face_count, 1), 6),
        "face_to_step_entity": face_to_step,
        "step_entity_to_faces": step_to_faces,
        "unresolved_face_ids": unresolved,
    }


def _face_bbox(face) -> list[float]:
    box = Bnd_Box()
    brepbndlib_Add(face, box)
    return [round(float(v), 6) for v in box.Get()]


def _direction_xyz(direction) -> list[float]:
    return [
        round(float(direction.X()), 9),
        round(float(direction.Y()), 9),
        round(float(direction.Z()), 9),
    ]


def _point_xyz(point) -> list[float]:
    return [
        round(float(point.X()), 6),
        round(float(point.Y()), 6),
        round(float(point.Z()), 6),
    ]


def _surface_parameters(adaptor: BRepAdaptor_Surface, surface_type: str) -> dict[str, Any]:
    """Expose deterministic analytic-surface evidence for feature consolidation.

    These values do not replace the B-Rep.  They let the manufacturing-feature
    layer test basic claims such as "a hole must contain a cylindrical/conical
    wall" and retain the supporting axis/radius in the JSON audit trail.
    """

    try:
        if surface_type == "plane":
            plane = adaptor.Plane()
            return {
                "normal": _direction_xyz(plane.Axis().Direction()),
                "origin_mm": _point_xyz(plane.Location()),
            }
        if surface_type == "cylinder":
            cylinder = adaptor.Cylinder()
            return {
                "axis": _direction_xyz(cylinder.Axis().Direction()),
                "origin_mm": _point_xyz(cylinder.Location()),
                "radius_mm": round(float(cylinder.Radius()), 6),
            }
        if surface_type == "cone":
            cone = adaptor.Cone()
            return {
                "axis": _direction_xyz(cone.Axis().Direction()),
                "origin_mm": _point_xyz(cone.Location()),
                "reference_radius_mm": round(float(cone.RefRadius()), 6),
                "semi_angle_rad": round(float(cone.SemiAngle()), 9),
            }
        if surface_type == "sphere":
            sphere = adaptor.Sphere()
            return {
                "center_mm": _point_xyz(sphere.Location()),
                "radius_mm": round(float(sphere.Radius()), 6),
            }
        if surface_type == "torus":
            torus = adaptor.Torus()
            return {
                "axis": _direction_xyz(torus.Axis().Direction()),
                "origin_mm": _point_xyz(torus.Location()),
                "major_radius_mm": round(float(torus.MajorRadius()), 6),
                "minor_radius_mm": round(float(torus.MinorRadius()), 6),
            }
    except Exception as exc:
        return {"extraction_error": f"{type(exc).__name__}: {exc}"}
    return {}


def describe_step_faces(step_path: Path | str) -> list[FaceDescriptor]:
    shape = load_step_shape(step_path)
    descriptors: list[FaceDescriptor] = []
    for face_id, face in enumerate(TopologyExplorer(shape).faces()):
        props = GProp_GProps()
        brepgprop_SurfaceProperties(face, props)
        center = props.CentreOfMass()
        adaptor = BRepAdaptor_Surface(face, True)
        surface_type = SURFACE_TYPES.get(adaptor.GetType(), "other")
        bbox = _face_bbox(face)
        dx, dy, dz = (
            max(0.0, bbox[3] - bbox[0]),
            max(0.0, bbox[4] - bbox[1]),
            max(0.0, bbox[5] - bbox[2]),
        )
        sizes = [value for value in (dx, dy, dz) if value > 1e-6]
        if surface_type == "cylinder":
            try:
                sizes.extend([2.0 * float(adaptor.Cylinder().Radius())])
            except Exception:
                pass
        elif surface_type == "sphere":
            try:
                sizes.extend([2.0 * float(adaptor.Sphere().Radius())])
            except Exception:
                pass
        elif surface_type == "torus":
            try:
                torus = adaptor.Torus()
                sizes.extend(
                    [
                        float(torus.MajorRadius()),
                        float(torus.MinorRadius()),
                    ]
                )
            except Exception:
                pass
        descriptors.append(
            FaceDescriptor(
                face_id=face_id,
                surface_type=surface_type,
                area_mm2=round(float(props.Mass()), 6),
                centroid_mm=[
                    round(float(center.X()), 6),
                    round(float(center.Y()), 6),
                    round(float(center.Z()), 6),
                ],
                bbox_mm=bbox,
                characteristic_sizes_mm=sorted(
                    {round(float(value), 6) for value in sizes}
                ),
                surface_parameters=_surface_parameters(adaptor, surface_type),
            )
        )
    return descriptors


def mesh_step_faces(step_path: Path | str) -> tuple[Any, list[trimesh.Trimesh | None]]:
    shape = load_step_shape(step_path)
    mesher = BRepMesh_IncrementalMesh(shape, 0.15, True, 0.35, True)
    mesher.Perform()
    meshes: list[trimesh.Trimesh | None] = []
    for face in TopologyExplorer(shape).faces():
        location = TopLoc_Location()
        triangulation = BRep_Tool.Triangulation(face, location)
        if triangulation is None:
            meshes.append(None)
            continue
        transform = location.Transformation()
        nodes = triangulation.Nodes()
        triangles = triangulation.Triangles()
        vertices = [
            nodes.Value(index).Transformed(transform).Coord()
            for index in range(1, triangulation.NbNodes() + 1)
        ]
        faces = []
        reversed_face = face.Orientation() == TopAbs_REVERSED
        for index in range(1, triangulation.NbTriangles() + 1):
            first, second, third = triangles.Value(index).Get()
            triangle = [first - 1, second - 1, third - 1]
            if reversed_face:
                triangle[1], triangle[2] = triangle[2], triangle[1]
            faces.append(triangle)
        if not vertices or not faces:
            meshes.append(None)
        else:
            meshes.append(
                trimesh.Trimesh(
                    vertices=np.asarray(vertices, dtype=np.float64),
                    faces=np.asarray(faces, dtype=np.int64),
                    process=False,
                )
            )
    return shape, meshes


def _material(color: tuple[int, int, int, int]) -> PBRMaterial:
    return PBRMaterial(
        baseColorFactor=[channel / 255.0 for channel in color],
        metallicFactor=0.05,
        roughnessFactor=0.62,
        doubleSided=True,
    )


def normalize_scene(scene: trimesh.Scene) -> trimesh.Scene:
    bounds = scene.bounds
    if bounds is None:
        return scene
    center = (bounds[0] + bounds[1]) * 0.5
    extent = float(np.max(bounds[1] - bounds[0]))
    if extent > 0:
        scene.apply_translation(-center)
        scene.apply_scale(2.0 / extent)
    return scene


def export_pmi_glb(
    step_path: Path | str,
    face_colors: dict[int, tuple[int, int, int, int]],
    marker_faces: list[int],
    descriptors: list[FaceDescriptor],
    output_path: Path,
) -> Path:
    _, meshes = mesh_step_faces(step_path)
    scene = trimesh.Scene()
    default = (170, 180, 190, 255)
    for face_id, mesh in enumerate(meshes):
        if mesh is None:
            continue
        painted = mesh.copy()
        painted.visual.material = _material(face_colors.get(face_id, default))
        scene.add_geometry(painted, node_name=f"face_{face_id}")

    model_extent = max(
        (
            max(d.bbox_mm[3] - d.bbox_mm[0], d.bbox_mm[4] - d.bbox_mm[1], d.bbox_mm[5] - d.bbox_mm[2])
            for d in descriptors
        ),
        default=1.0,
    )
    marker_radius = max(model_extent * 0.012, 0.15)
    by_id = {item.face_id: item for item in descriptors}
    for face_id in sorted(set(marker_faces)):
        item = by_id.get(face_id)
        if item is None:
            continue
        marker = trimesh.creation.icosphere(subdivisions=2, radius=marker_radius)
        marker.apply_translation(item.centroid_mm)
        marker.visual.material = _material((255, 196, 0, 255))
        scene.add_geometry(marker, node_name=f"pmi_marker_face_{face_id}")

    normalize_scene(scene)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    scene.export(output_path)
    return output_path
