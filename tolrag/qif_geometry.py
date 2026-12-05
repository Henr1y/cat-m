from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import trimesh
from defusedxml import ElementTree as SafeET
from scipy.interpolate import BSpline

from .qif_parser import _primary_units, _to_mm, local_name


FEATURE_COLORS = {
    "through_hole": [38, 132, 255, 255],
    "blind_hole": [82, 102, 230, 255],
    "rectangular_through_slot": [245, 146, 35, 255],
    "rectangular_blind_slot": [235, 91, 52, 255],
    "planar_face": [35, 171, 116, 255],
    "external_cylinder": [160, 91, 210, 255],
    "width_feature": [236, 78, 145, 255],
    "conical_surface": [232, 193, 52, 255],
    "spherical_surface": [19, 164, 184, 255],
    "toroidal_surface": [143, 196, 59, 255],
    "composite_surface": [102, 116, 138, 255],
}


def _first(node: Any, name: str) -> Any | None:
    return next((item for item in node.iter() if local_name(item) == name), None)


def _text(node: Any, name: str, default: str = "") -> str:
    item = _first(node, name)
    return ((item.text or "").strip() if item is not None else default)


def _numbers(text: Any) -> np.ndarray:
    if text is None:
        return np.empty(0, dtype=float)
    return np.fromstring(str(text).replace(",", " "), sep=" ", dtype=float)


def _vector(node: Any, name: str, default: list[float]) -> np.ndarray:
    values = _numbers(_text(node, name))
    return values[:3] if len(values) >= 3 else np.asarray(default, dtype=float)


def _normalize(vector: np.ndarray, fallback: list[float] | None = None) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    if norm < 1e-12:
        return np.asarray(fallback or [0.0, 0.0, 1.0], dtype=float)
    return vector / norm


def _reference_id(node: Any, container: str) -> int | None:
    parent = _first(node, container)
    if parent is None:
        return None
    candidate = next((item for item in parent.iter() if local_name(item) == "Id"), None)
    value = (candidate.text or "").strip() if candidate is not None else ""
    return int(value) if value.isdigit() else None


def _ids(node: Any, container: str) -> list[int]:
    parent = _first(node, container)
    if parent is None:
        return []
    return [
        int((item.text or "").strip())
        for item in parent.iter()
        if local_name(item) == "Id" and (item.text or "").strip().isdigit()
    ]


def _curve12_points(curve: Any, samples: int = 24) -> np.ndarray:
    qif_type = local_name(curve)
    core = next(iter(curve), curve)
    if qif_type == "Segment12":
        start = _numbers(_text(core, "StartPoint"))[:2]
        end = _numbers(_text(core, "EndPoint"))[:2]
        return np.vstack([start, end]) if len(start) == 2 and len(end) == 2 else np.empty((0, 2))
    if qif_type != "Nurbs12":
        return np.empty((0, 2))

    order_text = _text(core, "Order", "2")
    order = max(2, int(float(order_text)))
    knots = _numbers(_text(core, "Knots"))
    cps_flat = _numbers(_text(core, "CPs"))
    if len(cps_flat) < 4 or len(cps_flat) % 2:
        return np.empty((0, 2))
    cps = cps_flat.reshape(-1, 2)
    degree = order - 1
    expected = len(cps) + order
    if len(knots) != expected:
        return np.empty((0, 2))
    domain = _numbers(core.attrib.get("domain", ""))
    start = float(domain[0]) if len(domain) >= 2 else float(knots[degree])
    end = float(domain[1]) if len(domain) >= 2 else float(knots[-degree - 1])
    parameters = np.linspace(start, end, samples)
    weights = _numbers(_text(core, "Weights"))
    try:
        if len(weights) == len(cps):
            numerator = BSpline(knots, cps * weights[:, None], degree)(parameters)
            denominator = BSpline(knots, weights, degree)(parameters)
            return numerator / np.maximum(denominator[:, None], 1e-12)
        return BSpline(knots, cps, degree)(parameters)
    except Exception:
        return np.empty((0, 2))


def _deduplicate_polyline(points: np.ndarray) -> np.ndarray:
    if len(points) < 2:
        return points
    keep = np.ones(len(points), dtype=bool)
    keep[1:] = np.linalg.norm(np.diff(points, axis=0), axis=1) > 1e-9
    points = points[keep]
    if len(points) > 2 and np.linalg.norm(points[0] - points[-1]) < 1e-8:
        points = points[:-1]
    return points


def _polygon_area(points: np.ndarray) -> float:
    if len(points) < 3:
        return 0.0
    x, y = points[:, 0], points[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - y * np.roll(x, -1)))


def _triangulate_uv(loops: list[tuple[str, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
    """Constrained CAD tessellation of the polygonal parameter trim.

    Preserve inner wires and outer boundaries, then refine only inside existing
    triangles. Unconstrained Delaunay plus probe removal can leave missing strips.
    NURBS boundary sampling remains the declared 24-point approximation.
    """
    from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakePolygon, BRepBuilderAPI_MakeFace
    from OCC.Core.BRepCheck import BRepCheck_Analyzer
    from OCC.Core.BRepMesh import BRepMesh_IncrementalMesh
    from OCC.Core.BRep import BRep_Tool
    from OCC.Core.TopLoc import TopLoc_Location
    from OCC.Core.gp import gp_Pnt
    usable = [(form, _deduplicate_polyline(points)) for form, points in loops if len(points) >= 3]
    if not usable:
        return np.empty((0, 2)), np.empty((0, 3), dtype=int)
    outer_candidates = [item for item in usable if item[0].upper() == "OUTER"] or usable
    outer = max(outer_candidates, key=lambda item: abs(_polygon_area(item[1])))[1]
    holes = [points for form, points in usable if form.upper() != "OUTER"]
    span = np.ptp(outer, axis=0)
    if float(np.max(span)) < 1e-12:
        return np.empty((0, 2)), np.empty((0, 3), dtype=int)
    def wire(points, positive):
        if (_polygon_area(points)>0) != positive:
            points=points[::-1]
        builder=BRepBuilderAPI_MakePolygon()
        for u,v in points:builder.Add(gp_Pnt(float(u),float(v),0.))
        builder.Close()
        if not builder.IsDone():raise ValueError('Invalid parameter boundary wire')
        return builder.Wire()
    try:
        builder=BRepBuilderAPI_MakeFace(wire(outer,True))
        for hole in holes:builder.Add(wire(hole,False))
        face=builder.Face()
        if not BRepCheck_Analyzer(face).IsValid():
            return np.empty((0, 2)), np.empty((0, 3), dtype=int)
        mesher=BRepMesh_IncrementalMesh(face,1e-6,False,0.3,False);mesher.Perform()
        tri=BRep_Tool.Triangulation(face,TopLoc_Location())
        if tri is None:return np.empty((0, 2)), np.empty((0, 3), dtype=int)
        nodes=tri.Nodes();indices=tri.Triangles()
        points=np.array([nodes.Value(i).Coord() for i in range(1,tri.NbNodes()+1)])
        triangles=np.array([indices.Value(i).Get() for i in range(1,tri.NbTriangles()+1)],dtype=int)-1
        points,triangles=trimesh.remesh.subdivide_to_size(points,triangles,max_edge=float(np.max(span))/12,max_iter=6)
        return points[:,:2],triangles
    except (ValueError,RuntimeError):
        return np.empty((0, 2)), np.empty((0, 3), dtype=int)


def _segment_revolution_frame(surface: Any):
    """Exact straight-generatrix revolution; QIF u is curve, v is angle."""
    core = next(iter(surface), surface)
    generatrix = _first(core, 'Generatrix')
    if generatrix is None or len(generatrix) != 1 or local_name(generatrix[0]) != 'Segment13Core':
        raise ValueError('Only a straight segment generatrix is supported for Revolution23')
    segment = generatrix[0]
    for node, field in [(segment, 'StartPoint'), (segment, 'EndPoint'),
                        (core, 'AxisPoint'), (core, 'Direction')]:
        values = _numbers(_text(node, field))
        if len(values) != 3 or not np.isfinite(values).all():
            raise ValueError(f'Missing or invalid revolution {field}')
    if np.linalg.norm(_numbers(_text(core, 'Direction'))) < 1e-12:
        raise ValueError('Revolution axis must be nonzero')
    start = _vector(segment, 'StartPoint', [0, 0, 0])
    end = _vector(segment, 'EndPoint', [0, 0, 0])
    origin = _vector(core, 'AxisPoint', [0, 0, 0])
    axis = _normalize(_vector(core, 'Direction', [0, 0, 1]))
    domain = _numbers(segment.attrib.get('domain', '0 1'))
    if len(domain) != 2 or domain[1] <= domain[0]:
        raise ValueError('Invalid revolution generatrix domain')
    return start, end, origin, axis, domain


def _surface_xyz(surface: Any, uv: np.ndarray) -> np.ndarray:
    qif_type = local_name(surface)
    core = next(iter(surface), surface)
    u = uv[:, 0]
    v = uv[:, 1]
    if qif_type == 'Revolution23':
        start, end, origin, axis, domain = _segment_revolution_frame(surface)
        points = start + ((u-domain[0])/(domain[1]-domain[0]))[:, None]*(end-start)
        relative = points-origin
        axial = (relative@axis)[:, None]*axis
        radial = relative-axial
        # Rodrigues rotation about the declared QIF axis. Do not swap u/v.
        return origin+axial+np.cos(v)[:, None]*radial+np.sin(v)[:, None]*np.cross(axis,radial)
    if qif_type == "Plane23":
        origin = _vector(core, "Origin", [0, 0, 0])
        dir_u = _vector(core, "DirU", [1, 0, 0])
        dir_v = _vector(core, "DirV", [0, 1, 0])
        scale_u = float(core.attrib.get("scaleU", "1"))
        scale_v = float(core.attrib.get("scaleV", "1"))
        return (
            origin
            + (u * scale_u)[:, None] * dir_u
            + (v * scale_v)[:, None] * dir_v
        )

    if qif_type in {"Cylinder23", "Cone23"}:
        origin = _vector(core, "AxisPoint", [0, 0, 0])
        axis = _normalize(_vector(core, "Direction", [0, 0, 1]))
        prime = _normalize(_vector(core, "DirBeg", [1, 0, 0]))
        side = _normalize(np.cross(axis, prime), [0, 1, 0])
        scale_v = float(core.attrib.get("scaleV", "1"))
        scale_u = float(core.attrib.get("scaleU", "1"))
        angle = u * scale_u
        axial = v * scale_v
        if qif_type == "Cylinder23":
            radius = np.full(len(uv), float(_text(core, "Diameter", "1")) * 0.5)
        else:
            bottom = float(_text(core, "DiameterBottom", "0")) * 0.5
            top = float(_text(core, "DiameterTop", "1")) * 0.5
            length = max(float(_text(core, "Length", "1")), 1e-12)
            radius = bottom + (top - bottom) * axial / length
        radial = np.cos(angle)[:, None] * prime + np.sin(angle)[:, None] * side
        return origin + axial[:, None] * axis + radius[:, None] * radial

    if qif_type == "Sphere23":
        center = _vector(core, "Location", [0, 0, 0])
        north = _normalize(_vector(core, "DirNorthPole", [0, 0, 1]))
        prime = _normalize(_vector(core, "DirMeridianPrime", [1, 0, 0]))
        east = _normalize(np.cross(north, prime), [0, 1, 0])
        longitude = u * float(core.attrib.get("scaleU", "1"))
        latitude = v * float(core.attrib.get("scaleV", "1"))
        radius = float(_text(core, "Diameter", "1")) * 0.5
        equator = np.cos(longitude)[:, None] * prime + np.sin(longitude)[:, None] * east
        return center + radius * (
            np.cos(latitude)[:, None] * equator + np.sin(latitude)[:, None] * north
        )

    if qif_type == "Torus23":
        center = _vector(core, "AxisPoint", [0, 0, 0])
        axis = _normalize(_vector(core, "Direction", [0, 0, 1]))
        prime = _normalize(_vector(core, "DirMeridianPrime", [1, 0, 0]))
        side = _normalize(np.cross(axis, prime), [0, 1, 0])
        longitude = u * float(core.attrib.get("scaleU", "1"))
        latitude = v * float(core.attrib.get("scaleV", "1"))
        major = float(_text(core, "DiameterMajor", "2")) * 0.5
        minor = float(_text(core, "DiameterMinor", "1")) * 0.5
        radial = np.cos(longitude)[:, None] * prime + np.sin(longitude)[:, None] * side
        return center + (major + minor * np.cos(latitude))[:, None] * radial + (
            minor * np.sin(latitude)
        )[:, None] * axis

    return np.column_stack([u, v, np.zeros(len(uv))])


def _fallback_domain(surface: Any) -> np.ndarray:
    core = next(iter(surface), surface)
    qif_type = local_name(surface)
    domain_u = _numbers(core.attrib.get("domainU", ""))
    domain_v = _numbers(core.attrib.get("domainV", ""))
    if qif_type == 'Revolution23':
        _, _, _, _, domain_u = _segment_revolution_frame(surface)
        domain_v = _numbers(core.attrib.get('angle', ''))
    if qif_type in {"Cylinder23", "Cone23"}:
        domain_u = _numbers(_text(core, "DomainAngle", "0 6.283185307"))
        scale_v = max(abs(float(core.attrib.get("scaleV", "1"))), 1e-12)
        domain_v = np.asarray([0.0, float(_text(core, "Length", "1")) / scale_v])
    elif qif_type in {"Sphere23", "Torus23"}:
        domain_u = _numbers(_text(core, "DomainLongitude", "0 6.283185307"))
        domain_v = _numbers(_text(core, "DomainLatitude", "-1.570796 1.570796"))
    if len(domain_u) < 2:
        domain_u = np.asarray([-1.0, 1.0])
    if len(domain_v) < 2:
        domain_v = np.asarray([-1.0, 1.0])
    return np.asarray(
        [
            [domain_u[0], domain_v[0]],
            [domain_u[1], domain_v[0]],
            [domain_u[1], domain_v[1]],
            [domain_u[0], domain_v[1]],
        ],
        dtype=float,
    )


def _orient_trim_points(points, surface, oriented, by_id):
    """Align a parameter curve to directed topology using actual 3D endpoints.

    Exporters may already orient Curve12 for the coedge. Blindly reversing it
    again from EdgeOriented creates self-crossing boundaries (public Block).
    """
    turned = oriented is not None and oriented.attrib.get('turned', 'false').lower() in {'true', '1'}
    try:
        edge = by_id[int(_text(oriented, 'Id'))]
        coordinates = []
        for name in ['VertexBeg', 'VertexEnd']:
            vertex = by_id[_reference_id(edge, name)]
            point = by_id[_reference_id(vertex, 'Point')]
            coordinates.append(_numbers(_text(point, 'XYZ')))
        expected = np.array(coordinates[::-1] if turned else coordinates)
        actual = _surface_xyz(surface, points[[0, -1]])
        if np.linalg.norm(expected[0]-expected[1]) < 1e-9:
            return points  # closed curve: endpoints cannot determine winding
        direct = np.linalg.norm(actual-expected, axis=1).sum()
        reverse = np.linalg.norm(actual[::-1]-expected, axis=1).sum()
        tolerance = 1e-5*max(1.,np.linalg.norm(expected[0]-expected[1]))
        if min(direct, reverse) <= tolerance:
            return points if direct <= reverse else points[::-1]
    except (KeyError, TypeError, ValueError, IndexError):
        pass
    return points[::-1] if turned else points


def build_qif_geometry(qif_path: Path | str, mbd: dict[str, Any], output_dir: Path) -> dict[str, Any]:
    root = SafeET.parse(qif_path).getroot()
    length_scale_to_mm = _to_mm(1.0, _primary_units(root)["linear"])
    by_id = {
        int(item.attrib["id"]): item
        for item in root.iter()
        if item.attrib.get("id", "").isdigit()
    }
    curves = {key: value for key, value in by_id.items() if local_name(value) in {"Segment12", "Nurbs12"}}
    surfaces = {key: value for key, value in by_id.items() if local_name(value).endswith("23")}
    loops_by_id = {key: value for key, value in by_id.items() if local_name(value) == "Loop"}
    feature_by_face: dict[int, str] = {}
    for feature in mbd.get("machining_features", []):
        for face_id in feature.get("face_ids", []):
            feature_by_face.setdefault(int(face_id), feature.get("feature_type", "qif_feature"))

    all_vertices: list[np.ndarray] = []
    all_triangles: list[np.ndarray] = []
    triangle_face_ids: list[np.ndarray] = []
    vertex_face_ids: list[np.ndarray] = []
    face_colors: list[np.ndarray] = []
    warnings: list[str] = []
    approximate_face_ids: set[int] = set()
    offset = 0
    for face_record in mbd.get("faces", []):
        face_id = int(face_record["face_id"])
        surface_id = face_record.get("surface_id")
        surface = surfaces.get(int(surface_id)) if surface_id is not None else None
        if surface is None:
            warnings.append(f"Face {face_id}: 缺少 Surface {surface_id}")
            approximate_face_ids.add(face_id)
            continue
        loops: list[tuple[str, np.ndarray]] = []
        for loop_id in face_record.get("loop_ids", []):
            loop = loops_by_id.get(int(loop_id))
            if loop is None:
                continue
            pieces: list[np.ndarray] = []
            coedges = _first(loop, "CoEdges")
            for coedge in list(coedges) if coedges is not None else []:
                curve_id = _reference_id(coedge, "Curve12")
                points = _curve12_points(curves[curve_id]) if curve_id in curves else np.empty((0, 2))
                oriented = _first(coedge, "EdgeOriented")
                if len(points):
                    points = _orient_trim_points(points, surface, oriented, by_id)
                if len(points):
                    pieces.append(points[:-1] if len(points) > 1 else points)
            if pieces:
                loops.append((loop.attrib.get("form", "OUTER"), np.vstack(pieces)))
        if loops:
            uv, triangles = _triangulate_uv(loops)
        else:
            uv = _fallback_domain(surface)
            triangles = np.asarray([[0, 1, 2], [0, 2, 3]], dtype=int)
            warnings.append(f"Face {face_id}: 未找到参数边界，使用曲面定义域近似")
            approximate_face_ids.add(face_id)
        if len(uv) < 3 or len(triangles) == 0:
            uv = _fallback_domain(surface)
            triangles = np.asarray([[0, 1, 2], [0, 2, 3]], dtype=int)
            warnings.append(f"Face {face_id}: 参数域三角化失败，使用曲面定义域近似")
            approximate_face_ids.add(face_id)
        if local_name(surface) not in {"Plane23", "Cylinder23", "Cone23", "Sphere23", "Torus23", "Revolution23"}:
            warnings.append(
                f"Face {face_id}: {local_name(surface)} 尚无解析重建器，几何仅用于低置信度候选"
            )
            approximate_face_ids.add(face_id)
        xyz = _surface_xyz(surface, uv) * length_scale_to_mm
        valid = np.isfinite(xyz).all(axis=1)
        if not valid.all():
            remap = np.full(len(valid), -1, dtype=int)
            remap[valid] = np.arange(np.count_nonzero(valid))
            keep = valid[triangles].all(axis=1)
            triangles = remap[triangles[keep]]
            xyz = xyz[valid]
        if face_record.get("turned"):
            triangles = triangles[:, [0, 2, 1]]
        all_vertices.append(xyz)
        all_triangles.append(triangles + offset)
        triangle_face_ids.append(np.full(len(triangles), face_id, dtype=np.int64))
        vertex_face_ids.append(np.full(len(xyz), face_id, dtype=np.int64))
        color = FEATURE_COLORS.get(feature_by_face.get(face_id, ""), [176, 190, 184, 255])
        face_colors.append(np.tile(np.asarray(color, dtype=np.uint8), (len(triangles), 1)))
        offset += len(xyz)

    if not all_vertices:
        raise ValueError("QIF 中没有可重建的解析曲面")
    vertices = np.vstack(all_vertices)
    triangles = np.vstack(all_triangles)
    triangle_ids = np.concatenate(triangle_face_ids)
    vertex_ids = np.concatenate(vertex_face_ids)
    colors = np.vstack(face_colors)
    mesh = trimesh.Trimesh(vertices=vertices, faces=triangles, process=False)
    mesh.visual.face_colors = colors
    model_path = output_dir / "qif_mbd_model.glb"
    mesh.export(model_path)
    cache_path = output_dir / "qif_face_meshes.npz"
    np.savez_compressed(
        cache_path,
        vertices=vertices,
        triangles=triangles,
        triangle_face_ids=triangle_ids,
        vertex_face_ids=vertex_ids,
        approximate_face_ids=np.asarray(sorted(approximate_face_ids), dtype=np.int64),
    )
    return {
        "visualization_path": str(model_path),
        "mesh_cache_path": str(cache_path),
        "vertex_count": int(len(vertices)),
        "triangle_count": int(len(triangles)),
        "reconstructed_face_count": int(len(set(triangle_ids.tolist()))),
        "approximate_face_count": len(approximate_face_ids),
        "approximate_face_ids": sorted(approximate_face_ids),
        "length_scale_to_mm": length_scale_to_mm,
        "surface_reconstruction": "QIF Curve12 trimmed parametric Surface23 tessellation",
        "warnings": warnings,
    }


def load_face_meshes(cache_path: Path | str) -> dict[int, trimesh.Trimesh]:
    payload = np.load(cache_path, allow_pickle=False)
    vertices = payload["vertices"]
    triangles = payload["triangles"]
    triangle_ids = payload["triangle_face_ids"]
    result: dict[int, trimesh.Trimesh] = {}
    for face_id in np.unique(triangle_ids):
        selected = triangles[triangle_ids == face_id]
        unique, inverse = np.unique(selected.reshape(-1), return_inverse=True)
        faces = inverse.reshape(-1, 3)
        result[int(face_id)] = trimesh.Trimesh(
            vertices=vertices[unique], faces=faces, process=False
        )
    return result
