"""Assign inspectable face roles using decoded members and analytic geometry."""
import numpy as np


def resolve_roles(kind, members, bottom, descriptors, original):
    floors = set(bottom)
    floor_normals = []
    for face in floors:
        desc = descriptors.get(face)
        if desc and desc.surface_type == "plane":
            normal = desc.surface_parameters.get("normal")
            if normal is not None:
                floor_normals.append(normal)
    walls = []
    for face in members:
        if face in floors or face not in descriptors:
            continue
        desc = descriptors[face]
        if kind in ("blind_hole", "through_hole"):
            if desc.surface_type == "cylinder":
                walls.append(face)
        elif desc.surface_type in ("plane", "cylinder"):
            direction = desc.surface_parameters.get("normal" if desc.surface_type == "plane" else "axis")
            if direction is None:
                continue
            # OCCT supplies unit normals and axes. Only assign unambiguous
            # orthogonal plane walls or cylindrical walls parallel to the floor normal.
            for normal in floor_normals:
                alignment = abs(float(np.dot(direction, normal)))
                if ((desc.surface_type == "plane" and alignment < 1e-5)
                        or (desc.surface_type == "cylinder" and abs(alignment - 1) < 1e-5)):
                    walls.append(face)
                    break
    unknown = sorted(set(members) - floors - set(walls))
    return {**original, "wall_faces": walls, "other_faces": unknown, "unknown_faces": unknown,
            "role_basis": "AAGNet bottom probabilities and analytic member geometry; unresolved roles are unknown."}
