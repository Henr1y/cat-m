"""Virtual metrology closure on the predictive Skin Model Shape.

This module simulates a coordinate-metrology evaluation of the predicted
non-ideal surface: it samples the physical-scale deviated SMS inside the
semantic regions attached to each AP242/QIF characteristic, fits the
associated ideal features (least-squares planes and cylinders, plus a
fitted datum reference frame in datum-precedence order) and evaluates the
characteristic value against the machine-readable tolerance.

The output is a *predicted* conformance statement for the manufacturing-
oriented tolerance feedback loop.  It is a simulated inspection of a
procedural SMS prediction; it is not a physical measurement and it never
replaces CMM verification.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import least_squares, minimize_scalar

from .config import SMS_RANDOM_SEED
from .schemas import dump_json
from .skin import _deviation_field


DEFAULT_INSTANCES = 8
DEFAULT_REGION_SAMPLES = 240

# A geometric evaluation on "nominal surface + bounded deviation field" cannot
# physically exceed the applied peak-to-valley span by more than fitting slack.
# Values far above that bound mean the feature fit diverged (e.g. a multi-axis
# cylinder group on a CAD-proxy carrier) and must not be reported as predictions.
FIT_RELIABILITY_FACTOR = 4.0
_FIT_BOUNDED_KINDS = {
    "flatness",
    "profile",
    "perpendicularity",
    "parallelism",
    "position",
    "cylindricity",
    "circularity",
    "straightness",
}
DEFAULT_DATUM_SAMPLES = 160
_MIN_FIT_POINTS = 12

ZONE_INTERPRETATIONS = {
    "flatness": "distance between two parallel planes (least-squares fit refined by a bounded min-zone tilt search)",
    "profile": "bilateral zone about the nominal surface: value = 2*max|normal deviation|",
    "perpendicularity": "zone constrained perpendicular to the fitted primary datum",
    "parallelism": "zone constrained parallel to the fitted primary datum",
    "position": "diametral/bilateral zone about true position evaluated in the fitted datum reference frame",
    "size": "least-squares feature-of-size against the nominal and plus/minus limits",
    "cylindricity": "radial zone between two coaxial cylinders (least-squares axis)",
    "circularity": "radial least-squares residual spread (cylindrical approximation)",
    "straightness": "radial least-squares residual spread (cylindrical approximation)",
}


def _unit(vector: np.ndarray) -> np.ndarray:
    vector = np.asarray(vector, dtype=np.float64)
    norm = float(np.linalg.norm(vector))
    return vector / norm if norm > 1e-12 else np.array([0.0, 0.0, 1.0])


def _orthonormal_basis(direction: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    w = _unit(direction)
    helper = np.array([1.0, 0.0, 0.0])
    if abs(float(np.dot(w, helper))) > 0.9:
        helper = np.array([0.0, 1.0, 0.0])
    u = _unit(np.cross(w, helper))
    v = np.cross(w, u)
    return u, v


def _fit_plane(
    points: np.ndarray, normal_hint: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    centroid = points.mean(axis=0)
    _, _, vt = np.linalg.svd(points - centroid, full_matrices=False)
    normal = _unit(vt[-1])
    if normal_hint is not None and float(np.dot(normal, normal_hint)) < 0.0:
        normal = -normal
    residuals = (points - centroid) @ normal
    return normal, centroid, residuals


def _min_zone_plane_width(points: np.ndarray, normal: np.ndarray) -> float:
    u, v = _orthonormal_basis(normal)

    def width(tilt: np.ndarray) -> float:
        candidate = _unit(normal + tilt[0] * u + tilt[1] * v)
        heights = points @ candidate
        return float(np.ptp(heights))

    best = width(np.zeros(2))
    # Coarse conjugate-direction style refinement: alternate 1-D searches on
    # the two tilt parameters.  This is a bounded improvement over the pure
    # least-squares width, not a certified minimum-zone solution.
    tilt = np.zeros(2)
    for _ in range(2):
        for index in range(2):
            def scalar_width(value: float, axis: int = index) -> float:
                trial = tilt.copy()
                trial[axis] = value
                return width(trial)

            result = minimize_scalar(scalar_width, bounds=(-0.05, 0.05), method="bounded")
            if result.fun < best:
                best = float(result.fun)
                tilt[index] = float(result.x)
    return best


def _fit_cylinder(
    points: np.ndarray,
    axis_hint: np.ndarray,
    origin_hint: np.ndarray,
    radius_hint: float | None,
) -> tuple[np.ndarray, np.ndarray, float, np.ndarray]:
    w0 = _unit(axis_hint)
    u, v = _orthonormal_basis(w0)
    origin0 = np.asarray(origin_hint, dtype=np.float64)
    if radius_hint is None or radius_hint <= 0:
        offsets = points - origin0
        radius_hint = float(np.median(np.linalg.norm(np.cross(offsets, w0), axis=1)))

    def unpack(params: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        a, b, x, y, radius = params
        axis = _unit(w0 + a * u + b * v)
        point = origin0 + x * u + y * v
        return axis, point, float(radius)

    def residuals(params: np.ndarray) -> np.ndarray:
        axis, point, radius = unpack(params)
        offsets = points - point
        return np.linalg.norm(np.cross(offsets, axis), axis=1) - radius

    solution = least_squares(
        residuals,
        x0=np.array([0.0, 0.0, 0.0, 0.0, float(radius_hint)]),
        method="lm",
        max_nfev=400,
    )
    axis, point, radius = unpack(solution.x)
    return axis, point, radius, residuals(solution.x)


def _project_to_nominal_surface(
    face: dict[str, Any], points: np.ndarray, normals: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Project carrier samples onto the AP242 analytic nominal surface.

    The SMS carrier is a triangulation: barycentric interior points of flat
    triangles lie on the chords of curved faces (sagitta error).  The mesh
    vertices sit on the true surface, so re-projecting the samples removes the
    facet discretization bias from every feature fit.  The analytic normal
    (sign-matched with the interpolated carrier normal) is used as the
    deviation direction.
    """

    surface_type = face.get("surface_type")
    params = face.get("surface_parameters", {})
    if surface_type == "plane" and "normal" in params:
        normal = _unit(np.asarray(params["normal"], dtype=np.float64))
        origin = np.asarray(params.get("origin_mm", [0, 0, 0]), dtype=np.float64)
        heights = (points - origin) @ normal
        projected = points - heights[:, None] * normal
        signs = np.where(normals @ normal >= 0.0, 1.0, -1.0)
        return projected, signs[:, None] * normal
    if surface_type == "cylinder" and "axis" in params:
        axis = _unit(np.asarray(params["axis"], dtype=np.float64))
        origin = np.asarray(params.get("origin_mm", [0, 0, 0]), dtype=np.float64)
        radius = float(params.get("radius_mm", 0.0))
        if radius > 0.0:
            relative = points - origin
            heights = relative @ axis
            radial = relative - heights[:, None] * axis
            lengths = np.maximum(np.linalg.norm(radial, axis=1), 1e-9)
            radial_unit = radial / lengths[:, None]
            projected = origin + heights[:, None] * axis + radial_unit * radius
            signs = np.where(
                np.einsum("ij,ij->i", radial_unit, normals) >= 0.0, 1.0, -1.0
            )
            return projected, radial_unit * signs[:, None]
    if surface_type == "sphere" and "center_mm" in params:
        center = np.asarray(params["center_mm"], dtype=np.float64)
        radius = float(params.get("radius_mm", 0.0))
        if radius > 0.0:
            relative = points - center
            lengths = np.maximum(np.linalg.norm(relative, axis=1), 1e-9)
            radial_unit = relative / lengths[:, None]
            projected = center + radial_unit * radius
            signs = np.where(
                np.einsum("ij,ij->i", radial_unit, normals) >= 0.0, 1.0, -1.0
            )
            return projected, radial_unit * signs[:, None]
    return points, normals


class _SmsSampler:
    """Seeded, area-weighted sampling of the physical SMS surface."""

    def __init__(
        self,
        npz_path: Path,
        face_metrics: list[dict[str, Any]],
        faces_meta: dict[int, dict[str, Any]] | None = None,
    ) -> None:
        payload = np.load(npz_path, allow_pickle=False)
        self.vertices = np.asarray(payload["vertices"], dtype=np.float64)
        self.normals = np.asarray(payload["vertex_normals"], dtype=np.float64)
        self.stored_deviations = np.asarray(
            payload["vertex_deviations_mm"], dtype=np.float64
        )
        self.systematic_deviations = np.asarray(
            payload["vertex_systematic_deviations_mm"], dtype=np.float64
        ) if "vertex_systematic_deviations_mm" in payload.files else self.stored_deviations.copy()
        self.random_deviations = np.asarray(
            payload["vertex_random_deviations_mm"], dtype=np.float64
        ) if "vertex_random_deviations_mm" in payload.files else np.zeros_like(self.stored_deviations)
        self.triangles = np.asarray(payload["triangles"], dtype=np.int64)
        self.triangle_face_ids = np.asarray(payload["triangle_face_ids"], dtype=np.int64)
        self.vertex_face_ids = np.asarray(payload["vertex_face_ids"], dtype=np.int64)
        self.metrics = {int(item["face_id"]): item for item in face_metrics}
        self.faces_meta = faces_meta or {}
        self._vertex_index: dict[int, np.ndarray] = {}
        self._triangle_index: dict[int, np.ndarray] = {}
        for face_id in np.unique(self.vertex_face_ids):
            self._vertex_index[int(face_id)] = np.where(self.vertex_face_ids == face_id)[0]
        for face_id in np.unique(self.triangle_face_ids):
            self._triangle_index[int(face_id)] = np.where(self.triangle_face_ids == face_id)[0]
        self._deviation_cache: dict[tuple[int, int], np.ndarray] = {}

    def has_face(self, face_id: int) -> bool:
        return int(face_id) in self._triangle_index and int(face_id) in self.metrics

    def _face_deviations(self, face_id: int, instance: int) -> np.ndarray:
        key = (int(face_id), int(instance))
        cached = self._deviation_cache.get(key)
        if cached is not None:
            return cached
        vertex_index = self._vertex_index[int(face_id)]
        if instance == 0:
            deviations = self.stored_deviations[vertex_index]
        else:
            metric = self.metrics[int(face_id)]
            rng = np.random.default_rng(
                SMS_RANDOM_SEED + int(face_id) * 7919 + int(instance) * 104729
            )
            deviations = self._synthesize(metric, vertex_index, rng)
        self._deviation_cache[key] = deviations
        return deviations

    def _synthesize(
        self,
        metric: dict[str, Any],
        vertex_index: np.ndarray,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Re-synthesize with exactly the parameters used at generation time."""

        systematic = self.systematic_deviations[vertex_index]
        if metric.get("coverage_status") == "no_capp_operation_no_synthetic_finish_default":
            return systematic.copy()
        random_amplitude = float(metric.get("random_amplitude_mm", 0.0))
        if random_amplitude <= 1e-15:
            return systematic.copy()
        random = _deviation_field(
            self.vertices[vertex_index],
            str(metric.get("process", "finish_milling")),
            random_amplitude,
            rng,
            [{"name": "stochastic_roughness", "weight": 1.0}],
            normals=self.normals[vertex_index],
            wavelengths_mm=metric.get("wavelengths_nominal_mm"),
            min_wavelength_mm=metric.get("alias_guard_min_wavelength_mm"),
        )
        return systematic + random

    def instance0_consistency_mm(self) -> float | None:
        """Re-synthesize instance 0 and compare against the stored deviations."""

        if len(self.stored_deviations) == 0:
            return None
        reconstructed = self.systematic_deviations + self.random_deviations
        return float(np.max(np.abs(reconstructed - self.stored_deviations)))

    def sample(
        self,
        face_ids: list[int],
        instance: int,
        count: int,
        rng: np.random.Generator,
    ) -> dict[str, np.ndarray] | None:
        usable = [int(face_id) for face_id in face_ids if self.has_face(int(face_id))]
        if not usable:
            return None
        triangle_index = np.concatenate([self._triangle_index[f] for f in usable])
        triangles = self.triangles[triangle_index]
        v0 = self.vertices[triangles[:, 0]]
        v1 = self.vertices[triangles[:, 1]]
        v2 = self.vertices[triangles[:, 2]]
        areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
        total = float(areas.sum())
        if total <= 1e-12:
            return None
        deviation_by_vertex = np.zeros(len(self.vertices), dtype=np.float64)
        for face_id in usable:
            vertex_index = self._vertex_index[face_id]
            deviation_by_vertex[vertex_index] = self._face_deviations(face_id, instance)
        chosen = rng.choice(len(triangles), size=count, p=areas / total)
        r1 = rng.random(count)
        r2 = rng.random(count)
        s = np.sqrt(r1)
        b0 = 1.0 - s
        b1 = s * (1.0 - r2)
        b2 = s * r2
        tri = triangles[chosen]
        sample_face_ids = self.triangle_face_ids[triangle_index][chosen]
        weights = np.column_stack([b0, b1, b2])
        nominal = (
            weights[:, [0]] * self.vertices[tri[:, 0]]
            + weights[:, [1]] * self.vertices[tri[:, 1]]
            + weights[:, [2]] * self.vertices[tri[:, 2]]
        )
        normals = (
            weights[:, [0]] * self.normals[tri[:, 0]]
            + weights[:, [1]] * self.normals[tri[:, 1]]
            + weights[:, [2]] * self.normals[tri[:, 2]]
        )
        norms = np.linalg.norm(normals, axis=1, keepdims=True)
        normals = normals / np.maximum(norms, 1e-12)
        deviations = (
            weights[:, 0] * deviation_by_vertex[tri[:, 0]]
            + weights[:, 1] * deviation_by_vertex[tri[:, 1]]
            + weights[:, 2] * deviation_by_vertex[tri[:, 2]]
        )
        for face_id in np.unique(sample_face_ids):
            face_meta = self.faces_meta.get(int(face_id))
            if not face_meta:
                continue
            selected = sample_face_ids == face_id
            nominal[selected], normals[selected] = _project_to_nominal_surface(
                face_meta, nominal[selected], normals[selected]
            )
        measured = nominal + normals * deviations[:, None]
        return {"nominal": nominal, "measured": measured, "deviation": deviations}


def _classify(type_name: str | None) -> str:
    text = str(type_name or "").upper()
    if "FLATNESS" in text:
        return "flatness"
    if "PROFILE" in text:
        return "profile"
    if "PERPENDICULARITY" in text:
        return "perpendicularity"
    if "PARALLELISM" in text:
        return "parallelism"
    if "POSITION" in text:
        return "position"
    if "CYLINDRICITY" in text:
        return "cylindricity"
    if "CIRCULARITY" in text or "ROUNDNESS" in text:
        return "circularity"
    if "STRAIGHTNESS" in text:
        return "straightness"
    if "ANGULAR" in text:
        return "angular"
    if "DIMENSIONAL_SIZE" in text or "DIAMETER" in text or text == "SIZE":
        return "size"
    if "DIMENSIONAL_LOCATION" in text or "DISTANCE" in text or "LOCATION" in text:
        return "location"
    return "unknown"


def _geometric_tolerance_mm(annotation: dict[str, Any]) -> float | None:
    values = annotation.get("values", {})
    numeric = [
        abs(float(value))
        for value in values.get("tolerances_mm", [])
        if isinstance(value, (int, float)) and float(value) != 0.0
    ]
    if numeric:
        return min(numeric)
    tolerance = values.get("tolerance")
    if isinstance(tolerance, dict):
        value = tolerance.get("value_mm", tolerance.get("value"))
        if isinstance(value, (int, float)) and float(value) > 0:
            return abs(float(value))
    return None


def _size_limits_mm(annotation: dict[str, Any]) -> tuple[float, float, float] | None:
    values = annotation.get("values", {})
    nominal = values.get("nominal")
    plus_minus = values.get("plus_minus_tolerance")
    if not isinstance(nominal, dict) or not isinstance(plus_minus, dict):
        return None
    nominal_value = nominal.get("value_mm", nominal.get("value"))
    lower = plus_minus.get("lower", {})
    upper = plus_minus.get("upper", {})
    lower_value = lower.get("value_mm", lower.get("value")) if isinstance(lower, dict) else None
    upper_value = upper.get("value_mm", upper.get("value")) if isinstance(upper, dict) else None
    if not all(
        isinstance(item, (int, float))
        for item in (nominal_value, lower_value, upper_value)
    ):
        return None
    lsl = float(nominal_value) + float(lower_value)
    usl = float(nominal_value) + float(upper_value)
    if usl <= lsl:
        return None
    return float(nominal_value), lsl, usl


def _face_geometry(faces_meta: dict[int, dict[str, Any]], face_id: int) -> dict[str, Any]:
    return faces_meta.get(int(face_id), {})


def _nominal_plane(face: dict[str, Any]) -> tuple[np.ndarray, np.ndarray] | None:
    params = face.get("surface_parameters", {})
    if face.get("surface_type") != "plane" or "normal" not in params:
        return None
    return (
        np.asarray(params["normal"], dtype=np.float64),
        np.asarray(params.get("origin_mm", face.get("centroid_mm", [0, 0, 0])), dtype=np.float64),
    )


def _nominal_cylinder(face: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, float] | None:
    params = face.get("surface_parameters", {})
    if face.get("surface_type") != "cylinder" or "axis" not in params:
        return None
    return (
        np.asarray(params["axis"], dtype=np.float64),
        np.asarray(params.get("origin_mm", [0, 0, 0]), dtype=np.float64),
        float(params.get("radius_mm", 0.0)),
    )


def _build_frame(entities: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
    """3-2-1 style reference frame from fitted/nominal datum entities.

    Each entity is {"kind": "plane"|"axis", "direction": ndarray, "point": ndarray}.
    Returns (origin, rotation) where rotation rows are the local x/y/z axes.

    Datum-precedence semantics: the primary entity fixes the z direction and
    its position degrees of freedom; a secondary axis parallel to z (a hole
    datum) fixes the x/y origin, and a further axis datum only provides the
    clocking direction (origin -> datum point), matching the common
    plane|hole|hole reference-frame construction.
    """

    if not entities:
        return np.zeros(3), np.eye(3)
    primary = entities[0]
    z = _unit(primary["direction"])
    anchor = np.asarray(primary["point"], dtype=np.float64)
    constraint_rows: list[np.ndarray] = []
    constraint_values: list[float] = []
    if primary["kind"] == "plane":
        constraint_rows.append(z)
        constraint_values.append(0.0)
        xy_fixed = False
    else:
        u, v = _orthonormal_basis(z)
        constraint_rows.extend([u, v])
        constraint_values.extend([0.0, 0.0])
        xy_fixed = True

    x_dir: np.ndarray | None = None
    clocking_points: list[np.ndarray] = []
    for entity in entities[1:]:
        direction = _unit(entity["direction"])
        point = np.asarray(entity["point"], dtype=np.float64)
        projected = direction - float(np.dot(direction, z)) * z
        in_plane = float(np.linalg.norm(projected)) > 0.2
        if entity["kind"] == "plane":
            if x_dir is None and in_plane:
                x_dir = _unit(projected)
            constraint_rows.append(direction)
            constraint_values.append(float(np.dot(direction, point - anchor)))
        elif in_plane:
            if x_dir is None:
                x_dir = _unit(projected)
        elif not xy_fixed:
            u, v = _orthonormal_basis(direction)
            constraint_rows.extend([u, v])
            constraint_values.extend(
                [float(np.dot(u, point - anchor)), float(np.dot(v, point - anchor))]
            )
            xy_fixed = True
        else:
            clocking_points.append(point)

    if constraint_rows:
        matrix = np.vstack(constraint_rows)
        values = np.asarray(constraint_values)
        delta, *_ = np.linalg.lstsq(matrix, values, rcond=None)
        origin = anchor + delta
    else:
        origin = anchor

    if x_dir is None:
        for point in clocking_points:
            offset = point - origin
            projected = offset - float(np.dot(offset, z)) * z
            if float(np.linalg.norm(projected)) > 1e-6:
                x_dir = _unit(projected)
                break
    if x_dir is None:
        x_dir, _ = _orthonormal_basis(z)
    x = _unit(x_dir - float(np.dot(x_dir, z)) * z)
    y = np.cross(z, x)
    return origin, np.vstack([x, y, z])


def _to_local(rotation: np.ndarray, origin: np.ndarray, points: np.ndarray) -> np.ndarray:
    return (np.atleast_2d(points) - origin) @ rotation.T


def _direction_to_local(rotation: np.ndarray, direction: np.ndarray) -> np.ndarray:
    return rotation @ direction


class _CharacteristicEvaluator:
    def __init__(
        self,
        sampler: _SmsSampler,
        faces_meta: dict[int, dict[str, Any]],
        region_samples: int,
        datum_samples: int,
        datum_faces_by_label: dict[str, list[int]] | None = None,
    ) -> None:
        self.sampler = sampler
        self.faces_meta = faces_meta
        self.region_samples = region_samples
        self.datum_samples = datum_samples
        self.datum_faces_by_label = datum_faces_by_label or {}

    def _rng(self, char_index: int, instance: int, purpose: int) -> np.random.Generator:
        return np.random.default_rng(
            [SMS_RANDOM_SEED, char_index, instance, purpose]
        )

    def _datum_face_ids(self, datum: dict[str, Any]) -> list[int]:
        """AP242 face ids for a datum reference.

        AP242 datum sequences carry AP242 face ids directly; QIF datum
        sequences carry QIF face ids, so the authoritative AP242 datum
        definition is resolved through the datum label instead.
        """

        label = str(datum.get("label", "")).strip()
        by_label = self.datum_faces_by_label.get(label)
        if by_label:
            return [int(value) for value in by_label]
        return [
            int(value)
            for value in datum.get("face_ids", [])
            if int(value) in self.faces_meta
        ]

    @staticmethod
    def _is_width_datum(planes: list[tuple[np.ndarray, np.ndarray]]) -> bool:
        if len(planes) < 2:
            return False
        return float(np.dot(planes[0][0], planes[1][0])) < -0.5

    def _datum_entities(
        self,
        datum_sequence: list[dict[str, Any]],
        char_index: int,
        instance: int,
        fitted: bool,
    ) -> list[dict[str, Any]]:
        entities: list[dict[str, Any]] = []
        for order, datum in enumerate(datum_sequence):
            face_ids = self._datum_face_ids(datum)
            if not face_ids:
                continue
            faces = [_face_geometry(self.faces_meta, face_id) for face_id in face_ids]
            cylinder = next(
                (item for item in (_nominal_cylinder(face) for face in faces) if item),
                None,
            )
            nominal_planes = [item for item in (_nominal_plane(face) for face in faces) if item]
            width_datum = cylinder is None and self._is_width_datum(nominal_planes)
            if fitted:
                if cylinder is not None:
                    sample = self.sampler.sample(
                        face_ids,
                        instance,
                        self.datum_samples,
                        self._rng(char_index, instance, 1000 + order),
                    )
                    if sample is None or len(sample["measured"]) < _MIN_FIT_POINTS:
                        continue
                    axis, point, _, _ = _fit_cylinder(
                        sample["measured"], cylinder[0], cylinder[1], cylinder[2]
                    )
                    entities.append({"kind": "axis", "direction": axis, "point": point})
                elif width_datum:
                    fitted_planes: list[tuple[np.ndarray, np.ndarray]] = []
                    for sub_order, face_id in enumerate(face_ids[:2]):
                        sample = self.sampler.sample(
                            [face_id],
                            instance,
                            max(self.datum_samples // 2, _MIN_FIT_POINTS * 4),
                            self._rng(char_index, instance, 1000 + order * 10 + sub_order),
                        )
                        if sample is None or len(sample["measured"]) < _MIN_FIT_POINTS:
                            break
                        hint = _nominal_plane(_face_geometry(self.faces_meta, face_id))
                        normal, centroid, _ = _fit_plane(
                            sample["measured"], hint[0] if hint else None
                        )
                        fitted_planes.append((normal, centroid))
                    if len(fitted_planes) < 2:
                        continue
                    n1, c1 = fitted_planes[0]
                    n2, c2 = fitted_planes[1]
                    if float(np.dot(n1, n2)) > 0.0:
                        n2 = -n2
                    entities.append(
                        {
                            "kind": "plane",
                            "direction": _unit(n1 - n2),
                            "point": (c1 + c2) / 2.0,
                        }
                    )
                else:
                    sample = self.sampler.sample(
                        face_ids,
                        instance,
                        self.datum_samples,
                        self._rng(char_index, instance, 1000 + order),
                    )
                    if sample is None or len(sample["measured"]) < _MIN_FIT_POINTS:
                        continue
                    hint = nominal_planes[0][0] if nominal_planes else None
                    normal, centroid, _ = _fit_plane(sample["measured"], hint)
                    entities.append({"kind": "plane", "direction": normal, "point": centroid})
            else:
                if cylinder is not None:
                    entities.append(
                        {"kind": "axis", "direction": cylinder[0], "point": cylinder[1]}
                    )
                elif width_datum:
                    m1, p1 = nominal_planes[0]
                    m2, p2 = nominal_planes[1]
                    if float(np.dot(m1, m2)) > 0.0:
                        m2 = -m2
                    entities.append(
                        {
                            "kind": "plane",
                            "direction": _unit(m1 - m2),
                            "point": (p1 + p2) / 2.0,
                        }
                    )
                elif nominal_planes:
                    entities.append(
                        {
                            "kind": "plane",
                            "direction": nominal_planes[0][0],
                            "point": nominal_planes[0][1],
                        }
                    )
        return entities

    def _region_normal_hint(self, face_ids: list[int]) -> np.ndarray | None:
        for face_id in face_ids:
            plane = _nominal_plane(_face_geometry(self.faces_meta, face_id))
            if plane is not None:
                return plane[0]
        return None

    def _region_cylinder_hint(
        self, face_ids: list[int]
    ) -> tuple[np.ndarray, np.ndarray, float] | None:
        for face_id in face_ids:
            cylinder = _nominal_cylinder(_face_geometry(self.faces_meta, face_id))
            if cylinder is not None:
                return cylinder
        return None

    def _region_kind(self, face_ids: list[int]) -> str:
        types = {
            _face_geometry(self.faces_meta, face_id).get("surface_type")
            for face_id in face_ids
        }
        if types <= {"cylinder"}:
            return "cylinder"
        if types <= {"plane"}:
            return "plane"
        return "mixed"

    # --- characteristic evaluators -------------------------------------

    def flatness(self, char_index: int, instance: int, face_ids: list[int]) -> float | None:
        sample = self.sampler.sample(
            face_ids, instance, self.region_samples, self._rng(char_index, instance, 0)
        )
        if sample is None or len(sample["measured"]) < _MIN_FIT_POINTS:
            return None
        hint = self._region_normal_hint(face_ids)
        normal, _, residuals = _fit_plane(sample["measured"], hint)
        least_squares_width = float(np.ptp(residuals))
        return min(least_squares_width, _min_zone_plane_width(sample["measured"], normal))

    def profile(self, char_index: int, instance: int, face_ids: list[int]) -> float | None:
        sample = self.sampler.sample(
            face_ids, instance, self.region_samples, self._rng(char_index, instance, 0)
        )
        if sample is None:
            return None
        return 2.0 * float(np.max(np.abs(sample["deviation"])))

    def orientation(
        self,
        char_index: int,
        instance: int,
        face_ids: list[int],
        datum_sequence: list[dict[str, Any]],
        mode: str,
    ) -> float | None:
        datums = self._datum_entities(datum_sequence, char_index, instance, fitted=True)
        if not datums:
            return None
        datum_direction = _unit(datums[0]["direction"])
        sample = self.sampler.sample(
            face_ids, instance, self.region_samples, self._rng(char_index, instance, 0)
        )
        if sample is None or len(sample["measured"]) < _MIN_FIT_POINTS:
            return None
        kind = self._region_kind(face_ids)
        points = sample["measured"]
        if kind == "cylinder":
            cylinder = self._region_cylinder_hint(face_ids)
            if cylinder is None:
                return None
            axis, point, _, _ = _fit_cylinder(points, cylinder[0], cylinder[1], cylinder[2])
            heights = (points - point) @ axis
            top = point + axis * float(heights.max())
            bottom = point + axis * float(heights.min())
            chord = top - bottom
            if mode == "perpendicularity":
                lateral = chord - float(np.dot(chord, datum_direction)) * datum_direction
                return float(np.linalg.norm(lateral))
            return abs(float(np.dot(chord, datum_direction)))
        if mode == "parallelism":
            return float(np.ptp(points @ datum_direction))
        nominal_normal = self._region_normal_hint(face_ids)
        if nominal_normal is None:
            return None
        projected = nominal_normal - float(np.dot(nominal_normal, datum_direction)) * datum_direction
        if float(np.linalg.norm(projected)) < 1e-9:
            return float(np.ptp(points @ datum_direction))
        e1 = _unit(projected)
        e2 = np.cross(datum_direction, e1)

        def width(theta: float) -> float:
            direction = np.cos(theta) * e1 + np.sin(theta) * e2
            return float(np.ptp(points @ direction))

        result = minimize_scalar(width, bounds=(-0.6, 0.6), method="bounded")
        return min(width(0.0), float(result.fun))

    def position(
        self,
        char_index: int,
        instance: int,
        face_ids: list[int],
        datum_sequence: list[dict[str, Any]],
    ) -> float | None:
        nominal_datums = self._datum_entities(datum_sequence, char_index, instance, fitted=False)
        fitted_datums = self._datum_entities(datum_sequence, char_index, instance, fitted=True)
        nominal_origin, nominal_rotation = _build_frame(nominal_datums)
        fitted_origin, fitted_rotation = _build_frame(fitted_datums)
        kind = self._region_kind(face_ids)
        if kind == "cylinder":
            cylinder = self._region_cylinder_hint(face_ids)
            sample = self.sampler.sample(
                face_ids, instance, self.region_samples, self._rng(char_index, instance, 0)
            )
            if cylinder is None or sample is None or len(sample["measured"]) < _MIN_FIT_POINTS:
                return None
            axis, point, _, _ = _fit_cylinder(
                sample["measured"], cylinder[0], cylinder[1], cylinder[2]
            )
            nominal_dir_local = _unit(
                _direction_to_local(nominal_rotation, _unit(cylinder[0]))
            )
            nominal_point_local = _to_local(nominal_rotation, nominal_origin, cylinder[1])[0]
            fitted_dir_local = _unit(_direction_to_local(fitted_rotation, axis))
            if float(np.dot(fitted_dir_local, nominal_dir_local)) < 0.0:
                fitted_dir_local = -fitted_dir_local
            fitted_point_local = _to_local(fitted_rotation, fitted_origin, point)[0]
            nominal_heights = (
                _to_local(nominal_rotation, nominal_origin, sample["nominal"])
                - nominal_point_local
            ) @ nominal_dir_local
            worst = 0.0
            for height in (float(nominal_heights.min()), float(nominal_heights.max())):
                nominal_at = nominal_point_local + nominal_dir_local * height
                # Evaluate the fitted axis at the matching height (measured
                # along the nominal direction) so that axis tilt contributes
                # over the full feature extent.
                t = float(np.dot(nominal_at - fitted_point_local, nominal_dir_local))
                fitted_at = fitted_point_local + fitted_dir_local * t
                lateral = (fitted_at - nominal_at) - float(
                    np.dot(fitted_at - nominal_at, nominal_dir_local)
                ) * nominal_dir_local
                worst = max(worst, float(np.linalg.norm(lateral)))
            return 2.0 * worst
        if kind != "plane":
            return None
        plane_faces = [int(face_id) for face_id in face_ids]
        fitted_planes: list[tuple[np.ndarray, np.ndarray]] = []
        nominal_planes: list[tuple[np.ndarray, np.ndarray]] = []
        region_nominal_points: list[np.ndarray] = []
        for order, face_id in enumerate(plane_faces):
            nominal = _nominal_plane(_face_geometry(self.faces_meta, face_id))
            sample = self.sampler.sample(
                [face_id],
                instance,
                max(self.region_samples // max(len(plane_faces), 1), _MIN_FIT_POINTS * 4),
                self._rng(char_index, instance, 2000 + order),
            )
            if nominal is None or sample is None or len(sample["measured"]) < _MIN_FIT_POINTS:
                continue
            normal, centroid, _ = _fit_plane(sample["measured"], nominal[0])
            fitted_planes.append((normal, centroid))
            nominal_planes.append(nominal)
            region_nominal_points.append(sample["nominal"])
        if not fitted_planes:
            return None
        if len(fitted_planes) >= 2:
            n1, c1 = fitted_planes[0]
            n2, c2 = fitted_planes[1]
            if float(np.dot(n1, n2)) > 0.0:
                n2 = -n2
            fitted_normal = _unit(n1 - n2)
            fitted_point = (c1 + c2) / 2.0
            m1, p1 = nominal_planes[0]
            m2, p2 = nominal_planes[1]
            if float(np.dot(m1, m2)) > 0.0:
                m2 = -m2
            nominal_normal = _unit(m1 - m2)
            nominal_point = (p1 + p2) / 2.0
        else:
            fitted_normal, fitted_point = fitted_planes[0]
            nominal_normal, nominal_point = nominal_planes[0]
        nominal_normal_local = _unit(_direction_to_local(nominal_rotation, nominal_normal))
        nominal_point_local = _to_local(nominal_rotation, nominal_origin, nominal_point)[0]
        fitted_normal_local = _unit(_direction_to_local(fitted_rotation, fitted_normal))
        if float(np.dot(fitted_normal_local, nominal_normal_local)) < 0.0:
            fitted_normal_local = -fitted_normal_local
        fitted_point_local = _to_local(fitted_rotation, fitted_origin, fitted_point)[0]
        u, v = _orthonormal_basis(nominal_normal_local)
        all_nominal_local = _to_local(
            nominal_rotation, nominal_origin, np.vstack(region_nominal_points)
        )
        in_plane = all_nominal_local - nominal_point_local
        us = in_plane @ u
        vs = in_plane @ v
        worst = 0.0
        for su in (float(us.min()), float(us.max())):
            for sv in (float(vs.min()), float(vs.max())):
                corner = nominal_point_local + su * u + sv * v
                deviation = float(np.dot(fitted_normal_local, corner - fitted_point_local))
                worst = max(worst, abs(deviation))
        return 2.0 * worst

    def size(
        self, char_index: int, instance: int, face_ids: list[int]
    ) -> tuple[float, str] | None:
        kind = self._region_kind(face_ids)
        if kind == "cylinder":
            cylinder = self._region_cylinder_hint(face_ids)
            sample = self.sampler.sample(
                face_ids, instance, self.region_samples, self._rng(char_index, instance, 0)
            )
            if cylinder is None or sample is None or len(sample["measured"]) < _MIN_FIT_POINTS:
                return None
            _, _, radius, _ = _fit_cylinder(
                sample["measured"], cylinder[0], cylinder[1], cylinder[2]
            )
            return 2.0 * radius, "least-squares cylinder diameter"
        if kind == "plane" and len(face_ids) == 2:
            fitted: list[tuple[np.ndarray, np.ndarray]] = []
            for order, face_id in enumerate(face_ids):
                nominal = _nominal_plane(_face_geometry(self.faces_meta, face_id))
                sample = self.sampler.sample(
                    [int(face_id)],
                    instance,
                    max(self.region_samples // 2, _MIN_FIT_POINTS * 4),
                    self._rng(char_index, instance, 3000 + order),
                )
                if sample is None or len(sample["measured"]) < _MIN_FIT_POINTS:
                    return None
                hint = nominal[0] if nominal is not None else None
                normal, centroid, _ = _fit_plane(sample["measured"], hint)
                fitted.append((normal, centroid))
            n1, c1 = fitted[0]
            n2, c2 = fitted[1]
            if float(np.dot(n1, n2)) > 0.0:
                n2 = -n2
            width_direction = _unit(n1 - n2)
            return (
                abs(float(np.dot(c1 - c2, width_direction))),
                "distance between least-squares parallel planes",
            )
        return None

    def cylindrical_form(
        self, char_index: int, instance: int, face_ids: list[int]
    ) -> float | None:
        cylinder = self._region_cylinder_hint(face_ids)
        sample = self.sampler.sample(
            face_ids, instance, self.region_samples, self._rng(char_index, instance, 0)
        )
        if cylinder is None or sample is None or len(sample["measured"]) < _MIN_FIT_POINTS:
            return None
        _, _, _, residuals = _fit_cylinder(
            sample["measured"], cylinder[0], cylinder[1], cylinder[2]
        )
        return float(np.ptp(residuals))


def _summary_statistics(values: list[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    return {
        "mean": round(float(array.mean()), 7),
        "std": round(float(array.std(ddof=1)) if len(array) > 1 else 0.0, 7),
        "min": round(float(array.min()), 7),
        "max": round(float(array.max()), 7),
    }


def simulate_virtual_metrology(
    mbd: dict[str, Any],
    skin: dict[str, Any],
    output_dir: Path,
    *,
    instances: int = DEFAULT_INSTANCES,
    region_samples: int = DEFAULT_REGION_SAMPLES,
    datum_samples: int = DEFAULT_DATUM_SAMPLES,
) -> dict[str, Any]:
    """Simulated inspection of the predictive SMS against every characteristic."""

    surface_path = skin.get("physical_surface_path")
    if not surface_path or not Path(surface_path).is_file():
        result = {
            "schema": "BIT-Virtual-Metrology/1.0",
            "status": "unavailable_no_physical_sms_surface",
            "characteristics": [],
            "summary": {"characteristic_count": 0, "evaluated_count": 0},
        }
        dump_json(output_dir / "virtual_metrology.json", result)
        return result

    faces_meta = {int(item["face_id"]): item for item in mbd.get("faces", [])}
    sms_metrics_by_face = {
        int(item["face_id"]): item for item in skin.get("face_metrics", [])
    }
    sampler = _SmsSampler(Path(surface_path), skin.get("face_metrics", []), faces_meta)
    datum_faces_by_label = {
        str(item.get("label", "")).strip(): [int(v) for v in item.get("face_ids", [])]
        for item in mbd.get("datum_definitions", [])
        if item.get("face_ids")
    }
    evaluator = _CharacteristicEvaluator(
        sampler, faces_meta, region_samples, datum_samples, datum_faces_by_label
    )

    annotations: list[tuple[dict[str, Any], str, list[int]]] = [
        (item, "AP242", [int(v) for v in item.get("target_face_ids", [])])
        for item in mbd.get("pmi_annotations", [])
    ] + [
        (item, "QIF", [int(v) for v in item.get("mapped_ap242_face_ids", [])])
        for item in mbd.get("qif_annotations_mapped", [])
    ]

    rows: list[dict[str, Any]] = []
    conformance_matrix: list[list[bool]] = []

    for char_index, (annotation, source, face_ids) in enumerate(annotations):
        type_name = annotation.get("ap242_type") or annotation.get(
            "qif_characteristic_nominal_type"
        )
        kind = _classify(type_name)
        datum_sequence = annotation.get("values", {}).get("datum_sequence", [])
        row: dict[str, Any] = {
            "characteristic_id": annotation.get("pmi_id"),
            "source_standard": source,
            "category": annotation.get("category"),
            "characteristic_type": type_name,
            "evaluation_kind": kind,
            "target_face_ids": face_ids,
            "zone_interpretation": ZONE_INTERPRETATIONS.get(kind),
        }
        usable_faces = [face_id for face_id in face_ids if sampler.has_face(face_id)]
        if kind in {"unknown", "angular", "location"}:
            nominal_missing = _size_limits_mm(annotation) is None
            row.update(
                {
                    "evaluation": "not_evaluated",
                    "reason": (
                        "characteristic type is outside the implemented virtual-metrology scope"
                        if kind == "unknown"
                        else "no machine-readable nominal/limit pair for a location or angle evaluation"
                        if nominal_missing
                        else "location/angle evaluation is not implemented in this release"
                    ),
                }
            )
            rows.append(row)
            continue
        if not usable_faces:
            row.update(
                {
                    "evaluation": "unsampled_region",
                    "reason": "no SMS carrier triangles are mapped to the target faces",
                }
            )
            rows.append(row)
            continue

        tolerance = _geometric_tolerance_mm(annotation)
        size_limits = _size_limits_mm(annotation) if kind == "size" else None

        values: list[float] = []
        utilizations: list[float] = []
        conform_flags: list[bool] = []
        method_note = None
        for instance in range(max(1, int(instances))):
            value: float | None = None
            if kind == "flatness":
                value = evaluator.flatness(char_index, instance, usable_faces)
            elif kind == "profile":
                value = evaluator.profile(char_index, instance, usable_faces)
            elif kind in {"perpendicularity", "parallelism"}:
                value = evaluator.orientation(
                    char_index, instance, usable_faces, datum_sequence, kind
                )
            elif kind == "position":
                value = evaluator.position(
                    char_index, instance, usable_faces, datum_sequence
                )
            elif kind == "size":
                outcome = evaluator.size(char_index, instance, usable_faces)
                if outcome is not None:
                    value, method_note = outcome
            elif kind in {"cylindricity", "circularity", "straightness"}:
                value = evaluator.cylindrical_form(char_index, instance, usable_faces)
            if value is None:
                continue
            values.append(float(value))
            if kind == "size" and size_limits is not None:
                nominal_value, lsl, usl = size_limits
                mid = (lsl + usl) / 2.0
                half = (usl - lsl) / 2.0
                utilizations.append(abs(float(value) - mid) / max(half, 1e-12))
                conform_flags.append(lsl <= float(value) <= usl)
            elif kind != "size" and tolerance is not None and tolerance > 0:
                utilizations.append(float(value) / tolerance)
                conform_flags.append(float(value) <= tolerance)

        if not values:
            row.update(
                {
                    "evaluation": "not_evaluated",
                    "reason": (
                        "fitting/sampling failed for every instance "
                        "(unsupported topology or too few sample points)"
                    ),
                }
            )
            rows.append(row)
            continue

        statistics = _summary_statistics(values)
        peaks = [
            float(sms_metrics_by_face[face]["predicted_peak_mm"])
            for face in usable_faces
            if isinstance(
                sms_metrics_by_face.get(face, {}).get("predicted_peak_mm"), (int, float)
            )
        ]
        valleys = [
            float(sms_metrics_by_face[face]["predicted_valley_mm"])
            for face in usable_faces
            if isinstance(
                sms_metrics_by_face.get(face, {}).get("predicted_valley_mm"), (int, float)
            )
        ]
        pv_bound = (max(peaks) - min(valleys)) if peaks and valleys else None
        fit_excess: float | None = None
        if pv_bound is not None:
            if kind in _FIT_BOUNDED_KINDS:
                fit_excess = float(statistics["max"])
            elif kind == "size" and size_limits is not None:
                # A fitted feature-of-size can only depart from the nominal by
                # the applied deviation span plus fitting slack.
                nominal_value = float(size_limits[0])
                fit_excess = max(abs(float(v) - nominal_value) for v in values)
        if (
            fit_excess is not None
            and fit_excess > FIT_RELIABILITY_FACTOR * max(pv_bound, 1e-9)
        ):
            row.update(
                {
                    "evaluation": "fit_unreliable",
                    "reason": (
                        "feature fit diverged: the value departs by more than "
                        f"{FIT_RELIABILITY_FACTOR:g}x the SMS peak-to-valley bound; "
                        "typically a multi-surface group or CAD-proxy carrier that "
                        "does not support this evaluation. Not reported as a prediction."
                    ),
                    "rejected_fit_value_mm": statistics,
                    "sms_peak_to_valley_bound_mm": round(pv_bound, 9),
                }
            )
            rows.append(row)
            continue
        row.update(
            {
                "evaluation": "evaluated" if conform_flags else "evaluated_no_tolerance",
                "instances": len(values),
                "sample_count_per_instance": region_samples,
                "method_note": method_note,
                "predicted_value_mm": statistics,
                "tolerance_mm": tolerance if kind != "size" else None,
                "size_limits_mm": (
                    {
                        "nominal": size_limits[0],
                        "lower": size_limits[1],
                        "upper": size_limits[2],
                    }
                    if size_limits is not None
                    else None
                ),
            }
        )
        if conform_flags:
            utilization_stats = _summary_statistics(utilizations)
            rate = float(np.mean(conform_flags))
            std = statistics["std"]
            if kind == "size" and size_limits is not None:
                _, lsl, usl = size_limits
                mean = statistics["mean"]
                capability = (
                    round(min(usl - mean, mean - lsl) / (3.0 * std), 6)
                    if std > 1e-12
                    else None
                )
            else:
                capability = (
                    round((float(tolerance) - statistics["mean"]) / (3.0 * std), 6)
                    if std > 1e-12 and tolerance
                    else None
                )
            row.update(
                {
                    "predicted_utilization": utilization_stats,
                    "conformance_rate": round(rate, 6),
                    "capability_index": capability,
                }
            )
            conformance_matrix.append(conform_flags)
        rows.append(row)

    evaluated = [row for row in rows if row.get("evaluation") == "evaluated"]
    all_conformant_rate = None
    if conformance_matrix:
        width = min(len(flags) for flags in conformance_matrix)
        matrix = np.asarray([flags[:width] for flags in conformance_matrix], dtype=bool)
        all_conformant_rate = round(float(np.mean(np.all(matrix, axis=0))), 6)
    worst = None
    if evaluated:
        worst = max(
            evaluated,
            key=lambda row: row.get("predicted_utilization", {}).get("max", 0.0),
        )

    result = {
        "schema": "BIT-Virtual-Metrology/1.1",
        "status": "simulated_inspection_of_predictive_sms",
        "method": {
            "sampling": (
                "area-weighted barycentric sampling of the physical-scale SMS surface with "
                "fixed seeds per characteristic, instance and purpose"
            ),
            "fitting": (
                "SVD least-squares planes (bounded min-zone tilt refinement for flatness) and "
                "Levenberg-Marquardt least-squares cylinders seeded by the AP242 analytic surfaces"
            ),
            "datum_frames": (
                "3-2-1 reference frames built from fitted datum features in datum-precedence "
                "order; the nominal frame uses the AP242 analytic datum surfaces"
            ),
            "instances": int(instances),
            "region_samples": int(region_samples),
            "datum_samples": int(datum_samples),
            "instance_seed_rule": "SMS_RANDOM_SEED + face_id*7919 + instance*104729",
            "uncertainty_model": (
                "stored operation-wise systematic field plus independently re-sampled face-spatial "
                "random residual; setup/operation random covariance is declared in the error program "
                "and remains a reduced-order limitation in this release"
            ),
            "boundary": (
                "This is a virtual inspection of a procedural SMS prediction. It closes the "
                "manufacturing-to-tolerance loop numerically but is not a physical measurement "
                "and must not be reported as metrology or process capability certification."
            ),
        },
        "instance0_consistency_max_abs_mm": sampler.instance0_consistency_mm(),
        "characteristics": rows,
        "summary": {
            "characteristic_count": len(rows),
            "evaluated_count": len(evaluated),
            "evaluated_no_tolerance_count": sum(
                row.get("evaluation") == "evaluated_no_tolerance" for row in rows
            ),
            "not_evaluated_count": sum(
                row.get("evaluation") == "not_evaluated" for row in rows
            ),
            "unsampled_count": sum(
                row.get("evaluation") == "unsampled_region" for row in rows
            ),
            "fit_unreliable_count": sum(
                row.get("evaluation") == "fit_unreliable" for row in rows
            ),
            "min_conformance_rate": (
                round(min(row["conformance_rate"] for row in evaluated), 6)
                if evaluated
                else None
            ),
            "all_characteristics_conformant_rate": all_conformant_rate,
            "max_predicted_utilization": (
                round(
                    max(
                        row.get("predicted_utilization", {}).get("max", 0.0)
                        for row in evaluated
                    ),
                    6,
                )
                if evaluated
                else None
            ),
            "worst_characteristic_id": worst.get("characteristic_id") if worst else None,
        },
    }
    dump_json(output_dir / "virtual_metrology.json", result)

    csv_path = output_dir / "virtual_metrology.csv"
    fields = [
        "characteristic_id",
        "source_standard",
        "characteristic_type",
        "evaluation_kind",
        "evaluation",
        "tolerance_mm",
        "predicted_mean_mm",
        "predicted_std_mm",
        "predicted_max_mm",
        "utilization_mean",
        "utilization_max",
        "conformance_rate",
        "capability_index",
    ]
    with csv_path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            predicted = row.get("predicted_value_mm", {})
            utilization = row.get("predicted_utilization", {})
            writer.writerow(
                {
                    "characteristic_id": row.get("characteristic_id"),
                    "source_standard": row.get("source_standard"),
                    "characteristic_type": row.get("characteristic_type"),
                    "evaluation_kind": row.get("evaluation_kind"),
                    "evaluation": row.get("evaluation"),
                    "tolerance_mm": row.get("tolerance_mm"),
                    "predicted_mean_mm": predicted.get("mean"),
                    "predicted_std_mm": predicted.get("std"),
                    "predicted_max_mm": predicted.get("max"),
                    "utilization_mean": utilization.get("mean"),
                    "utilization_max": utilization.get("max"),
                    "conformance_rate": row.get("conformance_rate"),
                    "capability_index": row.get("capability_index"),
                }
            )
    result["csv_path"] = str(csv_path)
    return result
