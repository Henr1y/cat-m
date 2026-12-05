from __future__ import annotations

import hashlib
import math
import re
from collections import OrderedDict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import trimesh
from matplotlib.colors import TwoSlopeNorm

from .config import SMS_MAX_VISUAL_MAGNIFICATION, SMS_RANDOM_SEED
from .step_geometry import mesh_step_faces, normalize_scene
from .schemas import dump_json


plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans", "Liberation Sans"],
        "font.size": 7.0,
        "axes.titlesize": 8.0,
        "axes.labelsize": 7.0,
        "xtick.labelsize": 6.0,
        "ytick.labelsize": 6.0,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
    }
)


def _numeric(text: Any) -> float | None:
    match = re.search(r"\d+(?:[.,]\d+)?", str(text))
    return float(match.group(0).replace(",", ".")) if match else None


def _face_constraints(mbd: dict[str, Any]) -> dict[int, dict[str, Any]]:
    constraints: dict[int, dict[str, Any]] = {}
    sources = [
        ("AP242", item, item.get("target_face_ids", []))
        for item in mbd.get("pmi_annotations", [])
        if item.get("mapping_status") == "authoritative_ap242"
    ] + [
        ("QIF", item, item.get("mapped_ap242_face_ids", []))
        for item in mbd.get("qif_annotations_mapped", [])
        if item.get("cross_standard_status") == "linked"
    ]
    for source_standard, item, target_faces in sources:
        for face_id in target_faces:
            record = constraints.setdefault(
                int(face_id),
                {
                    "gdt_tolerance_mm": None,
                    "ra_um": None,
                    "pmi_ids": [],
                    "source_standards": [],
                },
            )
            record["pmi_ids"].append(item["pmi_id"])
            record["source_standards"].append(source_standard)
            if item["category"] == "gdt":
                normalized = item.get("values", {}).get("tolerances_mm", [])
                raw_values = item.get("values", {}).get("tolerances", [])
                for value in normalized or raw_values:
                    numeric = float(value) if isinstance(value, (int, float)) else _numeric(value)
                    if numeric is not None:
                        current = record["gdt_tolerance_mm"]
                        record["gdt_tolerance_mm"] = (
                            numeric if current is None else min(current, numeric)
                        )
            if item["category"] == "surface_roughness":
                for value in item.get("values", {}).get("surface_roughness", []):
                    numeric = _numeric(value)
                    if numeric is not None:
                        current = record["ra_um"]
                        record["ra_um"] = (
                            numeric if current is None else min(current, numeric)
                        )
    return constraints


def _face_processes(capp: dict[str, Any]) -> dict[int, str]:
    result: dict[int, str] = {}
    for operation in capp.get("operations", []):
        for face_id in operation.get("face_ids", []):
            result[int(face_id)] = operation.get("process_id", "finish_milling")
    return result


def _amplitude_mm(constraint: dict[str, Any] | None, process: str) -> float:
    defaults = {
        "rough_milling": 0.018,
        "finish_milling": 0.006,
        "drilling": 0.012,
        "reaming": 0.004,
        "honing": 0.0025,
        "surface_grinding": 0.0025,
        "groove_milling": 0.006,
        "chamfer_milling": 0.007,
        "spot_drilling": 0.012,
        "turning": 0.006,
    }
    amplitude = defaults.get(process, 0.008)
    if not constraint:
        return amplitude
    if constraint.get("ra_um") is not None:
        # Ra is an arithmetic mean, not peak amplitude.  A factor of three is
        # used only to form a bounded research visualization, not metrology.
        amplitude = max(amplitude * 0.25, float(constraint["ra_um"]) * 0.003)
    # GD&T is not used to force the prediction inside the tolerance zone.  It
    # drives process-route selection upstream and remains an independent
    # acceptance/risk threshold downstream.  Clipping here would make the
    # manufacturing-oriented tolerance assessment circular by construction.
    return max(amplitude, 0.0002)


DEFAULT_WAVELENGTHS_MM: dict[str, dict[str, float]] = {
    "rough_milling": {"machine_waviness": 12.0, "process_tool_marks": 1.5},
    "finish_milling": {"machine_waviness": 10.0, "process_tool_marks": 0.5},
    "groove_milling": {"machine_waviness": 10.0, "process_tool_marks": 0.5},
    "chamfer_milling": {"machine_waviness": 10.0, "process_tool_marks": 0.8},
    "spot_drilling": {"machine_waviness": 6.0, "process_tool_marks": 0.3},
    "drilling": {"machine_waviness": 6.0, "process_tool_marks": 0.3},
    "reaming": {"machine_waviness": 6.0, "process_tool_marks": 0.4},
    "honing": {"machine_waviness": 5.0, "process_tool_marks": 0.8},
    "surface_grinding": {"machine_waviness": 6.0, "process_tool_marks": 0.15},
    "turning": {"machine_waviness": 8.0, "process_tool_marks": 0.3},
}

_HOLE_PROCESSES = {"drilling", "reaming", "honing", "spot_drilling"}
# The reference MATLAB workflow uses a ten-term Karhunen-Loeve expansion of a
# squared-exponential Gaussian field. A dense covariance matrix is appropriate
# only for small face meshes; larger faces use a landmark Nystrom approximation
# of the same kernel so memory remains O(n*m), with m bounded below.
KL_DEFAULT_MODE_COUNT = 10
KL_DENSE_VERTEX_LIMIT = 256
KL_MAX_LANDMARKS = 160
KL_KERNEL_CHUNK_SIZE = 8192
_KL_CACHE_MAX_ENTRIES = 64

_KL_BASIS_CACHE: OrderedDict[tuple[Any, ...], dict[str, Any]] = OrderedDict()


def _squared_exponential_kernel(
    left: np.ndarray,
    right: np.ndarray,
    correlation_length_mm: float,
) -> np.ndarray:
    """Unit-variance Gaussian covariance used by the reference SMS workflow."""

    left = np.asarray(left, dtype=np.float64)
    right = np.asarray(right, dtype=np.float64)
    length = max(float(correlation_length_mm), 1e-9)
    squared = (
        np.einsum("ij,ij->i", left, left)[:, None]
        + np.einsum("ij,ij->i", right, right)[None, :]
        - 2.0 * left @ right.T
    )
    np.maximum(squared, 0.0, out=squared)
    return np.exp(-0.5 * squared / (length * length))


def _farthest_point_landmarks(vertices: np.ndarray, count: int) -> np.ndarray:
    """Deterministic geometry-covering landmarks for the Nystrom KL basis."""

    vertices = np.asarray(vertices, dtype=np.float64)
    count = min(max(1, int(count)), len(vertices))
    center = vertices.mean(axis=0)
    selected = np.empty(count, dtype=np.int64)
    selected[0] = int(np.argmax(np.sum((vertices - center) ** 2, axis=1)))
    chosen = np.zeros(len(vertices), dtype=bool)
    chosen[selected[0]] = True
    min_squared = np.sum((vertices - vertices[selected[0]]) ** 2, axis=1)
    for index in range(1, count):
        candidates = np.where(chosen, -1.0, min_squared)
        selected[index] = int(np.argmax(candidates))
        chosen[selected[index]] = True
        squared = np.sum((vertices - vertices[selected[index]]) ** 2, axis=1)
        np.minimum(min_squared, squared, out=min_squared)
    return selected


def _kl_cache_key(
    vertices: np.ndarray,
    correlation_length_mm: float,
    mode_count: int,
) -> tuple[Any, ...]:
    contiguous = np.ascontiguousarray(vertices, dtype=np.float64)
    digest = hashlib.blake2b(contiguous.view(np.uint8), digest_size=16).hexdigest()
    return (
        digest,
        contiguous.shape,
        round(float(correlation_length_mm), 12),
        int(mode_count),
        KL_DENSE_VERTEX_LIMIT,
        KL_MAX_LANDMARKS,
    )


def _cached_kl_basis(
    vertices: np.ndarray,
    correlation_length_mm: float,
    mode_count: int,
) -> dict[str, Any]:
    """Build or retrieve an exact/Nystrom KL basis without caching n*m kernels."""

    key = _kl_cache_key(vertices, correlation_length_mm, mode_count)
    cached = _KL_BASIS_CACHE.get(key)
    if cached is not None:
        _KL_BASIS_CACHE.move_to_end(key)
        return cached

    vertex_count = len(vertices)
    if vertex_count <= KL_DENSE_VERTEX_LIMIT:
        covariance = _squared_exponential_kernel(
            vertices, vertices, correlation_length_mm
        )
        covariance.flat[:: vertex_count + 1] += 1e-10
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        order = np.argsort(eigenvalues)[::-1]
        positive = order[eigenvalues[order] > 1e-12]
        keep = positive[: min(int(mode_count), len(positive))]
        values = eigenvalues[keep]
        basis = {
            "solver": "exact_dense_eigendecomposition",
            "projection": eigenvectors[:, keep] * np.sqrt(values)[None, :],
            "landmarks": None,
            "mode_count": int(len(keep)),
            "landmark_count": int(vertex_count),
            "explained_variance_ratio": float(
                np.sum(values) / max(float(np.trace(covariance)), 1e-12)
            ),
            "explained_variance_scope": "full_face_covariance_trace",
        }
    else:
        landmark_count = min(
            vertex_count,
            max(4 * int(mode_count), min(KL_MAX_LANDMARKS, vertex_count)),
        )
        landmark_index = _farthest_point_landmarks(vertices, landmark_count)
        landmarks = np.asarray(vertices[landmark_index], dtype=np.float64)
        covariance = _squared_exponential_kernel(
            landmarks, landmarks, correlation_length_mm
        )
        covariance.flat[:: landmark_count + 1] += 1e-10
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        order = np.argsort(eigenvalues)[::-1]
        positive = order[eigenvalues[order] > 1e-12]
        keep = positive[: min(int(mode_count), len(positive))]
        values = eigenvalues[keep]
        basis = {
            "solver": "landmark_nystrom_kl_approximation",
            "projection": eigenvectors[:, keep] / np.sqrt(values)[None, :],
            "landmarks": landmarks,
            "mode_count": int(len(keep)),
            "landmark_count": int(landmark_count),
            "explained_variance_ratio": float(
                np.sum(values)
                / max(float(np.sum(np.maximum(eigenvalues, 0.0))), 1e-12)
            ),
            "explained_variance_scope": "landmark_covariance_trace",
        }

    _KL_BASIS_CACHE[key] = basis
    _KL_BASIS_CACHE.move_to_end(key)
    while len(_KL_BASIS_CACHE) > _KL_CACHE_MAX_ENTRIES:
        _KL_BASIS_CACHE.popitem(last=False)
    return basis


def _gaussian_kl_field(
    vertices: np.ndarray,
    rng: np.random.Generator,
    correlation_length_mm: float,
    mode_count: int = KL_DEFAULT_MODE_COUNT,
    diagnostics: dict[str, Any] | None = None,
) -> np.ndarray:
    """Sample a truncated Gaussian KL field on mesh vertices.

    This is the scalable counterpart of ``randomfield(corr, Z, 'trunc', 10)``
    in ``E:/bit/SMS/file``. It preserves the same squared-exponential
    covariance and KL sampling semantics, while using a Nystrom extension for
    large meshes instead of materialising an n-by-n covariance matrix.
    """

    vertices = np.asarray(vertices, dtype=np.float64)
    if len(vertices) == 0:
        return np.empty(0, dtype=np.float64)
    basis = _cached_kl_basis(vertices, correlation_length_mm, mode_count)
    coefficients = rng.normal(0.0, 1.0, int(basis["mode_count"]))
    if basis["solver"] == "exact_dense_eigendecomposition":
        field = np.asarray(basis["projection"] @ coefficients, dtype=np.float64)
    else:
        weights = np.asarray(basis["projection"] @ coefficients, dtype=np.float64)
        landmarks = np.asarray(basis["landmarks"], dtype=np.float64)
        field = np.empty(len(vertices), dtype=np.float64)
        for start in range(0, len(vertices), KL_KERNEL_CHUNK_SIZE):
            stop = min(len(vertices), start + KL_KERNEL_CHUNK_SIZE)
            cross_covariance = _squared_exponential_kernel(
                vertices[start:stop], landmarks, correlation_length_mm
            )
            field[start:stop] = cross_covariance @ weights
    field -= float(np.mean(field))
    standard_deviation = float(np.std(field))
    if standard_deviation > 1e-12:
        field /= standard_deviation
    if diagnostics is not None:
        diagnostics.update(
            {
                "kernel": "squared_exponential_gaussian",
                "covariance_equation": "C_ij=exp(-||x_i-x_j||^2/(2*l_c^2))",
                "correlation_length_mm": float(correlation_length_mm),
                "requested_mode_count": int(mode_count),
                "retained_mode_count": int(basis["mode_count"]),
                "solver": basis["solver"],
                "landmark_count": int(basis["landmark_count"]),
                "explained_variance_ratio": round(
                    float(basis["explained_variance_ratio"]), 8
                ),
                "explained_variance_scope": basis["explained_variance_scope"],
                "correlation_at_one_length": round(float(np.exp(-0.5)), 8),
                "field_standardization": "zero_mean_unit_standard_deviation_before_component_mixing",
                "reference_algorithm": (
                    "E:/bit/SMS/file: Gaussian covariance + 10-term KL expansion + normal offset"
                ),
            }
        )
    return field


def resolve_wavelengths(
    process: str,
    wavelengths_mm: dict[str, Any] | None = None,
    min_wavelength_mm: float | None = None,
) -> dict[str, Any]:
    """Physical mechanism wavelengths with the mesh-resolution alias guard.

    The carrier mesh can only represent wavelengths above roughly three
    median edge lengths; nominal wavelengths below that limit are clamped
    and reported so the prediction never claims unresolvable content.
    """

    nominal = dict(
        DEFAULT_WAVELENGTHS_MM.get(process, DEFAULT_WAVELENGTHS_MM["finish_milling"])
    )
    if wavelengths_mm:
        for key, value in wavelengths_mm.items():
            if key in nominal and value:
                nominal[key] = float(value)
    guard = float(min_wavelength_mm or 0.0)
    resolved = {key: max(value, guard) for key, value in nominal.items()}
    return {
        "nominal_mm": nominal,
        "resolved_mm": resolved,
        "alias_guard_min_wavelength_mm": guard,
        "alias_clamped": sorted(
            key for key in nominal if resolved[key] > nominal[key] + 1e-12
        ),
    }


def _local_frame(
    vertices: np.ndarray, normals: np.ndarray | None
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """Deterministic per-face frame: PCA tangents plus a normal-based axis.

    For revolved faces the surface normals span the circumferential plane,
    so the smallest-eigenvalue direction of the normal covariance is the
    revolution axis.  Signs are fixed by convention for reproducibility.
    """

    center = vertices.mean(axis=0)
    centered = vertices - center

    def _fix_sign(vector: np.ndarray) -> np.ndarray:
        pivot = int(np.argmax(np.abs(vector)))
        return -vector if vector[pivot] < 0 else vector

    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    e1 = _fix_sign(vt[0])
    e2 = _fix_sign(vt[1]) if len(vt) > 1 else _fix_sign(np.cross(e1, [0.0, 0.0, 1.0]))
    axis: np.ndarray | None = None
    if normals is not None and len(normals) == len(vertices) and len(vertices) >= 3:
        gram = np.asarray(normals, dtype=np.float64).T @ np.asarray(
            normals, dtype=np.float64
        )
        eigenvalues, eigenvectors = np.linalg.eigh(gram)
        total = max(float(eigenvalues.sum()), 1e-12)
        # Valid revolution axis only when the normals clearly span a 2D plane.
        if eigenvalues[0] / total < 0.02 and eigenvalues[1] / total > 0.05:
            axis = _fix_sign(eigenvectors[:, 0])
    return center, e1, e2, axis


def _deviation_field(
    vertices: np.ndarray,
    process: str,
    amplitude_mm: float,
    rng: np.random.Generator,
    mechanisms: list[dict[str, Any]] | None = None,
    *,
    normals: np.ndarray | None = None,
    wavelengths_mm: dict[str, Any] | None = None,
    min_wavelength_mm: float | None = None,
    diagnostics: dict[str, Any] | None = None,
) -> np.ndarray:
    """Process-conditioned SMS synthesis with a Gaussian-KL random component.

    Wavelengths are in millimetres on the true coordinates (the carrier
    mesh is in mm), so tool-mark spacing no longer scales with face size.
    ``min_wavelength_mm`` is the mesh alias guard from ``resolve_wavelengths``.
    The stochastic term follows the reference MATLAB workflow: a correlated
    Gaussian field is truncated to ten KL modes before being mixed with the
    deterministic CAPP/LLM-selected manufacturing mechanisms.
    """

    vertices = np.asarray(vertices, dtype=np.float64)
    center, e1, e2, axis = _local_frame(vertices, normals)
    centered = vertices - center
    u = centered @ e1
    v = centered @ e2
    extent = max(float(np.ptp(u)), float(np.ptp(v)), 1e-9)
    un = u / extent
    vn = v / extent

    default_weights = {
        "setup_form": 0.18,
        "machine_waviness": 0.22,
        "process_tool_marks": 0.48 if process in {"surface_grinding", "honing"} else 0.58,
        "stochastic_roughness": 0.22 if process in {"surface_grinding", "honing"} else 0.12,
    }
    if mechanisms:
        supplied = {
            str(item.get("name", "")): max(0.0, float(item.get("weight", 0.0)))
            for item in mechanisms
        }
        weights = {name: supplied.get(name, 0.0) for name in default_weights}
    else:
        weights = default_weights
    weight_sum = sum(weights.values())
    if weight_sum <= 1e-12:
        weights = default_weights
        weight_sum = sum(weights.values())
    weights = {name: value / weight_sum for name, value in weights.items()}

    resolved = resolve_wavelengths(process, wavelengths_mm, min_wavelength_mm)
    lam_w = max(float(resolved["resolved_mm"]["machine_waviness"]), 1e-6)
    lam_t = max(float(resolved["resolved_mm"]["process_tool_marks"]), 1e-6)
    nom_lam_t = max(float(resolved["nominal_mm"]["process_tool_marks"]), 1e-6)
    tool_marks_aliased = "process_tool_marks" in resolved.get("alias_clamped", [])
    two_pi = 2.0 * np.pi

    # 1st-2nd order form (Schleich, Anwer, Mathieu & Wartzack, CAD 50, 2014):
    # Full 2D quadric form basis spanning bow, crown, saddle, twist, and tilt.
    un2 = un**2 - float(np.mean(un**2))
    vn2 = vn**2 - float(np.mean(vn**2))
    uv = un * vn - float(np.mean(un * vn))
    setup_form = 0.52 * un2 - 0.30 * vn2 + 0.36 * uv + 0.26 * un + 0.18 * vn

    # Scale-aware non-separable 2D macro machine waviness (eliminates artificial
    # high-frequency Cartesian striping on large features while preserving 3rd-order undulation).
    lam_macro_w = max(lam_w, 0.28 * extent)
    machine_waviness = (
        0.65 * np.sin(two_pi * u / lam_macro_w + 0.4)
        + 0.50 * np.sin(two_pi * v / (1.32 * lam_macro_w) - 0.25)
        + 0.45 * np.cos(two_pi * (0.72 * u + 0.69 * v) / (1.18 * lam_macro_w) + 0.65)
    )

    revolved = process in _HOLE_PROCESSES or process == "turning"
    alias_redistribution: dict[str, Any] = {
        "tool_marks_alias_clamped": bool(tool_marks_aliased),
        "nominal_tool_mark_wavelength_mm": nom_lam_t,
        "resolved_tool_mark_wavelength_mm": lam_t,
    }
    if revolved and axis is not None:
        axial = centered @ axis
        radial = centered - axial[:, None] * axis
        reference = np.array([1.0, 0.0, 0.0])
        if abs(float(np.dot(reference, axis))) > 0.9:
            reference = np.array([0.0, 1.0, 0.0])
        b1 = reference - float(np.dot(reference, axis)) * axis
        b1 = b1 / max(float(np.linalg.norm(b1)), 1e-12)
        b2 = np.cross(axis, b1)
        theta = np.arctan2(radial @ b2, radial @ b1)
        mean_radius = max(float(np.mean(np.linalg.norm(radial, axis=1))), 1e-6)
        circumference = two_pi * mean_radius
        guard = max(float(resolved["alias_guard_min_wavelength_mm"]), 1e-6)
        if tool_marks_aliased:
            ax_n = axial / extent
            process_tool_marks = (
                0.60 * np.cos(3.0 * theta + 1.4 * ax_n)
                + 0.45 * np.sin(2.0 * theta - 2.2 * ax_n + 0.5)
            )
            alias_redistribution["mode"] = "revolved_macro_lobing_surrogate"
        else:
            n_theta = int(
                np.clip(round(circumference / lam_t), 3, max(3, int(circumference / guard)))
            )
            process_tool_marks = np.sin(n_theta * theta + two_pi * axial / lam_t)
            if process == "honing":
                process_tool_marks = process_tool_marks + 0.4 * np.sin(
                    n_theta * theta - two_pi * axial / (1.2 * lam_t)
                )
        ax_n = axial / extent
        ax_n2 = ax_n**2 - float(np.mean(ax_n**2))
        setup_form = setup_form + 0.40 * ax_n + 0.28 * ax_n2 + 0.25 * np.cos(2.0 * theta + 0.35)
    elif tool_marks_aliased:
        # Micro feed marks (e.g. 0.5 mm) cannot be resolved on a 2 mm macro mesh.
        # Attenuate the clamped high-frequency ripple and represent macro step-over pass
        # transitions via low-order 2D DCT modes (Schleich & Anwer 2014).
        resolve_ratio = float(np.clip(nom_lam_t / lam_t, 0.0, 1.0))
        lam_step = max(0.22 * extent, 24.0, float(resolved["alias_guard_min_wavelength_mm"]))
        macro_pass_modes = (
            0.55 * np.cos(np.pi * (un + 0.5) * 2.0 + 0.35) * np.cos(np.pi * (vn + 0.5) * 1.0)
            + 0.45 * np.sin(two_pi * (0.85 * u - 0.52 * v) / lam_step + 0.2)
            + 0.35 * np.cos(two_pi * (0.40 * u + 0.91 * v) / (1.25 * lam_step) - 0.4)
        )
        clamped_ripple = np.sin(two_pi * u / lam_t + 0.8) + 0.55 * np.sin(
            two_pi * v / (1.37 * lam_t) - 0.3
        )
        process_tool_marks = (1.0 - resolve_ratio) * macro_pass_modes + resolve_ratio * clamped_ripple
        alias_redistribution.update(
            {
                "mode": "attenuated_subgrid_ripple_plus_macro_dct_pass_modes",
                "resolvable_ripple_share": round(resolve_ratio, 4),
                "macro_pass_wavelength_mm": round(lam_step, 3),
            }
        )
    elif process == "surface_grinding":
        process_tool_marks = np.sin(two_pi * u / lam_t) + 0.15 * np.sin(
            two_pi * v / (3.0 * lam_t) + 0.5
        )
    else:
        process_tool_marks = np.sin(two_pi * u / lam_t + 0.8) + 0.55 * np.sin(
            two_pi * v / (1.37 * lam_t) - 0.3
        )

    kl_audit: dict[str, Any] = {}
    # Schleich, Anwer, Mathieu & Wartzack (CAD 2014) feature-scale adaptive correlation length:
    # macro-correlated Gaussian random field (l_c ~ 0.22 * L_face) instead of mesh-edge static.
    if extent >= 12.0:
        macro_lc = float(np.clip(0.22 * extent, 6.0, 160.0))
    else:
        macro_lc = max(0.28 * extent, 1e-6)
    correlation_length_mm = max(
        macro_lc,
        float(resolved["alias_guard_min_wavelength_mm"]),
        1e-6,
    )
    if weights["stochastic_roughness"] > 1e-12:
        stochastic_roughness = _gaussian_kl_field(
            vertices,
            rng,
            correlation_length_mm,
            mode_count=KL_DEFAULT_MODE_COUNT,
            diagnostics=kl_audit,
        )
    else:
        stochastic_roughness = np.zeros(len(vertices), dtype=np.float64)
        kl_audit = {
            "solver": "not_used_zero_stochastic_weight",
            "correlation_length_mm": correlation_length_mm,
            "requested_mode_count": KL_DEFAULT_MODE_COUNT,
            "retained_mode_count": 0,
        }
    field = (
        weights["setup_form"] * setup_form
        + weights["machine_waviness"] * machine_waviness
        + weights["process_tool_marks"] * process_tool_marks
        + weights["stochastic_roughness"] * stochastic_roughness
    )
    field = field - float(np.mean(field))
    max_abs = max(float(np.max(np.abs(field))), 1e-9)
    if diagnostics is not None:
        diagnostics.update(
            {
                "synthesis": "schleich_anwer_2014_macro_form_plus_gaussian_kl_field",
                "component_weights_normalized": weights,
                "amplitude_normalization": "zero_mean_then_max_abs_equals_amplitude_mm",
                "macro_waviness_wavelength_mm": round(lam_macro_w, 3),
                "alias_energy_redistribution": alias_redistribution,
                "gaussian_kl": kl_audit,
            }
        )
    return amplitude_mm * field / max_abs


def _shared_systematic_vector(key: str, amplitude_mm: float) -> np.ndarray:
    """Deterministic setup/operation-shared small-displacement prior.

    The direction is stable for a setup or operation and therefore correlates
    all participating faces. Its small magnitude is a declared surrogate until
    a measured machine/fixture error map is supplied.
    """

    digest = hashlib.blake2b(str(key).encode("utf-8"), digest_size=24).digest()
    raw = np.frombuffer(digest, dtype=np.uint8)[:3].astype(np.float64) - 127.5
    norm = max(float(np.linalg.norm(raw)), 1e-12)
    return raw / norm * max(float(amplitude_mm), 0.0) * 0.08


def _colorize_global(mesh: trimesh.Trimesh, deviation: np.ndarray, bound_mm: float) -> None:
    """Skin Model Shape colour-scale technique (Schleich et al., CAD 50, 2014):
    one part-global symmetric deviation scale so that colour encodes the signed
    deviation magnitude everywhere, exactly like a CMM inspection colour map."""

    normalized = np.clip((deviation / max(bound_mm, 1e-9) + 1.0) * 0.5, 0.0, 1.0)
    mesh.visual.vertex_colors = (plt.get_cmap("jet")(normalized) * 255).astype(np.uint8)


def _colorize_magnitude_contrast(
    mesh: trimesh.Trimesh,
    deviation: np.ndarray,
    bound_mm: float,
    *,
    gamma: float = 0.55,
) -> None:
    """High-contrast mesh display without changing the physical SMS.

    Colour encodes absolute deviation magnitude: nominal is dark blue and the
    robust display bound is red. A declared power-law display transform makes
    small but non-zero deviations visible while the underlying signed values
    remain available in the NPZ and the audit JSON.
    """

    physical_ratio = np.clip(
        np.abs(np.asarray(deviation, dtype=np.float64)) / max(float(bound_mm), 1e-9),
        0.0,
        1.0,
    )
    display_ratio = np.power(physical_ratio, float(gamma))
    mesh.visual.vertex_colors = (
        plt.get_cmap("jet")(display_ratio) * 255
    ).astype(np.uint8)


def _shared_boundary_vertex_values(
    vertices: np.ndarray,
    values: np.ndarray,
    *,
    tolerance_mm: float | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Average display scalars at geometrically coincident mesh vertices.

    CAD Faces are meshed independently, so a geometric edge normally appears
    twice in the combined surface carrier.  Keeping different colours on those
    duplicate points creates a visible colour seam even though the point
    positions coincide.  This helper changes only the display scalar: the
    physical deviation and displaced geometry remain untouched.
    """

    vertices = np.asarray(vertices, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)
    if len(vertices) != len(values):
        raise ValueError("vertices and values must have the same length")
    if len(vertices) == 0:
        return values.copy(), {
            "method": "coincident_nominal_vertex_average",
            "vertex_count": 0,
            "shared_vertex_count": 0,
            "physical_data_modified": False,
        }
    model_extent = max(float(np.ptp(vertices, axis=0).max()), 1.0)
    tolerance = float(tolerance_mm or max(model_extent * 1e-8, 1e-9))
    quantized = np.rint(vertices / tolerance).astype(np.int64)
    _, inverse, counts = np.unique(
        quantized, axis=0, return_inverse=True, return_counts=True
    )
    sums = np.bincount(inverse, weights=values)
    averaged_by_group = sums / np.maximum(counts, 1)
    smoothed = averaged_by_group[inverse]
    shared_mask = counts[inverse] > 1
    return smoothed, {
        "method": "coincident_nominal_vertex_average",
        "scalar_location": "mesh_vertices",
        "triangle_interpolation": "gouraud_linear_vertex_interpolation",
        "tolerance_mm": tolerance,
        "vertex_count": int(len(vertices)),
        "shared_vertex_count": int(np.count_nonzero(shared_mask)),
        "shared_position_group_count": int(np.count_nonzero(counts > 1)),
        "maximum_display_adjustment_mm": float(
            np.max(np.abs(smoothed - values)) if len(values) else 0.0
        ),
        "physical_data_modified": False,
        "geometry_modified": False,
    }


def _mesh_vertex_colour_diffusion(
    vertices: np.ndarray,
    triangles: np.ndarray,
    values: np.ndarray,
    *,
    iterations: int = 30,
    relaxation: float = 0.40,
    tolerance_mm: float | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Smooth display colours over mesh edges and coincident Face boundaries.

    The detailed SMS geometry and physical deviation samples are not changed.
    A few relaxed graph-diffusion steps remove hard colour seams while retaining
    the underlying tool-mark/waviness mesh form.
    """

    vertices = np.asarray(vertices, dtype=np.float64)
    triangles = np.asarray(triangles, dtype=np.int64)
    source = np.asarray(values, dtype=np.float64)
    if len(vertices) != len(source):
        raise ValueError("vertices and values must have the same length")
    if len(source) == 0:
        return source.copy(), {
            "method": "mesh_graph_colour_diffusion_with_coincident_boundary_links",
            "iterations": 0,
            "physical_data_modified": False,
            "geometry_modified": False,
        }

    step_count = max(int(iterations), 0)
    alpha = float(np.clip(relaxation, 0.0, 1.0))
    n = len(source)
    a, b, c = triangles.T
    degree = (
        np.bincount(a, minlength=n)
        + np.bincount(b, minlength=n)
        + np.bincount(b, minlength=n)
        + np.bincount(c, minlength=n)
        + np.bincount(c, minlength=n)
        + np.bincount(a, minlength=n)
    ).astype(np.float64)

    model_extent = max(float(np.ptp(vertices, axis=0).max()), 1.0)
    tolerance = float(tolerance_mm or max(model_extent * 1e-8, 1e-9))
    quantized = np.rint(vertices / tolerance).astype(np.int64)
    _, inverse, counts = np.unique(
        quantized, axis=0, return_inverse=True, return_counts=True
    )
    shared_mask = counts[inverse] > 1

    result = source.copy()
    for _ in range(step_count):
        neighbour_sum = np.bincount(a, weights=result[b], minlength=n)
        neighbour_sum += np.bincount(b, weights=result[a], minlength=n)
        neighbour_sum += np.bincount(b, weights=result[c], minlength=n)
        neighbour_sum += np.bincount(c, weights=result[b], minlength=n)
        neighbour_sum += np.bincount(c, weights=result[a], minlength=n)
        neighbour_sum += np.bincount(a, weights=result[c], minlength=n)
        group_mean = (
            np.bincount(inverse, weights=result) / np.maximum(counts, 1)
        )[inverse]
        local_mean = (neighbour_sum + group_mean) / np.maximum(degree + 1.0, 1.0)
        result = (1.0 - alpha) * result + alpha * local_mean

    # Finish with an exact common display value at duplicated CAD boundaries.
    final_group_mean = (
        np.bincount(inverse, weights=result) / np.maximum(counts, 1)
    )[inverse]
    result[shared_mask] = final_group_mean[shared_mask]
    source_center = float(np.median(source))
    result_center = float(np.median(result))
    source_bound = float(np.percentile(np.abs(source - source_center), 99.0))
    result_bound = float(np.percentile(np.abs(result - result_center), 99.0))
    amplitude_gain = source_bound / result_bound if result_bound > 1e-12 else 1.0
    result = source_center + (result - result_center) * amplitude_gain
    before_tv = float(
        np.mean(
            np.concatenate(
                (np.abs(source[a] - source[b]), np.abs(source[b] - source[c]), np.abs(source[c] - source[a]))
            )
        )
    ) if len(triangles) else 0.0
    after_tv = float(
        np.mean(
            np.concatenate(
                (np.abs(result[a] - result[b]), np.abs(result[b] - result[c]), np.abs(result[c] - result[a]))
            )
        )
    ) if len(triangles) else 0.0
    return result, {
        "method": "mesh_graph_colour_diffusion_with_coincident_boundary_links",
        "iterations": step_count,
        "relaxation": alpha,
        "tolerance_mm": tolerance,
        "shared_vertex_count": int(np.count_nonzero(shared_mask)),
        "mean_mesh_edge_colour_jump_before_mm": before_tv,
        "mean_mesh_edge_colour_jump_after_mm": after_tv,
        "maximum_display_adjustment_mm": float(np.max(np.abs(result - source))),
        "part_global_q99_amplitude_gain": float(amplitude_gain),
        "amplitude_preservation": "part-global q99 absolute deviation after colour diffusion",
        "physical_data_modified": False,
        "geometry_modified": False,
    }


def render_deviation_heatmap(
    vertices: np.ndarray,
    normals: np.ndarray,
    deviations_mm: np.ndarray,
    triangles: np.ndarray,
    magnification: float,
    output_path: Path,
    *,
    title: str = "Predictive Skin Model Shape",
    colour_values_mm: np.ndarray | None = None,
    signed_colours: bool = True,
    display_note: str | None = None,
    show_mesh_edges: bool = False,
    cell_colours: bool = False,
    maximum_display_triangles: int | None = None,
    image_width: int = 3200,
    image_height: int = 2300,
    mesh_edge_width: float = 1.1,
    mesh_edge_colour: tuple[float, float, float] = (0.035, 0.035, 0.035),
    full_colour_range: bool = False,
    colour_map: str | None = None,
    modelled_vertex_mask: np.ndarray | None = None,
    include_annotations: bool = True,
) -> Path:
    """Full-part point-coloured deviation map with a signed colourbar.

    The geometry is displaced along vertex normals by ``deviation * magnification``
    (visual exaggeration, stated in the caption).  VTK receives one scalar per
    mesh vertex and interpolates it inside every triangle, avoiding the flat
    per-facet colours used by the previous ``Poly3DCollection`` renderer.
    """

    # The bundled VTK build still references the NumPy 1.20 ``np.bool`` alias.
    # Restore that compatibility name locally before importing its bridge.
    if "bool" not in np.__dict__:
        np.bool = np.bool_  # type: ignore[attr-defined]
    # Import only the renderer's modules, avoiding optional Qt/Infovis DLLs.
    from types import SimpleNamespace
    import vtkmodules.vtkCommonCore as core
    import vtkmodules.vtkCommonDataModel as model
    import vtkmodules.vtkFiltersCore as filters
    import vtkmodules.vtkFiltersExtraction as extraction
    import vtkmodules.vtkRenderingCore as rendering
    import vtkmodules.vtkRenderingAnnotation as annotation
    import vtkmodules.vtkRenderingOpenGL2
    import vtkmodules.vtkRenderingFreeType
    vtk = SimpleNamespace(**{name: getattr(module, name) for module in
          (core, model, filters, extraction, rendering, annotation)
          for name in dir(module) if name.startswith('vtk') or name.startswith('VTK_')})
    from vtkmodules.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray

    vertices = np.asarray(vertices, dtype=np.float64)
    normals = np.asarray(normals, dtype=np.float64)
    deviations_mm = np.asarray(deviations_mm, dtype=np.float64)
    triangles = np.asarray(triangles, dtype=np.int64)
    colour_values = np.asarray(
        deviations_mm if colour_values_mm is None else colour_values_mm,
        dtype=np.float64,
    )
    if len(colour_values) != len(vertices):
        raise ValueError("colour_values_mm must contain one scalar per vertex")
    displaced = vertices + normals * deviations_mm[:, None] * float(magnification)
    colour_scalars_um = colour_values * 1000.0
    if not signed_colours:
        colour_scalars_um = np.abs(colour_scalars_um)
    finite_values = colour_scalars_um[np.isfinite(colour_scalars_um)]
    bound_um = max(float(np.max(np.abs(finite_values)) if full_colour_range else
                         np.percentile(np.abs(finite_values), 99.0)), 1e-6)
    if modelled_vertex_mask is not None:
        colour_scalars_um = colour_scalars_um.copy()
        colour_scalars_um[~np.asarray(modelled_vertex_mask,dtype=bool)] = np.nan

    points = vtk.vtkPoints()
    points.SetData(numpy_to_vtk(displaced.astype(np.float32), deep=True))
    packed_faces = np.column_stack(
        (np.full(len(triangles), 3, dtype=np.int64), triangles)
    ).ravel()
    cells = vtk.vtkCellArray()
    cells.SetCells(
        len(triangles), numpy_to_vtkIdTypeArray(packed_faces, deep=True)
    )
    polydata = vtk.vtkPolyData()
    polydata.SetPoints(points)
    polydata.SetPolys(cells)
    scalars = numpy_to_vtk(colour_scalars_um.astype(np.float32), deep=True)
    scalars.SetName(
        "Signed deviation from nominal (µm)"
        if signed_colours
        else "Deviation magnitude from nominal (µm)"
    )
    polydata.GetPointData().SetScalars(scalars)

    render_source: Any = polydata
    edge_source: Any = polydata
    if maximum_display_triangles and len(triangles) > maximum_display_triangles:
        # A display-only decimation keeps the paper-style triangle lattice readable
        # on dense production meshes.  The archived SMS mesh and deviations remain
        # untouched and continue to drive tolerance evaluation.
        decimator = vtk.vtkDecimatePro()
        decimator.SetInputData(polydata)
        decimator.SetTargetReduction(
            max(0.0, 1.0 - float(maximum_display_triangles) / len(triangles))
        )
        decimator.PreserveTopologyOn()
        decimator.BoundaryVertexDeletionOff()
        decimator.SplittingOff()
        decimator.Update()
        edge_source = decimator.GetOutput()

    if cell_colours:
        # Schleich et al.'s mesh-based visualisation maps the distance between
        # corresponding element centroids to the mesh element.  For a linear
        # vertex field this is the arithmetic mean of the three vertex values.
        point_to_cell = vtk.vtkPointDataToCellData()
        point_to_cell.SetInputData(render_source)
        point_to_cell.PassPointDataOn()
        point_to_cell.Update()
        render_source = point_to_cell.GetOutput()

    lookup = vtk.vtkLookupTable()
    lookup.SetNumberOfTableValues(256)
    lookup.SetTableRange(-bound_um if signed_colours else 0.0, bound_um)
    lookup.Build()
    lookup.SetNanColor(171/255,181/255,192/255,1)
    rgba = plt.get_cmap(colour_map or "jet")(np.linspace(0.0, 1.0, 256))
    for index, colour in enumerate(rgba):
        lookup.SetTableValue(index, *(float(value) for value in colour))

    mapper = vtk.vtkPolyDataMapper()
    mapper.SetInputData(render_source)
    mapper.SetLookupTable(lookup)
    mapper.SetScalarRange(-bound_um if signed_colours else 0.0, bound_um)
    if cell_colours:
        mapper.SetScalarModeToUseCellData()
        mapper.InterpolateScalarsBeforeMappingOff()
    else:
        mapper.SetScalarModeToUsePointData()
        mapper.InterpolateScalarsBeforeMappingOn()
    actor = vtk.vtkActor()
    actor.SetMapper(mapper)
    # Colour carries the deviation value.  Lighting is disabled so triangle
    # normals cannot re-introduce a faceted light/dark pattern over the smooth
    # point-scalar interpolation.
    actor.GetProperty().LightingOff()
    actor.GetProperty().EdgeVisibilityOff()

    edge_actor = None
    if show_mesh_edges:
        # Overlay a readable triangle lattice on the full-resolution smoothly
        # interpolated colour surface.  This avoids replacing the colour field
        # with large, irregular decimation facets.
        edge_filter = vtk.vtkExtractEdges()
        edge_filter.SetInputData(edge_source)
        edge_mapper = vtk.vtkPolyDataMapper()
        edge_mapper.SetInputConnection(edge_filter.GetOutputPort())
        edge_mapper.ScalarVisibilityOff()
        edge_actor = vtk.vtkActor()
        edge_actor.SetMapper(edge_mapper)
        edge_actor.GetProperty().LightingOff()
        edge_actor.GetProperty().SetColor(*mesh_edge_colour)
        edge_actor.GetProperty().SetLineWidth(float(mesh_edge_width))

    renderer = vtk.vtkRenderer()
    renderer.SetBackground(1.0, 1.0, 1.0)
    renderer.AddActor(actor)
    if edge_actor is not None:
        renderer.AddActor(edge_actor)
    renderer.ResetCamera()
    camera = renderer.GetActiveCamera()
    center = displaced.mean(axis=0)
    _, _, principal_axes = np.linalg.svd(displaced - center, full_matrices=False)

    def fixed_sign(vector: np.ndarray) -> np.ndarray:
        pivot = int(np.argmax(np.abs(vector)))
        return -vector if vector[pivot] < 0 else vector

    long_axis = fixed_sign(principal_axes[0])
    width_axis = fixed_sign(principal_axes[1])
    thin_axis = fixed_sign(principal_axes[2])
    # 45-degree azimuth plus 45-degree elevation: the long part axis becomes
    # diagonal in the image, matching the established oblique SMS view.
    horizontal_view = long_axis + width_axis
    horizontal_view /= max(float(np.linalg.norm(horizontal_view)), 1e-12)
    view_vector = horizontal_view + thin_axis
    view_vector /= max(float(np.linalg.norm(view_vector)), 1e-12)
    view_up = thin_axis - float(np.dot(thin_axis, view_vector)) * view_vector
    view_up /= max(float(np.linalg.norm(view_up)), 1e-12)
    model_extent = max(float(np.ptp(displaced, axis=0).max()), 1.0)
    camera.SetFocalPoint(*(float(value) for value in center))
    camera.SetPosition(
        *(float(value) for value in center + view_vector * model_extent * 4.0)
    )
    camera.SetViewUp(*(float(value) for value in view_up))
    camera.SetParallelProjection(True)
    camera.OrthogonalizeViewUp()
    camera_right = np.cross(view_vector, view_up)
    camera_right /= max(float(np.linalg.norm(camera_right)), 1e-12)
    projected_height = float(np.ptp((displaced - center) @ view_up))
    projected_width = float(np.ptp((displaced - center) @ camera_right))
    viewport_aspect = float(image_width) / max(float(image_height), 1.0)
    # Reserve the top title band and the right-hand scalar-bar column.
    required_half_height = max(
        projected_height * 0.5 * 1.32,
        projected_width * 0.5 / (viewport_aspect * 0.80) * 1.12,
        1.0,
    )
    camera.SetParallelScale(required_half_height)
    renderer.ResetCameraClippingRange()

    scalar_bar = vtk.vtkScalarBarActor()
    scalar_bar.SetLookupTable(lookup)
    scalar_bar.SetTitle(
        "Deviation from nominal (µm)"
        if signed_colours
        else "Deviation magnitude (µm)"
    )
    scalar_bar.SetNumberOfLabels(7)
    scalar_bar.SetLabelFormat("%+.0f" if signed_colours else "%.0f")
    scalar_bar.SetPosition(0.865, 0.15)
    scalar_bar.SetWidth(0.07)
    scalar_bar.SetHeight(0.66)
    if hasattr(scalar_bar, "UnconstrainedFontSizeOn"):
        scalar_bar.UnconstrainedFontSizeOn()
    for text_property in (
        scalar_bar.GetTitleTextProperty(),
        scalar_bar.GetLabelTextProperty(),
    ):
        text_property.SetColor(0.05, 0.05, 0.05)
        text_property.SetFontFamilyToArial()
        text_property.SetFontSize(14)
        text_property.SetBold(False)
        text_property.SetItalic(False)
        text_property.SetShadow(False)
    if include_annotations:
        renderer.AddActor2D(scalar_bar)

    heading = vtk.vtkTextActor()
    heading.SetInput(title)
    heading.GetPositionCoordinate().SetCoordinateSystemToNormalizedViewport()
    heading.SetPosition(0.48, 0.965)
    heading_property = heading.GetTextProperty()
    heading_property.SetColor(0.04, 0.04, 0.04)
    heading_property.SetFontFamilyToArial()
    heading_property.SetFontSize(28)
    heading_property.SetBold(False)
    heading_property.SetJustificationToCentered()
    if include_annotations:
        renderer.AddActor2D(heading)

    subtitle = vtk.vtkTextActor()
    subtitle.SetInput(
        display_note
        or (
            f"point-interpolated {'signed deviation' if signed_colours else 'deviation magnitude'} "
            f"(99th-percentile bound {'±' if signed_colours else ''}{bound_um:.1f} µm), "
            f"geometry exaggerated ×{magnification:g}"
        )
    )
    subtitle.GetPositionCoordinate().SetCoordinateSystemToNormalizedViewport()
    subtitle.SetPosition(0.48, 0.925)
    subtitle_property = subtitle.GetTextProperty()
    subtitle_property.SetColor(0.10, 0.10, 0.10)
    subtitle_property.SetFontFamilyToArial()
    subtitle_property.SetFontSize(21)
    subtitle_property.SetJustificationToCentered()
    if include_annotations:
        renderer.AddActor2D(subtitle)

    window = vtk.vtkRenderWindow()
    window.SetOffScreenRendering(True)
    window.SetSize(int(image_width), int(image_height))
    window.SetMultiSamples(8)
    window.AddRenderer(renderer)
    window.Render()
    capture = vtk.vtkWindowToImageFilter()
    capture.SetInput(window)
    capture.SetInputBufferTypeToRGBA()
    capture.ReadFrontBufferOff()
    capture.Update()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    from vtkmodules.util.numpy_support import vtk_to_numpy
    from PIL import Image
    image_data = capture.GetOutput()
    width, height, _ = image_data.GetDimensions()
    pixels = vtk_to_numpy(image_data.GetPointData().GetScalars()).reshape(height, width, -1)
    Image.fromarray(np.flipud(pixels)).save(output_path)
    window.Finalize()
    return output_path


def _representative_surface_plot(
    process: str,
    amplitude_mm: float,
    mechanisms: list[dict[str, Any]],
    face_id: int,
    output_path: Path,
    wavelengths_mm: dict[str, Any] | None = None,
    min_wavelength_mm: float | None = None,
) -> Path:
    # A physically sized 20 x 20 mm patch: waviness and tool-mark wavelengths
    # are millimetre quantities, so the axes are true local millimetres.
    half_size_mm = 10.0
    grid = np.linspace(-half_size_mm, half_size_mm, 140)
    x, y = np.meshgrid(grid, grid)
    rng = np.random.default_rng(SMS_RANDOM_SEED + face_id * 7919 + 991)
    vertices = np.column_stack([x.ravel(), y.ravel(), np.zeros(x.size)])
    values = _deviation_field(
        vertices,
        process,
        amplitude_mm,
        rng,
        mechanisms,
        wavelengths_mm=wavelengths_mm,
        min_wavelength_mm=min_wavelength_mm,
    ).reshape(x.shape)
    bound_um = max(float(np.max(np.abs(values * 1000.0))), 1e-9)
    norm = TwoSlopeNorm(vmin=-bound_um, vcenter=0.0, vmax=bound_um)
    figure = plt.figure(figsize=(7.2, 4.6), dpi=300)
    axis = figure.add_subplot(111, projection="3d")
    surface = axis.plot_surface(
        x,
        y,
        values * 1000.0,
        cmap="coolwarm",
        norm=norm,
        linewidth=0,
        antialiased=True,
        rcount=110,
        ccount=110,
    )
    axis.set_title(f"Predictive SMS · face {face_id} · {process}")
    axis.set_xlabel("Local u (mm)")
    axis.set_ylabel("Local v (mm)")
    axis.set_zlabel("Deviation (μm)")
    figure.colorbar(surface, ax=axis, shrink=0.64, pad=0.08, label="Deviation (μm)")
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=600, bbox_inches="tight")
    figure.savefig(output_path.with_suffix(".svg"), bbox_inches="tight")
    figure.savefig(output_path.with_suffix(".pdf"), bbox_inches="tight")
    figure.savefig(output_path.with_suffix(".tiff"), dpi=600, bbox_inches="tight")
    plt.close(figure)
    return output_path


def _mesh_max_edge(mesh: trimesh.Trimesh) -> float:
    if len(mesh.faces) == 0:
        return 0.0
    edges = np.vstack(
        (mesh.faces[:, [0, 1]], mesh.faces[:, [1, 2]], mesh.faces[:, [2, 0]])
    )
    return float(np.max(np.linalg.norm(mesh.vertices[edges[:, 0]] - mesh.vertices[edges[:, 1]], axis=1)))


def _mesh_median_edge(mesh: trimesh.Trimesh) -> float:
    if len(mesh.faces) == 0:
        return 0.0
    edges = np.vstack(
        (mesh.faces[:, [0, 1]], mesh.faces[:, [1, 2]], mesh.faces[:, [2, 0]])
    )
    return float(
        np.median(
            np.linalg.norm(mesh.vertices[edges[:, 0]] - mesh.vertices[edges[:, 1]], axis=1)
        )
    )


def _refine_surface_mesh(mesh: trimesh.Trimesh, target_max_edge_mm: float) -> trimesh.Trimesh:
    current_max_edge = _mesh_max_edge(mesh)
    if current_max_edge <= target_max_edge_mm:
        return mesh.copy()
    edge_ratio = current_max_edge / target_max_edge_mm
    required_iterations = 1
    while edge_ratio > 1.0:
        edge_ratio *= 0.5
        required_iterations += 1
    vertices, faces = trimesh.remesh.subdivide_to_size(
        mesh.vertices,
        mesh.faces,
        max_edge=target_max_edge_mm,
        max_iter=max(1, min(9, required_iterations)),
    )
    # Subdivision preserves the carrier winding. An isolated open face cannot
    # determine the inside/outside of the solid and must not be re-oriented here.
    return trimesh.Trimesh(vertices=vertices, faces=faces, process=False)


def _sms_carrier_meshes(
    step_path: Path,
    mbd: dict[str, Any],
    output_dir: Path,
) -> tuple[list[trimesh.Trimesh | None], dict[str, Any]]:
    solver_summary = mbd.get("solver_mesh_mapping", {})
    solver_cache = output_dir / "solver_semantic_mesh.npz"
    if solver_summary.get("mesh_role") == "solver_mesh" and solver_cache.is_file():
        payload = np.load(solver_cache, allow_pickle=False)
        vertices = np.asarray(payload["vertices"], dtype=np.float64)
        triangles = np.asarray(payload["triangles"], dtype=np.int64)
        whole_carrier = trimesh.Trimesh(vertices=vertices, faces=triangles, process=False)
        volume_before = float(whole_carrier.volume)
        watertight = bool(whole_carrier.is_watertight)
        if watertight:
            # Scope is one manufacturing solid. Preserve opposite winding of
            # nested cavity shells instead of making every component positive.
            whole_carrier.fix_normals(multibody=False)
            triangles = np.asarray(whole_carrier.faces, dtype=np.int64)
        orientation_audit = {
            'method': 'consistent outward winding on the complete closed solver shell',
            'watertight_carrier': watertight,
            'signed_volume_before_mm3': volume_before,
            'signed_volume_after_mm3': float(whole_carrier.volume),
            'normal_direction': 'outward' if watertight else 'unverified_open_carrier',
            'triangle_order_preserved': True,
            'triangle_vertices_modified': False,
        }
        qif_face_ids = np.asarray(payload["triangle_qif_face_ids"], dtype=np.int64)
        qif_to_ap242 = {
            int(key): [int(value) for value in values]
            for key, values in mbd.get("cross_standard", {})
            .get("qif_face_to_ap242_faces", {})
            .items()
        }
        face_count = max(
            len(mbd.get("faces", [])),
            1 + max((value for values in qif_to_ap242.values() for value in values), default=-1),
        )
        ap242_labels = np.full(len(triangles), -1, dtype=np.int64)
        ambiguous = 0
        for index, qif_face_id in enumerate(qif_face_ids):
            candidates = qif_to_ap242.get(int(qif_face_id), [])
            if candidates:
                ap242_labels[index] = candidates[0]
                ambiguous += int(len(candidates) > 1)
        meshes: list[trimesh.Trimesh | None] = []
        for face_id in range(face_count):
            selected = ap242_labels == face_id
            if not np.any(selected):
                meshes.append(None)
                continue
            mesh = trimesh.Trimesh(vertices=vertices, faces=triangles[selected], process=False)
            mesh.remove_unreferenced_vertices()
            meshes.append(mesh)
        return meshes, {
            "source_role": "ANSYS_SOLID187_surface_mesh_derived_SMS_carrier",
            "orientation_audit": orientation_audit,
            "source_engine": solver_summary.get("source_engine"),
            "input_triangle_count": int(len(triangles)),
            "mapped_triangle_count": int(np.sum(ap242_labels >= 0)),
            "unmapped_triangle_count": int(np.sum(ap242_labels < 0)),
            "ambiguous_triangle_count": int(ambiguous),
            "face_assignment": "QIF Face -> audited AP242/QIF crosswalk -> AP242 Face",
            "scientific_boundary": (
                "The original SOLID187 exterior mesh supplies topology and semantic regions; "
                "uniform subdivision is a visualization/surface-sampling operation, not a new FEA solution."
            ),
        }
    _, meshes = mesh_step_faces(step_path)
    return meshes, {
        "source_role": "AP242_nominal_surface_proxy_SMS_carrier",
        "orientation_audit": {'method':'native oriented AP242 B-Rep tessellation',
                              'normal_direction':'native_BRep_orientation'},
        "source_engine": "OpenCASCADE B-Rep face tessellation",
        "input_triangle_count": int(sum(len(mesh.faces) for mesh in meshes if mesh is not None)),
        "mapped_triangle_count": None,
        "unmapped_triangle_count": None,
        "ambiguous_triangle_count": None,
        "face_assignment": "native AP242 B-Rep Face order",
        "scientific_boundary": (
            "No verified solver mesh was available; this carrier is a refined nominal AP242 surface proxy "
            "and must not be reported as an ANSYS result."
        ),
    }


def generate_skin_model(
    step_path: Path,
    mbd: dict[str, Any],
    capp: dict[str, Any],
    output_dir: Path,
    sms_program: dict[str, Any] | None = None,
    *,
    include_stock_prior: bool = False,
) -> dict[str, Any]:
    meshes, mesh_audit = _sms_carrier_meshes(step_path, mbd, output_dir)
    constraints = _face_constraints(mbd)
    processes = _face_processes(capp)
    model_bounds = np.vstack(
        [mesh.bounds for mesh in meshes if mesh is not None]
    )
    model_extent = float(np.ptp(model_bounds.reshape(-1, 3), axis=0).max())
    input_max_edge_mm = max(
        (_mesh_max_edge(mesh) for mesh in meshes if mesh is not None),
        default=0.0,
    )
    is_solver_carrier = str(mesh_audit.get("source_role", "")).startswith("ANSYS_SOLID187")
    # The audited solver carrier supports a denser sampling grid, which widens
    # the alias-free wavelength band of the physical mechanism synthesis.
    base_target_max_edge_mm = (
        max(1.0, min(4.0, model_extent / 200.0))
        if is_solver_carrier
        else max(1.0, min(5.0, model_extent / 160.0))
    )
    subdivision_ratio_limit = 128.0 if is_solver_carrier else 32.0
    # A solver carrier already has an engineering mesh and can support a denser SMS
    # sampling grid.  A proxy starts from sparse CAD tessellation, so its refinement is
    # deliberately capped more tightly to avoid creating false numerical precision.
    target_max_edge_mm = max(
        base_target_max_edge_mm,
        input_max_edge_mm / subdivision_ratio_limit,
    )
    input_triangle_count = int(sum(len(mesh.faces) for mesh in meshes if mesh is not None))
    scene = trimesh.Scene()
    metrics: list[dict[str, Any]] = []
    representative: tuple[float, int, str, float, list[dict[str, Any]]] | None = None
    program_by_face = {
        int(item["face_id"]): item for item in (sms_program or {}).get("faces", [])
    }
    physical_vertices: list[np.ndarray] = []
    physical_normals: list[np.ndarray] = []
    physical_deviations: list[np.ndarray] = []
    physical_systematic_deviations: list[np.ndarray] = []
    physical_random_deviations: list[np.ndarray] = []
    physical_triangles: list[np.ndarray] = []
    physical_triangle_face_ids: list[np.ndarray] = []
    physical_vertex_face_ids: list[np.ndarray] = []
    vertex_offset = 0
    colored_meshes: list[tuple[int, trimesh.Trimesh, np.ndarray]] = []

    for face_id, source_mesh in enumerate(meshes):
        if source_mesh is None:
            continue
        source_mesh = _refine_surface_mesh(source_mesh, target_max_edge_mm)
        process = processes.get(face_id, "unprocessed_nominal")
        constraint = constraints.get(face_id)
        program_face = program_by_face.get(face_id, {})
        operation_models = list(program_face.get("operation_models") or [])
        if operation_models:
            final_operation = operation_models[-1]
            process = str(final_operation.get("process_id", process))
            mechanisms = list(final_operation.get("mechanisms") or program_face.get("mechanisms", []))
            nominal_wavelengths = final_operation.get("wavelengths_mm") or (
                program_face.get("calibration") or {}
            ).get("wavelengths_mm")
            amplitude = float(
                sum(
                    float(item.get("amplitude_mm", 0.0))
                    * float(item.get("retention_factor", 1.0))
                    for item in operation_models
                )
            )
        else:
            mechanisms = []
            nominal_wavelengths = None
            amplitude = 0.0
        median_edge_mm = _mesh_median_edge(source_mesh)
        alias_guard_mm = 3.0 * median_edge_mm
        wavelength_audit = resolve_wavelengths(
            process if process != "unprocessed_nominal" else "finish_milling",
            nominal_wavelengths,
            alias_guard_mm,
        )
        magnification = min(
            SMS_MAX_VISUAL_MAGNIFICATION,
            max(1.0, model_extent * 0.008 / max(amplitude, 1e-9)),
        )
        normals = np.asarray(source_mesh.vertex_normals, dtype=np.float64)
        systematic_deviation = np.zeros(len(source_mesh.vertices), dtype=np.float64)
        random_deviation = np.zeros(len(source_mesh.vertices), dtype=np.float64)
        stage_audits: list[dict[str, Any]] = []
        effective_operation_history: list[dict[str, Any]] = []
        if not operation_models and include_stock_prior:
            # Optional declared stock-surface prior (unmachined cast/rolled blank macro undulation).
            # Explicitly tagged as stock_surface_prior so audit reports never conflate it with CAPP.
            stock_amp = 0.012
            process = "stock_surface_prior"
            amplitude = stock_amp
            stock_seed = SMS_RANDOM_SEED + face_id * 7919 + 503
            stock_sys_audit: dict[str, Any] = {}
            stock_rnd_audit: dict[str, Any] = {}
            stock_mechs = [
                {"name": "setup_form", "weight": 0.45},
                {"name": "stochastic_roughness", "weight": 0.55},
            ]
            systematic_deviation = _deviation_field(
                source_mesh.vertices,
                "rough_milling",
                stock_amp * 0.45,
                np.random.default_rng(stock_seed),
                [{"name": "setup_form", "weight": 1.0}],
                normals=normals,
                min_wavelength_mm=alias_guard_mm,
                diagnostics=stock_sys_audit,
            )
            random_deviation = _deviation_field(
                source_mesh.vertices,
                "rough_milling",
                stock_amp * 0.55,
                np.random.default_rng(stock_seed + 17),
                [{"name": "stochastic_roughness", "weight": 1.0}],
                normals=normals,
                min_wavelength_mm=alias_guard_mm,
                diagnostics=stock_rnd_audit,
            )
            stock_stage = {
                "operation_no": 0,
                "setup_id": "BLANK-STOCK",
                "process_id": "stock_surface_prior",
                "amplitude_mm": stock_amp,
                "retention_factor": 1.0,
                "mechanisms": stock_mechs,
                "wavelengths_mm": wavelength_audit["nominal_mm"],
                "propagation_role": "declared_unmachined_stock_prior",
            }
            effective_operation_history.append(stock_stage)
            stage_audits.append(
                {
                    "operation_no": 0,
                    "setup_id": "BLANK-STOCK",
                    "process_id": "stock_surface_prior",
                    "amplitude_mm": stock_amp,
                    "retention_factor": 1.0,
                    "systematic_share": 0.45,
                    "random_share": 0.55,
                    "systematic_field": stock_sys_audit,
                    "random_field": stock_rnd_audit,
                }
            )
        for stage_index, operation_model in enumerate(operation_models):
            stage_process = str(operation_model.get("process_id") or process)
            stage_amplitude = float(operation_model.get("amplitude_mm", 0.0))
            retention = float(operation_model.get("retention_factor", 1.0))
            stage_mechanisms = list(operation_model.get("mechanisms") or [])
            supplied = {
                str(item.get("name")): max(0.0, float(item.get("weight", 0.0)))
                for item in stage_mechanisms
            }
            # When micro-scale process_tool_marks cannot be resolved on the macro carrier mesh
            # (alias-clamped), redistribute 55% of that sub-grid energy to the macro Gaussian KL
            # random field (Schleich & Anwer 2014) so sub-grid roughness does not inflate fake stripes.
            stage_wl = resolve_wavelengths(stage_process, operation_model.get("wavelengths_mm"), alias_guard_mm)
            effective_mechs = stage_mechanisms
            if (
                "process_tool_marks" in stage_wl.get("alias_clamped", [])
                and supplied.get("process_tool_marks", 0.0) > 1e-12
                and supplied.get("stochastic_roughness", 0.0) > 1e-12
            ):
                transfer = 0.55 * supplied["process_tool_marks"]
                supplied["process_tool_marks"] -= transfer
                supplied["stochastic_roughness"] += transfer
                effective_mechs = [
                    {"name": name, "weight": round(val, 6)} for name, val in supplied.items()
                ]
            weight_total = max(sum(supplied.values()), 1e-12)
            random_share = supplied.get("stochastic_roughness", 0.0) / weight_total
            systematic_share = max(0.0, 1.0 - random_share)
            deterministic_mechanisms = [
                item for item in effective_mechs if item.get("name") != "stochastic_roughness"
            ]
            stage_seed = (
                SMS_RANDOM_SEED
                + face_id * 7919
                + int(operation_model.get("operation_no", stage_index + 1)) * 101
            )
            sys_audit: dict[str, Any] = {}
            rnd_audit: dict[str, Any] = {}
            if stage_amplitude > 0 and systematic_share > 0:
                stage_systematic = _deviation_field(
                    source_mesh.vertices,
                    stage_process,
                    stage_amplitude * systematic_share,
                    np.random.default_rng(stage_seed),
                    deterministic_mechanisms,
                    normals=normals,
                    wavelengths_mm=operation_model.get("wavelengths_mm"),
                    min_wavelength_mm=alias_guard_mm,
                    diagnostics=sys_audit,
                )
                shared = _shared_systematic_vector(
                    f"{operation_model.get('setup_id')}:{operation_model.get('operation_no')}",
                    stage_amplitude,
                )
                stage_systematic = stage_systematic + normals @ shared
            else:
                stage_systematic = np.zeros(len(source_mesh.vertices), dtype=np.float64)
            if stage_amplitude > 0 and random_share > 0:
                stage_random = _deviation_field(
                    source_mesh.vertices,
                    stage_process,
                    stage_amplitude * random_share,
                    np.random.default_rng(stage_seed + 17),
                    [{"name": "stochastic_roughness", "weight": 1.0}],
                    normals=normals,
                    wavelengths_mm=operation_model.get("wavelengths_mm"),
                    min_wavelength_mm=alias_guard_mm,
                    diagnostics=rnd_audit,
                )
            else:
                stage_random = np.zeros(len(source_mesh.vertices), dtype=np.float64)
            systematic_deviation += retention * stage_systematic
            random_deviation += retention * stage_random
            recorded_stage = dict(operation_model)
            recorded_stage["mechanisms"] = effective_mechs
            effective_operation_history.append(recorded_stage)
            stage_audits.append(
                {
                    "operation_no": operation_model.get("operation_no"),
                    "setup_id": operation_model.get("setup_id"),
                    "process_id": stage_process,
                    "amplitude_mm": stage_amplitude,
                    "retention_factor": retention,
                    "systematic_share": systematic_share,
                    "random_share": random_share,
                    "systematic_field": sys_audit,
                    "random_field": rnd_audit,
                }
            )
        deviation = systematic_deviation + random_deviation
        field_audit = {
            "synthesis": "sequential_operation_systematic_plus_random_propagation",
            "operation_stage_count": len(stage_audits),
            "operation_stages": stage_audits,
            "gaussian_kl": (
                stage_audits[-1].get("random_field", {}).get("gaussian_kl", {})
                if stage_audits
                else {"solver": "not_used_no_capp_operation"}
            ),
        }
        mesh = source_mesh.copy()
        physical_vertices.append(np.asarray(source_mesh.vertices, dtype=np.float64))
        physical_normals.append(np.asarray(normals, dtype=np.float64))
        physical_deviations.append(np.asarray(deviation, dtype=np.float64))
        physical_systematic_deviations.append(
            np.asarray(systematic_deviation, dtype=np.float64)
        )
        physical_random_deviations.append(np.asarray(random_deviation, dtype=np.float64))
        physical_triangles.append(np.asarray(source_mesh.faces, dtype=np.int64) + vertex_offset)
        physical_triangle_face_ids.append(
            np.full(len(source_mesh.faces), face_id, dtype=np.int64)
        )
        physical_vertex_face_ids.append(
            np.full(len(source_mesh.vertices), face_id, dtype=np.int64)
        )
        vertex_offset += len(source_mesh.vertices)
        mesh.vertices = mesh.vertices + normals * deviation[:, None] * magnification
        mesh._cache.clear()
        try:
            mesh.fix_normals(multibody=True)
        except TypeError:
            mesh.fix_normals()
        colored_meshes.append((face_id, mesh, deviation))
        metrics.append(
            {
                "face_id": face_id,
                "process": process,
                # Bit-exact value: virtual metrology re-synthesizes deviation
                # instances from this field, so it must not be rounded.
                "amplitude_mm": float(amplitude),
                "systematic_peak_to_valley_mm": round(
                    float(np.ptp(systematic_deviation)), 7
                ),
                "random_peak_to_valley_mm": round(float(np.ptp(random_deviation)), 7),
                "random_amplitude_mm": round(
                    max(float(np.max(np.abs(random_deviation))), 0.0), 10
                ),
                "pmi_ids": (constraint or {}).get("pmi_ids", []),
                "predicted_peak_mm": round(float(np.max(deviation)), 7),
                "predicted_valley_mm": round(float(np.min(deviation)), 7),
                "predicted_peak_to_valley_mm": round(float(np.ptp(deviation)), 7),
                "rms_mm": round(float(np.sqrt(np.mean(deviation**2))), 7),
                "visual_magnification": round(float(magnification), 2),
                "model_basis": (
                    "operation-wise Schleich-Anwer 2014 macro form + Gaussian KL propagation from bound CAPP stages"
                    if operation_models
                    else (
                        "declared unmachined stock surface prior (blank macro undulation; no CAPP operation)"
                        if include_stock_prior
                        else "no CAPP operation: nominal carrier retained without synthetic finish texture"
                    )
                ),
                "coverage_status": (
                    "stock_surface_prior_unmachined_blank"
                    if (not operation_models and include_stock_prior)
                    else program_face.get(
                        "coverage_status", "no_capp_operation_no_synthetic_finish_default"
                    )
                ),
                "operation_history": effective_operation_history,
                "carrier_source_role": mesh_audit["source_role"],
                "carrier_triangle_count": int(len(source_mesh.faces)),
                # Bit-exact values: the alias guard feeds the wavelength
                # resolution during virtual-metrology re-synthesis.
                "carrier_median_edge_mm": float(median_edge_mm),
                "alias_guard_min_wavelength_mm": float(alias_guard_mm),
                "wavelengths_nominal_mm": wavelength_audit["nominal_mm"],
                "wavelengths_resolved_mm": wavelength_audit["resolved_mm"],
                "alias_clamped_mechanisms": wavelength_audit["alias_clamped"],
                "sms_program_mechanisms": mechanisms,
                "sms_reasoning_source": (sms_program or {}).get("reasoning_source"),
                "spatial_random_field": field_audit,
                "topology_preserved_during_deviation": True,
                "deformed_visual_normals_recomputed": True,
            }
        )
        tolerance = (constraint or {}).get("gdt_tolerance_mm")
        criticality = amplitude / max(float(tolerance), 1e-9) if tolerance else amplitude
        if representative is None or criticality > representative[0]:
            representative = (
                criticality,
                face_id,
                process,
                amplitude,
                mechanisms,
                nominal_wavelengths,
                alias_guard_mm,
            )

    # Detailed SMS geometry is retained. Only display colours receive a small
    # graph diffusion across triangle edges and coincident CAD Face boundaries.
    all_deviations = (
        np.concatenate(physical_deviations) if physical_deviations else np.zeros(1)
    )
    all_systematic_deviations = (
        np.concatenate(physical_systematic_deviations)
        if physical_systematic_deviations
        else np.zeros_like(all_deviations)
    )
    if physical_vertices:
        all_vertices = np.vstack(physical_vertices)
        all_normals = np.vstack(physical_normals)
        all_triangles = np.vstack(physical_triangles)
        display_deviations, display_colour_audit = _mesh_vertex_colour_diffusion(
            all_vertices, all_triangles, all_deviations
        )
        paper_deviations, paper_colour_audit = _mesh_vertex_colour_diffusion(
            all_vertices,
            all_triangles,
            all_systematic_deviations,
            iterations=120,
            relaxation=0.45,
        )
    else:
        all_vertices = np.zeros((0, 3), dtype=np.float64)
        all_normals = np.zeros((0, 3), dtype=np.float64)
        all_triangles = np.zeros((0, 3), dtype=np.int64)
        display_deviations = all_deviations.copy()
        paper_deviations = all_systematic_deviations.copy()
        display_colour_audit = {
            "method": "mesh_graph_colour_diffusion_with_coincident_boundary_links",
            "iterations": 0,
            "scalar_location": "mesh_vertices",
            "triangle_interpolation": "gouraud_linear_vertex_interpolation",
            "vertex_count": 0,
            "shared_vertex_count": 0,
            "physical_data_modified": False,
            "geometry_modified": False,
        }
        paper_colour_audit = dict(display_colour_audit)
    global_bound_mm = max(float(np.percentile(np.abs(all_deviations), 99.0)), 1e-9)
    contrast_scene = trimesh.Scene()
    contrast_gamma = 0.55
    colour_offset = 0
    for face_id, mesh, deviation in colored_meshes:
        vertex_count = len(deviation)
        display_slice = display_deviations[
            colour_offset : colour_offset + vertex_count
        ]
        colour_offset += vertex_count
        _colorize_global(mesh, display_slice, global_bound_mm)
        scene.add_geometry(mesh, node_name=f"sms_face_{face_id}")
        contrast_mesh = mesh.copy()
        _colorize_magnitude_contrast(
            contrast_mesh, display_slice, global_bound_mm, gamma=contrast_gamma
        )
        contrast_scene.add_geometry(
            contrast_mesh, node_name=f"sms_contrast_face_{face_id}"
        )

    normalize_scene(scene)
    model_path = output_dir / "skin_model_shape.glb"
    scene.export(model_path)
    normalize_scene(contrast_scene)
    contrast_model_path = output_dir / "skin_model_shape_contrast.glb"
    contrast_scene.export(contrast_model_path)
    paper_model_path = output_dir / "skin_model_shape_paper.glb"
    paper_bound_mm = max(
        float(np.percentile(np.abs(paper_deviations), 99.0)), 1e-9
    )
    if physical_vertices:
        paper_mesh = trimesh.Trimesh(
            vertices=all_vertices, faces=all_triangles, process=False
        )
        _colorize_magnitude_contrast(
            paper_mesh, paper_deviations, paper_bound_mm, gamma=1.0
        )
        paper_scene = trimesh.Scene()
        paper_scene.add_geometry(
            paper_mesh, node_name="paper_style_systematic_deviation"
        )
        normalize_scene(paper_scene)
        paper_scene.export(paper_model_path)
    physical_surface_path = output_dir / "sms_physical_surface.npz"
    if physical_vertices:
        np.savez_compressed(
            physical_surface_path,
            vertices=np.vstack(physical_vertices),
            vertex_normals=np.vstack(physical_normals),
            vertex_deviations_mm=np.concatenate(physical_deviations),
            vertex_systematic_deviations_mm=np.concatenate(
                physical_systematic_deviations
            ),
            vertex_random_deviations_mm=np.concatenate(physical_random_deviations),
            physical_sms_vertices=(
                np.vstack(physical_vertices)
                + np.vstack(physical_normals)
                * np.concatenate(physical_deviations)[:, None]
            ),
            triangles=np.vstack(physical_triangles),
            triangle_face_ids=np.concatenate(physical_triangle_face_ids),
            vertex_face_ids=np.concatenate(physical_vertex_face_ids),
        )
        render_deviation_heatmap(
            all_vertices,
            all_normals,
            np.zeros_like(all_deviations),
            all_triangles,
            0.0,
            output_dir / "sms_deviation_heatmap.png",
            title="Predictive Skin Model Shape — mesh-based visualisation",
            colour_values_mm=paper_deviations,
            signed_colours=False,
            display_note=(
                "systematic deviation magnitude mapped to nominal mesh elements "
                f"(99th-percentile bound {paper_bound_mm * 1000.0:.1f} µm), "
                "no geometry exaggeration, 45° oblique view"
            ),
            show_mesh_edges=True,
            cell_colours=False,
            maximum_display_triangles=60000,
            image_width=3200,
            image_height=2300,
            mesh_edge_width=1.1,
            mesh_edge_colour=(0.035, 0.035, 0.035),
        )
    (
        _,
        representative_face,
        process,
        amplitude,
        mechanisms,
        representative_wavelengths,
        representative_guard,
    ) = representative or (0.006, 0, "finish_milling", 0.006, [], None, None)
    profile_path = _representative_surface_plot(
        process,
        amplitude,
        mechanisms,
        representative_face,
        output_dir / "skin_surface_topography.png",
        wavelengths_mm=representative_wavelengths,
        min_wavelength_mm=representative_guard,
    )
    mesh_audit.update(
        {
            "input_triangle_count": input_triangle_count,
            "refined_triangle_count": int(sum(item["carrier_triangle_count"] for item in metrics)),
            "target_max_edge_mm": round(float(target_max_edge_mm), 6),
            "input_max_edge_mm": round(float(input_max_edge_mm), 6),
            "refinement_method": "conforming midpoint subdivision until the target edge length",
            "refinement_policy": (
                "base target=min(5 mm, model extent/160); longest-edge subdivision ratio is "
                + ("2^7 for an audited solver carrier" if is_solver_carrier else "2^5 for a nominal CAD proxy")
            ),
            "all_source_faces_retained": True,
            "downsampling": False,
        }
    )
    result = {
        "schema": "BIT-TolRAG-SMS/2.0",
        "status": "predictive_research_visualization",
        "nominal_geometry": step_path.name,
        "deformed_visualization": str(model_path),
        "high_contrast_visualization": str(contrast_model_path),
        "paper_style_visualization": (
            str(paper_model_path) if physical_vertices else None
        ),
        "physical_surface_path": (
            str(physical_surface_path) if physical_vertices else None
        ),
        "physical_surface_note": (
            "sms_physical_surface.npz stores the nominal carrier vertices, vertex normals and "
            "unmagnified per-vertex normal deviations plus physical_sms_vertices in mm; "
            "triangle topology is unchanged by the normal offset. The GLB applies a visual "
            "magnification and must not be measured."
        ),
        "deviation_heatmap": (
            str(output_dir / "sms_deviation_heatmap.png") if physical_vertices else None
        ),
        "deviation_colour_scale": {
            "colormap": "jet",
            "global_bound_mm": round(global_bound_mm, 7),
            "normalization": "physical field, part-global symmetric 99th-percentile bound",
            "display_field": display_colour_audit,
            "camera_view": "45_degree_azimuth_and_45_degree_elevation",
            "scalar_location": "mesh_vertices",
            "triangle_interpolation": "gouraud_linear_vertex_interpolation",
            "static_image_resolution_px": [3200, 2300],
            "mesh_edge_style": {
                "colour_rgb": [0.035, 0.035, 0.035],
                "line_width_px": 1.1,
            },
            "shared_boundary_display": display_colour_audit,
            "physical_data_modified": False,
            "reference": (
                "Schleich, Anwer, Mathieu, Wartzack (2014), Skin Model Shapes, "
                "Computer-Aided Design 50:1-15 - colour-scale deviation visualization"
            ),
        },
        "paper_style_colour_scale": {
            "quantity": "low_frequency_systematic_deviation_magnitude",
            "colormap": "jet",
            "display_bound_mm": round(paper_bound_mm, 7),
            "geometry": "nominal_tessellated_model",
            "geometry_exaggeration": 0.0,
            "static_scalar_location": "mesh_vertices_with_linear_interpolation",
            "interactive_scalar_location": "mesh_vertices_with_linear_interpolation",
            "mesh_edges": "visible_in_static_view",
            "camera_view": "45_degree_azimuth_and_45_degree_elevation",
            "display_filter": paper_colour_audit,
            "physical_data_modified": False,
            "reference_interpretation": (
                "Paper-style adaptation: retain the triangular lattice but interpolate "
                "vertex deviation colours to avoid visually abrupt cell boundaries"
            ),
        },
        "high_contrast_colour_scale": {
            "quantity": "absolute_deviation_magnitude",
            "colormap": "jet",
            "display_bound_mm": round(global_bound_mm, 7),
            "clipping": "absolute physical deviations above the 99th-percentile bound saturate red",
            "display_transform": "colour_ratio=(abs(deviation_mm)/display_bound_mm)^0.55",
            "gamma": contrast_gamma,
            "physical_data_modified": False,
            "geometry_source": "detailed physical SMS deviation field with existing visual magnification",
            "geometry_modified_beyond_existing_visual_magnification": False,
            "physical_geometry_modified": False,
            "scalar_location": "mesh_vertices",
            "triangle_interpolation": "gouraud_linear_vertex_interpolation",
            "shared_boundary_display": display_colour_audit,
        },
        "representative_topography": str(profile_path),
        "representative_topography_bundle": {
            suffix.lstrip("."): str(profile_path.with_suffix(suffix))
            for suffix in (".png", ".svg", ".pdf", ".tiff")
        },
        "mesh_audit": mesh_audit,
        "method": {
            "representation": (
                "face-wise refined triangular geometry with operation-wise CAPP propagation; "
                "vertex samples retain triangle topology and move along nominal unit normals"
            ),
            "deviation_direction": "mesh vertex normal",
            "components": [
                "setup/operation-shared bounded systematic displacement priors",
                "process-specific periodic tool marks at physical feed-mark wavelengths",
                "low-order form/waviness component (DIN 4760 1st-3rd order)",
                "seeded spatially correlated Gaussian residual using a 10-mode KL expansion",
                "schema-constrained mechanism weights from the SMS program",
            ],
            "multistage_propagation": (
                "all CAPP operations bound to a Face are evaluated in order; upstream errors are "
                "retained through an explicit reduced-order material-removal factor and the final "
                "operation is fully retained"
            ),
            "gaussian_kl_convention": (
                "C_ij=exp(-||x_i-x_j||^2/(2*l_c^2)); exact dense KL for small faces and "
                "deterministic-landmark Nystrom KL for large faces. The correlation length "
                "is the resolvable process-mark scale and every face records its solver audit."
            ),
            "reference_workflow": (
                "E:/bit/SMS/file/code.m and util/randomfield.m: nominal triangular mesh -> "
                "Gaussian covariance -> truncated KL field -> scalar normal deviation -> SMS"
            ),
            "wavelength_convention": (
                "mechanism wavelengths are physical millimetres from the literature-"
                "calibrated library; wavelengths below 3x the carrier median edge are "
                "alias-guarded and flagged per face"
            ),
            "important": (
                "形貌幅值由识别公差/粗糙度约束并按工艺类别生成；"
                "没有实测点云或经试验标定的工艺模型时，它是预测性 SMS，不是计量结果。"
            ),
            "sms_program_schema": (sms_program or {}).get("schema"),
            "sms_reasoning_source": (sms_program or {}).get("reasoning_source"),
            "measurement_results_used": (sms_program or {}).get(
                "measurement_results_used", False
            ),
        },
        "face_metrics": metrics,
    }
    dump_json(output_dir / "skin_model_shape.json", result)
    return result


