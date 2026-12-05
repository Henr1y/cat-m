"""Research-only resampling of the stored SMS random component.

This replays the existing amplitude-normalised KL sampler, not an unnormalised
Gaussian process and not a calibrated manufacturing-process distribution.
"""
from __future__ import annotations

import hashlib
import json
import secrets
from pathlib import Path
from typing import Any

import numpy as np

from .schemas import dump_json
from .skin import _deviation_field


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_source(metadata_path: Path, physical_path: Path | None) -> tuple[dict, dict, Path]:
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if physical_path is None:
        named = metadata.get("physical_surface_path")
        candidate = Path(named) if named else metadata_path.parent / "sms_physical_surface.npz"
        if not candidate.is_absolute():
            candidate = metadata_path.parent / candidate
        if not candidate.is_file():
            candidate = metadata_path.parent / "sms_physical_surface.npz"
        physical_path = candidate
    physical_path = physical_path.resolve()
    required = {
        "vertices", "vertex_normals", "triangles", "vertex_face_ids", "triangle_face_ids",
        "vertex_systematic_deviations_mm", "vertex_random_deviations_mm", "vertex_deviations_mm",
    }
    with np.load(physical_path, allow_pickle=False) as archive:
        missing = required.difference(archive.files)
        if missing:
            raise ValueError(f"Physical carrier is missing arrays: {sorted(missing)}")
        arrays = {name: archive[name].copy() for name in required}
    vertices = arrays["vertices"]
    count = len(vertices)
    if not count or vertices.shape != (count, 3):
        raise ValueError("The physical carrier must contain a nonempty N-by-3 vertex array")
    if arrays["vertex_normals"].shape != vertices.shape:
        raise ValueError("Vertex normals and nominal vertices must have matching shapes")
    for name, values in arrays.items():
        if not np.all(np.isfinite(values)):
            raise ValueError(f"Non-finite values in physical array: {name}")
    for name in ("vertex_face_ids", "vertex_systematic_deviations_mm", "vertex_random_deviations_mm", "vertex_deviations_mm"):
        if arrays[name].shape != (count,):
            raise ValueError(f"Invalid per-vertex array shape: {name}")
    triangles = arrays["triangles"]
    if triangles.ndim != 2 or triangles.shape[1] != 3 or not len(triangles):
        raise ValueError("The carrier must contain triangular topology")
    for name in ("triangles", "vertex_face_ids", "triangle_face_ids"):
        values = arrays[name]
        if not np.issubdtype(values.dtype, np.integer):
            raise ValueError(f"Carrier index array must have an integer dtype: {name}")
    if triangles.min() < 0 or triangles.max() >= count:
        raise ValueError("Triangle connectivity references a nonexistent vertex")
    if arrays["triangle_face_ids"].shape != (len(triangles),):
        raise ValueError("Triangle face IDs must match the triangle count")
    if not np.allclose(arrays["vertex_deviations_mm"], arrays["vertex_systematic_deviations_mm"] + arrays["vertex_random_deviations_mm"], rtol=1e-10, atol=1e-12):
        raise ValueError("Stored total deviation does not equal systematic plus random deviation")
    return metadata, arrays, physical_path


def _prepare_stages(metadata: dict, arrays: dict) -> list[dict[str, Any]]:
    """Read every face's unrounded operation history; do not infer legacy stages."""
    faces: dict[int, dict] = {}
    for face in metadata.get("face_metrics", []):
        face_id = int(face["face_id"])
        if face_id in faces:
            raise ValueError(f"Duplicate face metrics for face {face_id}")
        faces[face_id] = face
    stages: list[dict[str, Any]] = []
    for face_id in np.unique(arrays["vertex_face_ids"]):
        face_id = int(face_id)
        indices = np.flatnonzero(arrays["vertex_face_ids"] == face_id)
        face = faces.get(face_id)
        if face is None:
            raise ValueError(f"Missing face metrics for carrier face {face_id}")
        history = face.get("operation_history")
        if history is None:
            raise ValueError(f"Face {face_id} has no operation_history; legacy approximate replay is not supported")
        if not isinstance(history, list):
            raise ValueError(f"Face {face_id} operation_history must be a list")
        if not history and (float(face.get("amplitude_mm", 0.0)) != 0.0 or np.any(arrays["vertex_random_deviations_mm"][indices] != 0.0)):
            raise ValueError(f"Face {face_id} has a nonzero modeled amplitude/residual but no operation history")
        guard = float(face.get("alias_guard_min_wavelength_mm", 0.0))
        if history and ("alias_guard_min_wavelength_mm" not in face or not np.isfinite(guard) or guard < 0):
            raise ValueError(f"Face {face_id} has no valid recorded mesh alias guard")
        for stage_index, operation in enumerate(history):
            amplitude = float(operation.get("amplitude_mm", 0.0))
            retention = float(operation.get("retention_factor", 1.0))
            if not np.isfinite(amplitude) or not np.isfinite(retention) or amplitude < 0 or retention < 0:
                raise ValueError(f"Invalid amplitude or retention on face {face_id}, stage {stage_index}")
            weights = {str(item.get("name")): float(item.get("weight", 0.0)) for item in operation.get("mechanisms", [])}
            if not all(np.isfinite(value) for value in weights.values()):
                raise ValueError(f"Invalid mechanism weight on face {face_id}, stage {stage_index}")
            weights = {name: max(0.0, value) for name, value in weights.items()}
            random_share = weights.get("stochastic_roughness", 0.0) / max(sum(weights.values()), 1e-12)
            if amplitude * retention * random_share <= 0:
                continue
            stages.append({
                "face_id": face_id, "stage_index": stage_index,
                "operation_no": operation.get("operation_no"), "setup_id": operation.get("setup_id"),
                "process_id": str(operation.get("process_id") or face.get("process", "finish_milling")),
                "amplitude_mm": amplitude, "retention_factor": retention,
                "random_share": random_share, "wavelengths_mm": operation.get("wavelengths_mm"),
                "alias_guard_min_wavelength_mm": guard, "indices": indices,
            })
    return stages


def _sample_residual(arrays: dict, stages: list[dict], instance_seed: int) -> np.ndarray:
    residual = np.zeros(len(arrays["vertices"]), dtype=np.float64)
    # The stage order and spawn keys are recorded; one draw per retained stage.
    stage_seeds = np.random.SeedSequence(instance_seed).spawn(len(stages))
    for stage, seed in zip(stages, stage_seeds):
        indices = stage["indices"]
        field = _deviation_field(
            arrays["vertices"][indices], stage["process_id"],
            stage["amplitude_mm"] * stage["random_share"], np.random.default_rng(seed),
            [{"name": "stochastic_roughness", "weight": 1.0}],
            normals=arrays["vertex_normals"][indices], wavelengths_mm=stage["wavelengths_mm"],
            min_wavelength_mm=stage["alias_guard_min_wavelength_mm"],
        )
        residual[indices] += stage["retention_factor"] * field
    return residual


def _field_metrics(total: np.ndarray, residual: np.ndarray) -> dict[str, float]:
    return {
        "mean_mm": float(np.mean(total)), "spatial_std_mm": float(np.std(total)),
        "peak_mm": float(np.max(total)), "valley_mm": float(np.min(total)),
        "peak_to_valley_mm": float(np.ptp(total)), "rms_mm": float(np.sqrt(np.mean(total**2))),
        "random_rms_mm": float(np.sqrt(np.mean(residual**2))),
    }


def _render_montage(arrays: dict, samples: list[np.ndarray], bound_mm: float, path: Path,
                    *, colour_samples: list[np.ndarray] | None = None,
                    geometry_bound_mm: float | None = None) -> dict:
    """Render full physical connectivity with raw, interpolated nodal scalars."""
    import matplotlib.pyplot as plt
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize
    # Avoid optional Qt/Infovis DLLs by importing only the rendering modules.
    import vtkmodules.vtkCommonCore as core
    import vtkmodules.vtkCommonDataModel as model
    import vtkmodules.vtkRenderingCore as rendering
    import vtkmodules.vtkRenderingOpenGL2  # noqa: F401
    from vtkmodules.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray, vtk_to_numpy

    if "bool" not in np.__dict__:
        np.bool = np.bool_  # type: ignore[attr-defined]

    vertices, normals, triangles = arrays["vertices"], arrays["vertex_normals"], arrays["triangles"]
    residual_view = colour_samples is not None
    colour_samples = colour_samples if residual_view else samples
    bound_mm = max(bound_mm, 1e-12)
    norm = Normalize(-bound_mm * 1000, bound_mm * 1000)
    cmap = plt.get_cmap("coolwarm")
    center = (vertices.min(axis=0) + vertices.max(axis=0)) / 2
    geometry_bound_mm = bound_mm if geometry_bound_mm is None else geometry_bound_mm
    radius = max(float(np.ptp(vertices, axis=0).max()) / 2, 1e-6) + geometry_bound_mm
    points = core.vtkPoints()
    cells = model.vtkCellArray()
    packed = np.column_stack((np.full(len(triangles), 3, dtype=np.int64), triangles)).ravel()
    cells.SetCells(len(triangles), numpy_to_vtkIdTypeArray(packed, deep=True))
    polydata = model.vtkPolyData()
    polydata.SetPoints(points)
    polydata.SetPolys(cells)
    lookup = core.vtkLookupTable()
    lookup.SetNumberOfTableValues(256)
    lookup.SetTableRange(-bound_mm * 1000, bound_mm * 1000)
    lookup.Build()
    for index, rgba in enumerate(cmap(np.linspace(0, 1, 256))):
        lookup.SetTableValue(index, *(float(value) for value in rgba))
    mapper = rendering.vtkPolyDataMapper()
    mapper.SetInputData(polydata)
    mapper.SetLookupTable(lookup)
    mapper.SetScalarRange(-bound_mm * 1000, bound_mm * 1000)
    mapper.SetScalarModeToUsePointData()
    mapper.InterpolateScalarsBeforeMappingOn()
    actor = rendering.vtkActor()
    actor.SetMapper(mapper)
    actor.GetProperty().LightingOff()
    renderer = rendering.vtkRenderer()
    renderer.SetBackground(1, 1, 1)
    renderer.AddActor(actor)
    camera = renderer.GetActiveCamera()
    azimuth, elevation = np.deg2rad([45, 30])
    view_vector = np.array([np.cos(elevation) * np.cos(azimuth), np.cos(elevation) * np.sin(azimuth), np.sin(elevation)])
    camera.SetFocalPoint(*center)
    camera.SetPosition(*(center + view_vector * radius * 5))
    camera.SetViewUp(0, 0, 1)
    camera.SetParallelProjection(True)
    camera.SetParallelScale(radius * 1.5)
    window = rendering.vtkRenderWindow()
    window.SetOffScreenRendering(True)
    window.SetSize(600, 450)
    window.SetMultiSamples(8)
    window.AddRenderer(renderer)
    capture = rendering.vtkWindowToImageFilter()
    capture.SetInput(window)
    capture.SetInputBufferTypeToRGBA()
    capture.ReadFrontBufferOff()
    figure = plt.figure(figsize=(16, 11))
    try:
        for index, deviation in enumerate(samples):
            physical = vertices + normals * deviation[:, None]
            colours = colour_samples[index]
            points.SetData(numpy_to_vtk(physical, deep=True, array_type=core.VTK_DOUBLE))
            polydata.GetPointData().SetScalars(numpy_to_vtk(colours * 1000, deep=True, array_type=core.VTK_DOUBLE))
            polydata.Modified()
            renderer.ResetCameraClippingRange()
            window.Render()
            capture.Modified()
            capture.Update()
            image_data = capture.GetOutput()
            width, height, _ = image_data.GetDimensions()
            pixels = vtk_to_numpy(image_data.GetPointData().GetScalars()).reshape(height, width, -1)
            axis = figure.add_subplot(3, 4, index + 1)
            axis.imshow(np.flipud(pixels))
            axis.set_axis_off()
            axis.set_title(f"Sample {index + 1:03d} | {'Residual ' if residual_view else ''}RMS {np.sqrt(np.mean(colours**2)) * 1000:.2f} um", fontsize=10)
    finally:
        window.Finalize()
    figure.subplots_adjust(left=0.01, right=0.9, bottom=0.06, top=0.91, wspace=0, hspace=0)
    colour_axis = figure.add_axes([0.92, 0.17, 0.018, 0.64])
    figure.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=colour_axis, label=("Random residual" if residual_view else "Total normal deviation") + " (um)")
    figure.suptitle("SMS ensemble: " + ("random residual colours, fixed systematic field" if residual_view else "total deviation = fixed systematic field + resampled residual"), fontsize=15)
    figure.text(0.02, 0.025, "Full physical SMS mesh, no magnification; common signed scale and fixed camera. Colour: linear interpolation of raw nodal values.", fontsize=10)
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return {"path": str(path), "sample_ids": list(range(1, len(samples) + 1)), "signed_bound_mm": bound_mm,
            "colour_quantity": "random_normal_residual_mm" if residual_view else "total_normal_deviation_mm", "geometry_magnification": 1.0,
            "physical_data_smoothed": False, "display_triangle_count": len(triangles),
            "full_triangle_count": len(triangles), "display_triangle_selection": "all_source_triangles",
            "renderer": "VTK_OpenGL_offscreen", "triangle_colours": "linear_interpolation_of_raw_vertex_deviations",
            "camera_center_mm": center.tolist(), "camera_parallel_scale_mm": radius * 1.5,
            "camera_elevation_deg": 30, "camera_azimuth_deg": 45}


def export_sms_ensemble(metadata_path: Path, output_dir: Path, *, physical_path: Path | None = None,
                        instances: int = 100, master_seed: int | None = None,
                        save_vertices: bool = False, render_montage: bool = True) -> dict:
    """Export fresh residual draws while preserving the stored systematic field.

    The destination must be empty. Source artifacts and public pipeline behavior
    are unchanged. Omitting ``master_seed`` chooses and records a fresh seed.
    """
    metadata_path, output_dir = Path(metadata_path).resolve(), Path(output_dir).resolve()
    if instances < 1:
        raise ValueError("instances must be at least 1")
    if master_seed is None:
        master_seed = secrets.randbits(128)
    if not isinstance(master_seed, int) or master_seed < 0:
        raise ValueError("master_seed must be a nonnegative integer")
    parts = [part.lower() for part in output_dir.parts]
    if any(parts[index:index + 2] == ["outputs", "archives"] for index in range(len(parts) - 1)):
        raise ValueError("The research exporter cannot write inside outputs/archives")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError("Output directory must be empty; existing research results will not be overwritten")
    metadata, arrays, physical_path = _load_source(metadata_path, physical_path)
    stages = _prepare_stages(metadata, arrays)
    output_dir.mkdir(parents=True, exist_ok=True)
    samples_dir = output_dir / "instances"
    samples_dir.mkdir()
    systematic = np.asarray(arrays["vertex_systematic_deviations_mm"], dtype=np.float64)
    carrier_path = output_dir / "carrier.npz"
    np.savez_compressed(carrier_path, vertices=arrays["vertices"], vertex_normals=arrays["vertex_normals"],
                        triangles=arrays["triangles"], vertex_face_ids=arrays["vertex_face_ids"],
                        triangle_face_ids=arrays["triangle_face_ids"], vertex_systematic_deviations_mm=systematic)
    children = np.random.SeedSequence(master_seed).spawn(instances)
    mean = np.zeros_like(systematic)
    sum_squared_differences = np.zeros_like(systematic)
    thumbnails: list[np.ndarray] = []
    records = []
    global_bound = 0.0
    residual_bound = 0.0
    first_residual: np.ndarray | None = None
    changed_draws = 0
    for index, child in enumerate(children):
        instance_seed = int(child.generate_state(1, dtype=np.uint64)[0])
        residual = _sample_residual(arrays, stages, instance_seed)
        if not np.all(np.isfinite(residual)):
            raise ValueError(f"Non-finite residual generated for sample {index + 1}")
        total = systematic + residual
        if first_residual is None:
            first_residual = residual.copy()
        elif not np.array_equal(residual, first_residual):
            changed_draws += 1
        delta = total - mean
        mean += delta / (index + 1)
        sum_squared_differences += delta * (total - mean)
        global_bound = max(global_bound, float(np.max(np.abs(total))))
        residual_bound = max(residual_bound, float(np.max(np.abs(residual))))
        if len(thumbnails) < 12:
            thumbnails.append(total.copy())
        path = samples_dir / f"sample_{index + 1:03d}.npz"
        values = {"vertex_deviations_mm": total, "vertex_random_deviations_mm": residual}
        if save_vertices:
            values["physical_sms_vertices"] = arrays["vertices"] + arrays["vertex_normals"] * total[:, None]
        np.savez_compressed(path, **values)
        records.append({"sample_id": index + 1, "path": str(path), "instance_seed": instance_seed,
                        "instance_seed_decimal": str(instance_seed),
                        "master_spawn_key": list(child.spawn_key), **_field_metrics(total, residual)})
    std = np.sqrt(np.maximum(sum_squared_differences / max(instances - 1, 1), 0.0))
    stats_path = output_dir / "ensemble_statistics.npz"
    np.savez_compressed(stats_path, vertex_mean_deviations_mm=mean, vertex_std_deviations_mm=std,
                        vertex_mean_random_deviations_mm=mean - systematic,
                        vertex_systematic_deviations_mm=systematic)
    montage = _render_montage(arrays, thumbnails, global_bound, output_dir / "sms_ensemble_montage.png", geometry_bound_mm=global_bound) if render_montage else None
    residual_montage = _render_montage(arrays, thumbnails, residual_bound, output_dir / "sms_random_residual_montage.png",
                                     colour_samples=[sample - systematic for sample in thumbnails], geometry_bound_mm=global_bound) if render_montage else None
    stage_audit = [{key: value for key, value in stage.items() if key != "indices"} for stage in stages]
    result = {
        "schema": "CAT-M-research-SMS-ensemble/1.0", "status": "predictive_research_ensemble",
        "instance_count": instances, "master_seed": master_seed, "master_seed_decimal": str(master_seed),
        "numpy_version": np.__version__, "random_bit_generator": "PCG64",
        "sampler_source_sha256": _sha256(Path(__file__).with_name("skin.py")),
        "exporter_source_sha256": _sha256(Path(__file__)),
        "seed_algorithm": "NumPy SeedSequence(master).spawn(N); each child generates one uint64 instance_seed; SeedSequence(instance_seed).spawn(random_stage_count)",
        "source_metadata_path": str(metadata_path), "source_metadata_sha256": _sha256(metadata_path),
        "source_physical_path": str(physical_path), "source_physical_sha256": _sha256(physical_path),
        "source_nominal_geometry": metadata.get("nominal_geometry"), "units": "mm",
        "vertex_count": len(systematic), "triangle_count": len(arrays["triangles"]),
        "carrier_path": str(carrier_path), "ensemble_statistics_path": str(stats_path),
        "systematic_field": "bit-exact copy of stored vertex_systematic_deviations_mm; fixed for every draw",
        "random_field": "fresh operation-wise truncated KL draws with existing centering and peak-amplitude normalization; not an untouched Gaussian random field",
        "random_stage_replay": stage_audit, "stage_seed_spawn_keys": [[index] for index in range(len(stages))],
        "retention_equation": "r_total = sum_j retention_j * r_j; d_total = stored_systematic + r_total",
        "baseline_included": False, "physical_vertices_saved_per_instance": save_vertices,
        "physical_vertices_reconstruction": "carrier.vertices + carrier.vertex_normals * sample.vertex_deviations_mm[:, None]",
        "statistics_std_ddof": 1 if instances > 1 else 0,
        "max_vertex_ensemble_std_mm": float(np.max(std)), "mean_vertex_ensemble_std_mm": float(np.mean(std)),
        "draws_different_from_first": changed_draws, "random_stage_count": len(stages),
        "stochastic_variation_observed": bool(changed_draws), "montage": montage,
        "random_residual_montage": residual_montage, "instances": records,
        "interpretation": "Engineering verification of conditional stochastic synthesis only. These samples do not validate real machining distributions, calibration, or process capability. Finite-ensemble residual means need not equal zero at each vertex.",
    }
    dump_json(output_dir / "ensemble_manifest.json", result)
    return result
