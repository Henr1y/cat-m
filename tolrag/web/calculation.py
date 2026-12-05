"""Read-only numerical derivation explorer using each study's recorded fields."""
from pathlib import Path
import numpy as np
from .jobs import read_json


def calculation_payload(folder: Path, face_id: int | None = None,
                        vertex_index: int | None = None) -> dict:
    program = read_json(folder / 'sms_program.json')
    faces = [f for f in program.get('faces', []) if f.get('operation_models')]
    choices = [{'face_id': f['face_id'], 'process': f.get('process_id'),
                'operation_nos': f.get('operation_nos', [])} for f in faces]
    if not faces:
        return {'faces': [], 'status': 'No recorded operation-level SMS model is available.'}
    face = faces[0] if face_id is None else next((f for f in faces if f['face_id'] == face_id), None)
    if face is None:
        raise ValueError('Select a modeled face in this study')
    with np.load(folder / 'sms_physical_surface.npz', allow_pickle=False) as mesh:
        indices = np.flatnonzero(mesh['vertex_face_ids'] == face['face_id'])
        if not len(indices):
            raise ValueError('This face has no physical carrier vertices')
        index = int(indices[0]) if vertex_index is None else vertex_index
        if index < 0 or index >= len(mesh['vertices']) or mesh['vertex_face_ids'][index] != face['face_id']:
            raise ValueError('Vertex must belong to the selected face')
        nominal = mesh['vertices'][index].astype(float)
        normal = mesh['vertex_normals'][index].astype(float)
        systematic = float(mesh['vertex_systematic_deviations_mm'][index])
        random = float(mesh['vertex_random_deviations_mm'][index])
        total = float(mesh['vertex_deviations_mm'][index])
        physical = mesh['physical_sms_vertices'][index].astype(float)
        reconstructed = nominal + total * normal
    calibration = face.get('calibration', {})
    components = calibration.get('components_pv_um', {})
    factor = calibration.get('length_factor', 0)
    ra = calibration.get('ra_used_um', 0)
    roughness = components.get('process_tool_marks', 0) + components.get('stochastic_roughness', 0)
    stages = face['operation_models']
    # Historical parameter records are retained verbatim; flag parser errors
    # instead of silently laundering them into a newly calculated model.
    warnings = []
    for stage in stages:
        for name, item in stage.get('parameter_basis', {}).items():
            if isinstance(item, dict) and isinstance(item.get('value'), (int, float)) and item['value'] < 0:
                warnings.append(f"Operation {stage.get('operation_no')}: recorded {name} is negative; review the original range. This record is not used as a validated cutting input.")
    skin = read_json(folder / 'skin_model_shape.json')
    audit = next((f for f in skin.get('face_metrics', []) if f.get('face_id') == face['face_id']), {})
    return {'faces': choices, 'face_id': face['face_id'], 'process': face.get('process_id'),
            'operation_nos': face.get('operation_nos', []), 'requirement_ids': face.get('qif_characteristic_ids', []),
            'model_mode': program.get('model_mode'), 'calibration': calibration,
            'components_pv_um': components, 'pv_sum_um': sum(components.values()),
            'recorded_coefficients': {'form_um_per_100mm': components.get('setup_form', 0)/factor if factor else None,
                'rz_over_ra': roughness/ra if ra else None,
                'deterministic_share': components.get('process_tool_marks', 0)/roughness if roughness else None},
            'recomputed_prior_amplitude_mm': sum(components.values()) / 2000 if components else None,
            'stages': stages, 'spatial_field_audit': audit.get('spatial_random_field', {}),
            'vertex_index': index, 'face_vertex_count': len(indices),
            'sample_vertex_indices': [int(i) for i in indices[np.linspace(0, len(indices)-1, min(12,len(indices)), dtype=int)]],
            'nominal_mm': nominal.tolist(), 'normal': normal.tolist(),
            'systematic_mm': systematic, 'random_mm': random, 'total_mm': total,
            'sum_residual_mm': total-systematic-random,
            'reconstructed_mm': reconstructed.tolist(), 'physical_mm': physical.tolist(),
            'coordinate_residual_mm': float(np.max(np.abs(reconstructed-physical))),
            'warnings': warnings,
            'model_origin': 'Recorded process research priors; no measured calibration. LLM plans/selects within evidence constraints; it does not establish a validated empirical law.',
            'point_origin': 'Recorded seeded field realization. Sum and coordinate update are recomputed here; the spatial random field is not resampled.'}
