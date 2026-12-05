"""Public dual-input contract and explicit cross-standard decision gates."""
from __future__ import annotations

import hashlib
import re
from pathlib import Path
from defusedxml import ElementTree


class InputContractError(ValueError):
    """An input pair cannot enter the complete research method."""


def sha256(path: Path) -> str:
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(chunk)
    return value.hexdigest()


def validate_pair(step: Path, qif: Path | None) -> dict:
    if qif is None:
        raise InputContractError('Both STEP AP242 and QIF MBD files are required.')
    for path, extensions, limit in ((step, {'.stp', '.step', '.p21'}, 500),
                                    (qif, {'.qif', '.xml'}, 250)):
        if not path.is_file() or path.suffix.lower() not in extensions:
            raise InputContractError('Missing file or unsupported input extension.')
        if not 0 < path.stat().st_size <= limit * 1024 * 1024:
            raise InputContractError(f'Input must be non-empty and at most {limit} MiB.')
    with step.open(encoding='utf-8', errors='replace') as stream:
        header = stream.read(128 * 1024)
    schema = re.search(r'FILE_SCHEMA\s*\(\s*\((.*?)\)\s*\)', header, re.I | re.S)
    if not schema or not re.search(r'AP242|MANAGED_MODEL_BASED_3D_ENGINEERING', schema[1], re.I):
        raise InputContractError('STEP FILE_SCHEMA must identify AP242.')
    try:
        root = ElementTree.parse(qif).getroot()
    except Exception as exc:
        raise InputContractError('QIF XML is invalid or contains unsafe declarations.') from exc
    if root.tag.rsplit('}', 1)[-1] != 'QIFDocument' or 'qif3' not in root.tag:
        raise InputContractError('A QIF 3.x QIFDocument is required.')
    names = {node.tag.rsplit('}', 1)[-1] for node in root.iter()}
    if 'Product' not in names or 'TopologySet' not in names:
        raise InputContractError('QIF must contain MBD product topology, not only measurement results.')
    return {'schema': 'CAT-M-Input-Pair/1.0', 'input_mode': 'ap242_qif_paired',
            'status': 'syntax_validated_geometry_pairing_pending',
            'ap242': {'name': step.name, 'sha256': sha256(step)},
            'qif': {'name': qif.name, 'sha256': sha256(qif)},
            'design_authority': 'AP242', 'quality_evidence': 'QIF MBD'}


def enforce_semantic_gate(mbd: dict, crosswalk: dict) -> None:
    identity = crosswalk.get('identity_audit') or {}
    if identity.get('passed') is False or identity.get('status') in {
            'rejected', 'failed', 'identity_mismatch', 'mismatch', 'review'}:
        raise InputContractError('Geometry identity gate rejected the AP242/QIF pair; see crosswalk audit.')
    audit = mbd.get('ap242_qif_semantic_conflict_audit') or mbd.get('semantic_conflict_audit') or {}
    if audit.get('blocking_conflict_count', 0):
        raise InputContractError('Cross-standard semantic conflicts require review before CAPP; see conflict audit.')


def unified_evidence_graph(mbd: dict, capp: dict, sms_program: dict | None = None) -> dict:
    """Represent relationships explicitly without promoting inferred facts."""
    nodes, edges = {}, []
    def node(kind, identifier, **attrs):
        key = f'{kind}:{identifier}'
        nodes.setdefault(key, {'id': key, 'kind': kind, 'source_id': identifier}).update(attrs)
        return key
    for feature in mbd.get('machining_features', []):
        fid = node('manufacturing_feature', feature['feature_id'],
                   planning_eligible=feature.get('planning_eligible', False),
                   recognition_source=feature.get('recognition_source'))
        for face in feature.get('face_ids', []):
            edges.append({'from': fid, 'to': node('ap242_face', face), 'relation': 'contains'})
        for cid in feature.get('qif_characteristic_ids', []):
            edges.append({'from': node('qif_characteristic', cid), 'to': fid,
                          'relation': 'constrains_via_audited_crosswalk'})
        for qface in feature.get('qif_face_ids', []):
            edges.append({'from': fid, 'to': node('qif_face', qface), 'relation': 'associated_quality_face'})
        for qfeature in feature.get('qif_feature_ids', []):
            edges.append({'from': fid, 'to': node('qif_feature', qfeature), 'relation': 'associated_metrology_feature'})
        if feature.get('semantic_mesh_region_id'):
            region = node('mesh_region', feature['semantic_mesh_region_id'],
                          mapping_artifact='pmi_to_solver_mesh.csv')
            edges.append({'from': fid, 'to': region, 'relation': 'mapped_to_region'})
    for annotation in mbd.get('pmi_annotations', []):
        cid = node('ap242_pmi', annotation['pmi_id'], values=annotation.get('values'))
        for face in annotation.get('target_face_ids', []):
            edges.append({'from': cid, 'to': node('ap242_face', face), 'relation': 'controls'})
    for operation in capp.get('operations', []):
        oid = node('operation', operation['operation_no'], process_id=operation['process_id'])
        edges.append({'from': oid, 'to': node('manufacturing_feature', operation['feature_id']),
                      'relation': 'machines'})
        edges.append({'from': oid, 'to': node('setup', operation['setup_id']), 'relation': 'uses'})
        for kind in ('machine', 'tool'):
            identifier = (operation.get(kind) or {}).get('id')
            if identifier:
                edges.append({'from': oid, 'to': node(kind, identifier, status='resource_candidate'),
                              'relation': 'uses_candidate_resource'})
    for frame in mbd.get('datum_reference_frames', []):
        identifier = frame.get('step_datum_system_entity_id', frame.get('id'))
        node('datum_frame', identifier, sequence=frame.get('sequence'))
    for setup in capp.get('setups', []):
        identifier = setup.get('step_datum_system_entity_id')
        if identifier is not None:
            edges.append({'from': node('setup', setup['setup_id']),
                          'to': node('datum_frame', identifier), 'relation': 'locates_in'})
    for face in (sms_program or {}).get('faces', []):
        for model in face.get('operation_models', []):
            eid = node('error_model', f"{face['face_id']}/{model['operation_no']}",
                       amplitude_mm=model.get('amplitude_mm'), process_id=model.get('process_id'),
                       retention_factor=model.get('retention_factor'),
                       status='empirical_prediction_not_measured')
            edges.append({'from': node('operation', model['operation_no']), 'to': eid, 'relation': 'parametrizes'})
            edges.append({'from': eid, 'to': node('ap242_face', face['face_id']), 'relation': 'generates_deviation_on'})
    return {'schema': 'CAT-M-Unified-Evidence/1.0', 'nodes': list(nodes.values()),
            'edges': edges, 'design_authority': 'AP242', 'quality_evidence': 'QIF MBD'}
