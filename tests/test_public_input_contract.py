"""Lightweight paired-input rejection checks; these do not validate CAD geometry."""
from pathlib import Path

import pytest

from tolrag.contracts import InputContractError, enforce_semantic_gate, sha256, validate_pair


def pair(tmp_path: Path):
    step, qif = tmp_path / 'source.stp', tmp_path / 'source.qif'
    step.write_text("ISO-10303-21;\nHEADER;\nFILE_SCHEMA(('AP242_MANAGED_MODEL_BASED_3D_ENGINEERING_MIM_LF'));\nENDSEC;\n")
    qif.write_text('<QIFDocument xmlns="http://qifstandards.org/xsd/qif3"><Product><TopologySet/></Product></QIFDocument>')
    return step, qif


def test_syntax_acceptance_preserves_source_identity_and_requires_later_geometry_audit(tmp_path):
    step, qif = pair(tmp_path)
    original = (step.read_bytes(), qif.read_bytes())
    result = validate_pair(step, qif)
    assert result['status'] == 'syntax_validated_geometry_pairing_pending'
    assert result['input_mode'] == 'ap242_qif_paired'
    assert result['ap242'] == {'name': 'source.stp', 'sha256': sha256(step)}
    assert result['qif'] == {'name': 'source.qif', 'sha256': sha256(qif)}
    assert original == (step.read_bytes(), qif.read_bytes())


def test_single_input_is_rejected(tmp_path):
    step, _ = pair(tmp_path)
    with pytest.raises(InputContractError):
        validate_pair(step, None)


def test_non_ap242_step_is_rejected(tmp_path):
    step, qif = pair(tmp_path)
    step.write_text("FILE_SCHEMA(('CONFIG_CONTROL_DESIGN'));\n")
    with pytest.raises(InputContractError):
        validate_pair(step, qif)


def test_measurement_results_alone_cannot_replace_qif_mbd(tmp_path):
    step, qif = pair(tmp_path)
    qif.write_text('<QIFDocument xmlns="http://qifstandards.org/xsd/qif3"><Results/></QIFDocument>')
    with pytest.raises(InputContractError):
        validate_pair(step, qif)


def test_xml_external_entity_is_rejected(tmp_path):
    step, qif = pair(tmp_path)
    qif.write_text('<!DOCTYPE QIFDocument [<!ENTITY x SYSTEM "file:///nonexistent">]>'
                   '<QIFDocument xmlns="http://qifstandards.org/xsd/qif3">&x;</QIFDocument>')
    with pytest.raises(InputContractError):
        validate_pair(step, qif)


@pytest.mark.parametrize('status', ['review', 'identity_mismatch', 'rejected'])
def test_unresolved_or_wrong_identity_blocks_planning(status):
    with pytest.raises(InputContractError):
        enforce_semantic_gate({}, {'identity_audit': {'status': status}})


def test_semantic_conflict_blocks_planning_even_with_identity_match():
    with pytest.raises(InputContractError):
        enforce_semantic_gate({'semantic_conflict_audit': {'blocking_conflict_count': 1}},
                              {'identity_audit': {'status': 'passed'}})
