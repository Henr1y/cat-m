from pathlib import Path
import time
import uuid
import pytest
from fastapi.testclient import TestClient
from tolrag.config import PROJECT_ROOT
from tolrag.contracts import validate_pair, InputContractError, enforce_semantic_gate, sha256
from tolrag.web.app import create_app
from tolrag.web.jobs import JobManager, atomic_json, read_json

STEP = PROJECT_ROOT / 'data/samples/nist_ctc_01_asme1_ap242-e1.stp'
QIF = PROJECT_ROOT / 'data/samples/nist_ctc_01_asme1_ap242.qif'


def slow_worker(folder, events):
    events.put({'progress': 0.2, 'message': 'Test computation'})
    time.sleep(3)
    result = Path(folder) / 'result'
    result.mkdir()
    atomic_json(result / 'run_manifest.json', {'case_id': 'TEST', 'input_mode': 'ap242_qif_paired'})
    events.put({'state': 'completed', 'progress': 1.0, 'message': 'Test completed'})


def wait_state(client, identifier, expected):
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        row = client.get(f'/api/runs/{identifier}').json()
        if row['state'] in expected:
            return row
        time.sleep(0.1)
    pytest.fail(f'Run did not reach {expected}: {row}')


def test_public_api_requires_two_files_and_does_not_accept_ablation(tmp_path):
    with TestClient(create_app(tmp_path, worker=slow_worker)) as client:
        response = client.post('/api/runs', files={'ap242': ('part.stp', STEP.read_bytes())},
                               data={'execution_mode': 'rules', 'ablation': 'no_qif'})
        assert response.status_code == 422
        assert client.get('/api/runs').json() == []


def test_unsafe_qif_is_rejected_before_queueing(tmp_path):
    with TestClient(create_app(tmp_path, worker=slow_worker)) as client:
        bad = b'<!DOCTYPE QIFDocument [<!ENTITY x SYSTEM "file:///C:/Windows/win.ini">]><QIFDocument>&x;</QIFDocument>'
        response = client.post('/api/runs', files={'ap242': ('part.stp', STEP.read_bytes()), 'qif': ('part.qif', bad)},
                               data={'execution_mode': 'rules'})
        assert response.status_code == 422
        assert not list(tmp_path.iterdir())


def test_archive_browsing_is_read_only_and_only_paired_examples_are_public(tmp_path):
    archive = PROJECT_ROOT / 'outputs/archives/benchmark_runs/full_llm_deepseek_flash/cases/CTC-01/capp_plan.json'
    if not archive.is_file():
        pytest.skip("The historical benchmark archive is distributed separately.")
    before = sha256(archive)
    with TestClient(create_app(tmp_path, worker=slow_worker)) as client:
        examples = client.get('/api/examples').json()
        assert len(examples) == 6
        assert all(item['input_mode'] == 'ap242_qif_paired' for item in examples)
        result = client.get('/api/results/archive-CTC-01')
        assert result.status_code == 200
        assert result.json()['archived']
        assert result.json()['operations'][0]['name'] == 'Datum/plane rough milling'
        assert client.get('/api/results/archive-CTC-02').status_code == 404
        assert client.get('/api/results/archive-CTC-01/assets/.env').status_code == 404
    assert sha256(archive) == before


def test_rerun_cancellation_preserves_archive_and_is_persistent(tmp_path):
    with TestClient(create_app(tmp_path, worker=slow_worker)) as client:
        response = client.post('/api/examples/CTC-01/runs', data={'execution_mode': 'rules'})
        assert response.status_code == 202
        identifier = response.json()['id']
        wait_state(client, identifier, {'running'})
        cancelled = client.post(f'/api/runs/{identifier}/cancel')
        assert cancelled.json()['state'] == 'cancelled'
        assert (tmp_path / identifier / 'input_ap242.stp').is_file()
        assert client.get(f'/api/results/{identifier}').status_code == 409
    with TestClient(create_app(tmp_path, worker=slow_worker)) as client:
        assert client.get(f'/api/runs/{identifier}').json()['state'] == 'cancelled'


def test_queue_reaches_completed_result_from_separate_process(tmp_path):
    with TestClient(create_app(tmp_path, worker=slow_worker)) as client:
        response = client.post('/api/examples/CTC-01/runs', data={'execution_mode': 'rules'})
        identifier = response.json()['id']
        row = wait_state(client, identifier, {'completed', 'failed'})
        assert row['state'] == 'completed', row
        assert client.get(f'/api/results/{identifier}').json()['case_id'] == 'TEST'


def test_restart_marks_unfinished_computation_interrupted(tmp_path):
    identifier = uuid.uuid4().hex
    atomic_json(tmp_path / identifier / 'status.json', {'id': identifier, 'state': 'running', 'created_at': '2026-10-09'})
    manager = JobManager(tmp_path, worker=slow_worker)
    try:
        assert read_json(tmp_path / identifier / 'status.json')['state'] == 'interrupted'
    finally:
        manager.close()


def test_examples_link_only_completed_english_llm_runs(tmp_path):
    identifier = uuid.uuid4().hex
    atomic_json(tmp_path / identifier / 'status.json', {
        'id': identifier, 'state': 'completed', 'created_at': '2026-10-10',
        'case_id': 'CTC-01', 'execution_mode': 'llm'})
    manifest = {'cat_m': {'language': 'en'}, 'llm_execution': {'capp_llm_used': True}}
    atomic_json(tmp_path / identifier / 'result/run_manifest.json', manifest)
    with TestClient(create_app(tmp_path, worker=slow_worker)) as client:
        row = next(item for item in client.get('/api/examples').json() if item['case_id'] == 'CTC-01')
        assert row['latest_run_id'] == identifier
        assert row['id'] == 'archive-CTC-01'
        manifest['llm_execution']['capp_llm_used'] = False
        atomic_json(tmp_path / identifier / 'result/run_manifest.json', manifest)
        row = next(item for item in client.get('/api/examples').json() if item['case_id'] == 'CTC-01')
        assert row['latest_run_id'] is None


def test_health_uses_selected_official_provider(tmp_path, monkeypatch):
    monkeypatch.setenv('LLM_PROVIDER', 'deepseek')
    monkeypatch.setenv('DEEPSEEK_API_KEY', 'runtime-only-key')
    monkeypatch.setenv('DEEPSEEK_MODEL', 'deepseek-flash')
    with TestClient(create_app(tmp_path, worker=slow_worker)) as client:
        health = client.get('/api/health').json()
        assert health['llm_configured']
        assert health['model'] == 'deepseek-flash'
        assert 'runtime-only-key' not in str(health)


def test_semantic_gate_rejects_wrong_part_and_conflicting_tolerance():
    with pytest.raises(InputContractError):
        enforce_semantic_gate({}, {'identity_audit': {'status': 'review'}})
    with pytest.raises(InputContractError):
        enforce_semantic_gate({'semantic_conflict_audit': {'blocking_conflict_count': 1}},
                              {'identity_audit': {'status': 'passed'}})


def test_missing_qif_cannot_enter_strict_pipeline_contract():
    with pytest.raises(InputContractError):
        validate_pair(STEP, None)
