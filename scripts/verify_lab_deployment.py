"""Check the live authenticated gateway without logging deployment credentials."""
from __future__ import annotations

import json
import argparse
import os
from pathlib import Path
import ssl
import subprocess

import httpx

ROOT = Path(__file__).resolve().parents[1]
STATE = Path(os.environ['LOCALAPPDATA']) / 'CAT-M-Lab'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ca', type=Path, default=STATE / 'caddy-data/pki/authorities/local/root.crt')
    parser.add_argument('--require-archives', action='store_true', help='Also require historical example results.')
    args = parser.parse_args()
    settings = json.loads((STATE / 'settings.json').read_text(encoding='utf-8-sig'))
    # Windows DPAPI decrypts only under the deployment user's Windows account.
    command = "$c = Import-Clixml -LiteralPath (Join-Path $env:LOCALAPPDATA 'CAT-M-Lab/access.clixml'); [Console]::Write($c.GetNetworkCredential().Password)"
    password = subprocess.check_output(
        ['powershell.exe', '-NoProfile', '-Command', command], text=True)
    url = f"https://{settings['address']}:{settings['port']}"
    context = ssl.create_default_context(cafile=str(args.ca))
    checks = {}
    skipped = {}
    with httpx.Client(base_url=url, verify=context, trust_env=False, timeout=30) as client:
        for path in ('/', '/api/health', '/api/runs', '/static/app.js', '/api/examples'):
            checks[f'authentication_required:{path}'] = client.get(path).status_code == 401
        checks['wrong_password_rejected'] = client.get('/api/health', auth=('lab', 'incorrect-test-value')).status_code == 401
        client.auth = ('lab', password)
        checks['website_accessible'] = client.get('/').status_code == 200
        health = client.get('/api/health')
        checks['paired_input_health'] = health.status_code == 200 and health.json()['input_contract'] == 'ap242_qif_paired'
        example_response = client.get('/api/examples')
        if example_response.status_code != 200:
            print(json.dumps({'health_status': health.status_code, 'examples_status': example_response.status_code}))
            raise SystemExit('Authenticated example endpoint failed.')
        examples = example_response.json()
        checks['paired_examples_available'] = len(examples) == 6 and all(row['input_mode'] == 'ap242_qif_paired' for row in examples)
        archive = next((row for row in examples if row['case_id'] == 'CTC-01'), {})
        if args.require_archives or archive.get('archived_result'):
            checks['archive_result_available'] = client.get('/api/results/archive-CTC-01').status_code == 200
        else:
            skipped['archive_result_available'] = 'Historical results are not bundled in a clean source release.'
        checks['single_input_rejected'] = client.post('/api/runs', files={'ap242': ('test.stp', b'invalid')}, data={'execution_mode': 'rules'}).status_code == 422
        step = ROOT / 'data/samples/nist_ctc_01_asme1_ap242-e1.stp'
        unsafe_xml = b'<!DOCTYPE QIFDocument [<!ENTITY x SYSTEM "file:///C:/Windows/win.ini">]><QIFDocument>&x;</QIFDocument>'
        checks['unsafe_xml_rejected'] = client.post('/api/runs', files={'ap242': (step.name, step.read_bytes()), 'qif': ('test.qif', unsafe_xml)}, data={'execution_mode': 'rules'}).status_code == 422
        checks['private_config_not_served'] = client.get('/api/results/archive-CTC-01/assets/.env').status_code == 404
    report = {'url': url, 'checks': checks, 'status': 'passed' if all(checks.values()) else 'failed',
              'skipped': skipped,
              'scope': 'Engineering deployment checks; no physical/scientific validation claim.',
              'remote_device_connectivity': 'Requires confirmation from a separate laboratory device.'}
    output = ROOT / 'outputs/verification/lab_deployment.json'
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))
    if not all(checks.values()):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
