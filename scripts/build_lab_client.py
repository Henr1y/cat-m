"""Export only the new lab server's public CA and a pinned Windows trust helper."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import ipaddress
import json
import os
from pathlib import Path
import ssl

ROOT = Path(__file__).resolve().parents[1]


def build_client(state: Path, destination: Path) -> dict:
    settings = json.loads((state / 'settings.json').read_text(encoding='utf-8-sig'))
    address = str(ipaddress.IPv4Address(settings['address']))
    port = int(settings['port'])
    if not 1 <= port <= 65535:
        raise ValueError('Invalid HTTPS port.')
    source = state / 'caddy-data/pki/authorities/local/root.crt'
    certificate = source.read_bytes()
    if b'PRIVATE KEY' in certificate or certificate.count(b'-----BEGIN CERTIFICATE-----') != 1:
        raise ValueError('Expected one public CA certificate.')
    ssl.PEM_cert_to_DER_cert(certificate.decode('ascii'))
    fingerprint = hashlib.sha256(certificate).hexdigest().upper()
    url = f'https://{address}:{port}'
    destination = destination.resolve()
    if destination == state.resolve() or state.resolve().is_relative_to(destination) or destination.is_relative_to(state.resolve()):
        raise ValueError('Keep the public client bundle separate from private server state.')
    if destination.is_relative_to(ROOT):
        relative = destination.relative_to(ROOT)
        if not relative.parts or relative.parts[0] != 'tmp':
            raise ValueError('In-project client bundles must be under tmp/.')
    destination.mkdir(parents=True, exist_ok=False)
    (destination / 'cat-m-lab-root.crt').write_bytes(certificate)
    helper = """# Obtain this entire bundle and its SHA256 through a trusted channel.
$ErrorActionPreference = 'Stop'
$certificatePath = Join-Path $PSScriptRoot 'cat-m-lab-root.crt'
$expectedHash = '__HASH__'
if ((Get-FileHash -LiteralPath $certificatePath -Algorithm SHA256).Hash -ne $expectedHash) {
    throw 'Certificate checksum mismatch. Obtain a new bundle from the server owner.'
}
Import-Certificate -FilePath $certificatePath -CertStoreLocation Cert:\\CurrentUser\\Root | Out-Null
Write-Host 'CAT-M laboratory certificate trusted for this Windows user.'
Write-Host 'Open __URL__ and use the credentials supplied separately.'
"""
    (destination / 'trust_lab_certificate.ps1').write_text(
        helper.replace('__HASH__', fingerprint).replace('__URL__', url), encoding='utf-8')
    (destination / 'README.txt').write_text(
        f'CAT-M lab access: {url}\nPublic CA SHA256: {fingerprint}\n\n'
        'Verify the bundle with the server owner before importing the CA.\n'
        'Run trust_lab_certificate.ps1 as the Windows user who will use CAT-M.\n'
        'Share the access password separately. All lab members share run history.\n'
        'Never distribute the private CAT-M-Lab state directory.\n', encoding='utf-8')
    return {'url': url, 'certificate_sha256': fingerprint, 'directory': str(destination),
            'contains_credentials': False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--state', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    state = args.state or Path(os.environ['LOCALAPPDATA']) / 'CAT-M-Lab'
    output = args.output or ROOT / 'tmp' / ('lab-client-' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'))
    print(json.dumps(build_client(state, output), indent=2))


if __name__ == '__main__':
    main()
