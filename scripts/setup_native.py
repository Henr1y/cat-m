"""Restore the recorded project-local Windows CAD compatibility dependency."""
from pathlib import Path
import hashlib
import httpx
import io
import json
import tarfile

ROOT = Path(__file__).resolve().parents[1]
URL = 'https://conda.anaconda.org/conda-forge/win-64/libdeflate-1.14-hcfcfb64_0.tar.bz2'
PACKAGE_SHA = 'c8b156fc81006234cf898f933b06bed8bb475970cb7983d0eceaf90db65beb8b'
DLL_SHA = '8766f979e5b3b0cb40bf9c75841f043938628451a77f310ef518a988bfe576ad'

if __name__ == '__main__':
    response = httpx.get(URL, timeout=45, follow_redirects=True)
    response.raise_for_status()
    if hashlib.sha256(response.content).hexdigest() != PACKAGE_SHA:
        raise ValueError('Conda package checksum mismatch')
    archive = tarfile.open(fileobj=io.BytesIO(response.content), mode='r:bz2')
    content = archive.extractfile('Library/bin/libdeflate.dll').read()
    if hashlib.sha256(content).hexdigest() != DLL_SHA:
        raise ValueError('Native dependency checksum mismatch')
    target = ROOT / 'external/native'
    target.mkdir(parents=True, exist_ok=True)
    (target / 'libdeflate.dll').write_bytes(content)
    for member in archive.getmembers():
        if member.name.startswith('info/licenses/') and member.isfile():
            (target / Path(member.name).name).write_bytes(archive.extractfile(member).read())
    (target / 'provenance.json').write_text(json.dumps({'source_url': URL, 'package_sha256': PACKAGE_SHA,
             'dll_sha256': DLL_SHA, 'purpose': 'Compatibility dependency for libtiff 4.4 and OCCT 7.5.1'}, indent=2))
    print('Project-local CAD compatibility dependency verified.')
