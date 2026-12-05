"""Fetch the necessary upstream files via GitHub's raw endpoint."""
from pathlib import Path
import concurrent.futures
import hashlib
import json
import httpx

ROOT = Path(__file__).resolve().parents[1]

def main():
    target = ROOT / 'external' / 'AAGNet'
    provenance = target.parent / 'aagnet_provenance.json'
    if provenance.is_file():
        existing = json.loads(provenance.read_text(encoding='utf-8'))
        if existing.get('files') and all((target / row['path']).is_file() and
                hashlib.sha256((target / row['path']).read_bytes()).hexdigest() == row['sha256']
                for row in existing['files']):
            print(f"Verified {len(existing['files'])} existing upstream assets; no download required.")
            return
    with httpx.Client(timeout=30, trust_env=False, follow_redirects=True) as client:
        revision = client.get('https://api.github.com/repos/whjdark/AAGNet/commits/main')
        revision.raise_for_status()
        commit = revision.json()['sha']
        r = client.get(f'https://api.github.com/repos/whjdark/AAGNet/git/trees/{commit}?recursive=1')
        r.raise_for_status()
        tree = r.json()
    entries = [row for row in tree['tree'] if row['type'] == 'blob' and
               (row['path'].startswith(('dataset/', 'dataloader/', 'models/', 'utils/', 'feature_lists/', 'weights/'))
                or row['path'] in {'LICENSE', 'README.md', 'environment.yaml'})]
    def fetch(row):
        path = target / row['path']
        if path.is_file() and path.stat().st_size == row.get('size'):
            content = path.read_bytes()
        else:
            with httpx.Client(timeout=30, trust_env=True, follow_redirects=True) as client:
                try:
                    response = client.get(f"https://raw.githubusercontent.com/whjdark/AAGNet/{commit}/{row['path']}")
                    response.raise_for_status()
                    content = response.content
                except httpx.HTTPError:
                    import base64
                    response = client.get(f"https://api.github.com/repos/whjdark/AAGNet/git/blobs/{row['sha']}")
                    response.raise_for_status()
                    content = base64.b64decode(response.json()['content'])
            if hashlib.sha1(b'blob ' + str(len(content)).encode() + b'\0' + content).hexdigest() != row['sha']:
                raise ValueError('Git blob hash mismatch')
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
        return {'path': row['path'], 'sha256': hashlib.sha256(content).hexdigest()}
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        records = list(pool.map(fetch, entries))
    report = {'repository': 'https://github.com/whjdark/AAGNet', 'commit': commit,
              'download_method': 'verified_git_blobs', 'files': records}
    (target.parent / 'aagnet_provenance.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(f'Fetched and verified {len(records)} upstream files at {commit}')

if __name__ == '__main__':
    main()
