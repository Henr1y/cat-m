"""Supervise the authenticated LAN gateway and one CAT-M web process on Windows."""
from __future__ import annotations

import json
import msvcrt
import os
from pathlib import Path
import subprocess
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
STATE = Path(os.environ['LOCALAPPDATA']) / 'CAT-M-Lab'


def backend_ready(port):
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(f'http://127.0.0.1:{port}/api/health', timeout=3) as response:
            return json.load(response).get('application') == 'CAT-M'
    except Exception:
        return False


def main():
    STATE.mkdir(parents=True, exist_ok=True)
    lock = (STATE / 'supervisor.lock').open('a+b')
    lock.seek(0)
    lock.write(b'0')
    lock.flush()
    lock.seek(0)
    try:
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
    except OSError:
        return  # A second launcher must never create another job manager.
    config = json.loads((STATE / 'settings.json').read_text(encoding='utf-8-sig'))
    backend_port = int(config.get('backend_port', 7862))
    python_root = Path(config['python']).parent
    environment = {**os.environ, 'PYTHONUTF8': '1', 'PYTHONIOENCODING': 'utf-8',
                   'PYTHONNOUSERSITE': '1'}
    environment['PATH'] = os.pathsep.join(map(str, (python_root, python_root / 'Library/bin',
                                                    python_root / 'Scripts', os.environ.get('PATH', ''))))
    gateway = backend = None
    (STATE / 'supervisor.pid').write_text(str(os.getpid()))
    try:
        with (STATE / 'gateway.log').open('ab', buffering=0) as gateway_log, \
                (STATE / 'backend.log').open('ab', buffering=0) as backend_log:
            while not (STATE / 'stop.request').exists():
                if not backend_ready(backend_port) and (backend is None or backend.poll() is not None):
                    backend = subprocess.Popen(
                        [config['python'], str(ROOT / 'app.py'), '--host', '127.0.0.1', '--port', str(backend_port)],
                        cwd=ROOT, stdout=backend_log, stderr=backend_log,
                        creationflags=subprocess.CREATE_NO_WINDOW,
                        env=environment)
                if gateway is None or gateway.poll() is not None:
                    gateway = subprocess.Popen(
                        [str(ROOT / 'external/caddy/caddy.exe'), 'run', '--config', str(STATE / 'Caddyfile')],
                        cwd=ROOT, stdout=gateway_log, stderr=gateway_log,
                        creationflags=subprocess.CREATE_NO_WINDOW)
                time.sleep(5)
    finally:
        # Stop only children started by this supervisor, never an existing local service.
        for process in (gateway, backend):
            if process is not None and process.poll() is None:
                subprocess.run(['taskkill', '/PID', str(process.pid), '/T', '/F'],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                               creationflags=subprocess.CREATE_NO_WINDOW)
        (STATE / 'supervisor.pid').unlink(missing_ok=True)
        (STATE / 'stop.request').unlink(missing_ok=True)
        lock.close()


if __name__ == '__main__':
    main()
