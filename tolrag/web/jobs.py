"""Persistent single-worker queue with process isolation and cancellation."""
from __future__ import annotations

import json
import multiprocessing as mp
import queue
import re
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

TERMINAL = {'completed', 'failed', 'cancelled', 'interrupted'}


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_json(path: Path, default=None):
    return json.loads(path.read_text(encoding='utf-8')) if path.is_file() else default


def atomic_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding='utf-8')
    temporary.replace(path)


def run_pipeline_worker(folder: str, events) -> None:
    """Only trusted server code runs in the child; uploaded files are data."""
    import contextlib
    root = Path(folder)
    request = read_json(root / 'request.json')
    with (root / 'worker.log').open('w', encoding='utf-8') as logfile:
        try:
            with contextlib.redirect_stdout(logfile), contextlib.redirect_stderr(logfile):
                from tolrag.integrated_pipeline import IntegratedManufacturingPipeline
                from tolrag.config import PROJECT_ROOT
                req_provider = request.get('provider') or None
                pipeline = IntegratedManufacturingPipeline(provider=req_provider)
                if not pipeline.aagnet.status['ready']:
                    raise RuntimeError('AAGNet or its GRC-ID decoder is unavailable. Check the model paths and run scripts/doctor.py.')
                if request['execution_mode'] == 'llm' and pipeline.llm.provider is None:
                    raise RuntimeError('The selected LLM provider has no configured API key. Select the explicitly labelled rule baseline or configure the server.')
                result = pipeline.run(
                    root / request['step_file'], root / request['qif_file'],
                    case_id=request.get('case_id') or 'USER-' + root.name[:8],
                    material_hint=request['material'], user_note=request['notes'],
                    output_dir=root / 'result', strict_pair=True, error_model='final_surface',
                    use_llm=request['execution_mode'] == 'llm', generate_figures=True,
                    progress=lambda ratio, message: events.put({'progress': ratio, 'message': message}))
                events.put({'state': 'completed', 'progress': 1.0, 'message': 'Analysis complete. Inspect audit and unassessed characteristics.'})
        except Exception as error:
            import traceback
            traceback.print_exc(file=logfile)
            message = str(error)
            # The public error must never contain deployment credentials.
            import os
            for key in ('ARK_API_KEY', 'DEEPSEEK_API_KEY', 'OPENAI_API_KEY', 'QWEN_API_KEY',
                        'DASHSCOPE_API_KEY', 'GEMINI_API_KEY', 'GOOGLE_API_KEY', 'OPENROUTER_API_KEY'):
                secret = os.getenv(key)
                if secret:
                    message = message.replace(secret, '[redacted]')
            events.put({'state': 'failed', 'message': f'{type(error).__name__}: {message}'})


class JobManager:
    def __init__(self, root: Path, worker=run_pipeline_worker):
        self.root = root.resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.worker = worker
        self.lock = threading.RLock()
        self.stopping = threading.Event()
        self.process = None
        self.active = None
        self.context = mp.get_context('spawn')
        for folder in self.root.iterdir():
            if folder.is_dir() and (folder / 'status.json').is_file():
                status = read_json(folder / 'status.json')
                if status['state'] not in TERMINAL:
                    self.update(folder.name, state='interrupted', message='Server restarted. Submit a new run; existing evidence is retained.')
        self.thread = threading.Thread(target=self._dispatch, daemon=True)
        self.thread.start()

    def path(self, job_id: str) -> Path:
        if not re.fullmatch(r'[a-f0-9]{32}', job_id):
            raise KeyError('Invalid run ID')
        path = self.root / job_id
        if not (path / 'status.json').is_file():
            raise KeyError('Run not found')
        return path

    def submit(self, folder: Path, request: dict) -> dict:
        # Caller created the UUID folder and validated both uploaded files.
        if folder.parent.resolve() != self.root or not re.fullmatch(r'[a-f0-9]{32}', folder.name):
            raise ValueError('Invalid job directory')
        with self.lock:
            atomic_json(folder / 'request.json', request)
            record = {'id': folder.name, 'state': 'queued', 'progress': 0.0,
                      'message': 'Waiting for the computation worker.', 'created_at': utcnow(),
                      'updated_at': utcnow(), 'case_id': request.get('case_id'),
                      'execution_mode': request['execution_mode']}
            atomic_json(folder / 'status.json', record)
        return record

    def update(self, job_id: str, **values) -> dict:
        with self.lock:
            path = self.path(job_id) / 'status.json'
            record = read_json(path)
            record.update(values, updated_at=utcnow())
            atomic_json(path, record)
            return record

    def list(self) -> list[dict]:
        with self.lock:
            records = [read_json(path) for path in self.root.glob('*/status.json')]
        return sorted(records, key=lambda record: record['created_at'], reverse=True)

    def cancel(self, job_id: str) -> dict:
        with self.lock:
            record = read_json(self.path(job_id) / 'status.json')
            if record['state'] in TERMINAL:
                return record
            if self.active == job_id and self.process and self.process.is_alive():
                self.process.terminate()
                self.process.join(timeout=5)
            return self.update(job_id, state='cancelled', message='Run cancelled. Partial evidence retained.')

    def _dispatch(self):
        while not self.stopping.wait(0.25):
            with self.lock:
                pending = [record for record in reversed(self.list()) if record['state'] == 'queued']
                if not pending:
                    continue
                job_id = pending[0]['id']
                events = self.context.Queue()
                self.active = job_id
                self.process = self.context.Process(target=self.worker, args=(str(self.path(job_id)), events))
                self.update(job_id, state='running', message='Starting isolated computation.')
                try:
                    self.process.start()
                except Exception as exc:
                    self.update(job_id, state='failed', message=f'Worker could not start: {type(exc).__name__}')
                    self.active = None
                    self.process = None
                    events.close()
                    continue
            while self.process.is_alive() or not events.empty():
                try:
                    event = events.get(timeout=0.25)
                except queue.Empty:
                    continue
                with self.lock:
                    if read_json(self.path(job_id) / 'status.json')['state'] not in TERMINAL:
                        self.update(job_id, **event)
            self.process.join(timeout=5)
            with self.lock:
                record = read_json(self.path(job_id) / 'status.json')
                if record['state'] not in TERMINAL:
                    self.update(job_id, state='failed', message='Worker exited without completing the result contract. See worker.log.')
                self.active = None
                self.process = None
            events.close()

    def close(self):
        self.stopping.set()
        with self.lock:
            if self.active:
                self.cancel(self.active)
        self.thread.join(timeout=8)
