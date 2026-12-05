"""Report runtime readiness without disclosing deployment secrets."""
from pathlib import Path
import importlib.util
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tolrag.config import AAGNET_ROOT, AAGNET_WEIGHTS, resolve_provider

if __name__ == '__main__':
    provider = resolve_provider()
    names = ['OCC', 'torch', 'dgl', 'occwl', 'timm', 'fastapi', 'uvicorn', 'multipart', 'vtkmodules']
    report = {'python': sys.executable, 'dependencies': {name: bool(importlib.util.find_spec(name)) for name in names},
              'aagnet_source': AAGNET_ROOT.is_dir(), 'aagnet_weights': AAGNET_WEIGHTS.is_file(),
              'llm_key_configured': provider is not None,
              'llm_model': provider.model if provider else None,
              'api_base_url': provider.base_url if provider else None}
    print(json.dumps(report, indent=2))
