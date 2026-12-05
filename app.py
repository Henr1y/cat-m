"""Start the CAT-M v5.0 local research website (FastAPI + React SPA)."""
from __future__ import annotations

import argparse
import os
import socket
import sys
from pathlib import Path

# Always prioritize this repository's `tolrag` package over any editable install
# from an older sibling checkout, including child workers.
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
existing_py_path = os.environ.get("PYTHONPATH", "")
os.environ["PYTHONPATH"] = (
    f"{ROOT}{os.pathsep}{existing_py_path}" if existing_py_path else str(ROOT)
)


def _json_safe(value):
    """Compatibility helper for legacy evidence serialization."""
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "item"):
        return value.item()
    return value


def _port_in_use(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.5)
        return sock.connect_ex((host, port)) == 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7862)
    parser.add_argument("--inbrowser", action="store_true")
    args = parser.parse_args()
    os.environ.setdefault("PYTHONUTF8", "1")

    if _port_in_use(args.host, args.port):
        print(
            f"[CAT-M v5.0] Port {args.host}:{args.port} is already occupied (likely by an older cat_cam server).\n"
            f"Run: Stop-Process -Id (Get-NetTCPConnection -LocalPort {args.port} -State Listen).OwningProcess -Force\n"
            f"Or specify another port, e.g.: --port 7863",
            file=sys.stderr,
        )
        raise SystemExit(1)

    import tolrag
    from tolrag.web.app import app as fastapi_app
    import uvicorn

    print(f"[CAT-M v5.0] Loaded backend from: {tolrag.__file__}")
    print(f"[CAT-M v5.0] Serving React SPA at: http://{args.host}:{args.port}/")

    if args.inbrowser:
        import threading
        import webbrowser

        threading.Timer(1.5, lambda: webbrowser.open(f"http://{args.host}:{args.port}")).start()

    uvicorn.run(fastapi_app, host=args.host, port=args.port, workers=1)


if __name__ == "__main__":
    main()
