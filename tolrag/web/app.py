"""Unified CAT-M v5.0 FastAPI Service: Paired AP242/QIF Contract, HITL Editor, Comparison, DAG & React SPA."""
from __future__ import annotations

import math
import os
import shutil
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import Body, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from tolrag.config import (
    PROJECT_ROOT,
    PROJECT_VERSION,
    list_provider_statuses,
    resolve_provider,
)
from tolrag.contracts import InputContractError, validate_pair
from tolrag.knowledge import load_catalog
from .comparison import compare_two_studies, list_candidates_for_study
from .experiments_api import load_experiments_hub_payload, resolve_experiment_figure
from .hitl import recompute_hitl_revision
from .jobs import JobManager, read_json
from .presentation import (
    derived_asset,
    highlight_surface_asset,
    sms_pick_lookup,
    surface_asset,
)
from .results import result_payload

ARCHIVE = PROJECT_ROOT / "outputs" / "archives" / "benchmark_runs" / "full_llm_deepseek_flash" / "cases"
SYN_RUNS = PROJECT_ROOT / "outputs" / "aei_experiments" / "p0_2_synthetic_runs"
WEB_LEGACY = PROJECT_ROOT / "web"
FRONTEND_DIST = PROJECT_ROOT / "frontend" / "dist"
EXTENSIONS = {".glb", ".png", ".jpg", ".svg", ".pdf", ".csv", ".json", ".npz", ".zip"}


def clean_json(value):
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: clean_json(item) for key, item in value.items()}
    if isinstance(value, list):
        return [clean_json(item) for item in value]
    return value


def create_app(job_root: Path | None = None, worker=None) -> FastAPI:
    root = job_root or PROJECT_ROOT / "outputs" / "runs"

    @asynccontextmanager
    async def lifespan(app):
        app.state.jobs = JobManager(root, **({"worker": worker} if worker else {}))
        yield
        app.state.jobs.close()

    app = FastAPI(title="CAT-M", version=PROJECT_VERSION, lifespan=lifespan)

    # Optional Lab Access Token Middleware (open when CAT_M_LAB_TOKEN is unset)
    @app.middleware("http")
    async def lab_access_guard(request: Request, call_next):
        required_token = os.getenv("CAT_M_LAB_TOKEN", "").strip()
        if required_token and request.url.path.startswith("/api/") and request.url.path != "/api/health":
            supplied = (
                request.headers.get("X-Lab-Token", "").strip()
                or request.query_params.get("lab_token", "").strip()
            )
            if supplied != required_token:
                return JSONResponse(status_code=401, content={"detail": "Lab access token required (X-Lab-Token)"})
        return await call_next(request)

    if WEB_LEGACY.is_dir():
        app.mount("/static", StaticFiles(directory=WEB_LEGACY), name="static")
    if (FRONTEND_DIST / "assets").is_dir():
        app.mount("/assets", StaticFiles(directory=FRONTEND_DIST / "assets"), name="spa_assets")

    def examples():
        catalog = read_json(PROJECT_ROOT / "data" / "benchmark" / "cases.json", {})
        return [
            row
            for row in catalog.get("cases", [])
            if row.get("qif")
            and (PROJECT_ROOT / "data" / "benchmark" / row["ap242"]).is_file()
            and (PROJECT_ROOT / "data" / "benchmark" / row["qif"]).is_file()
        ]

    def synthetic_examples():
        manifest = read_json(PROJECT_ROOT / "data" / "benchmark" / "synthetic_mbd" / "manifest.json", {})
        return manifest.get("cases", [])

    def result_folder(identifier: str) -> tuple[Path, bool]:
        if identifier.startswith("archive-"):
            cid = identifier.removeprefix("archive-")
            if cid not in {row["case_id"] for row in examples()}:
                raise HTTPException(404, "Example not found")
            return ARCHIVE / cid, True
        if identifier.startswith("syn-"):
            cid = identifier.removeprefix("syn-")
            if cid not in {row["case_id"] for row in synthetic_examples()}:
                raise HTTPException(404, "Synthetic benchmark case not found")
            return SYN_RUNS / cid, False
        # Also check directly persisted HITL run folders under `root`
        if len(identifier) == 32 and (root / identifier / "result" / "run_manifest.json").is_file():
            return root / identifier / "result", False
        try:
            job = app.state.jobs.path(identifier)
        except KeyError:
            raise HTTPException(404, "Run not found")
        return job / "result", False

    @app.get("/")
    def index():
        no_cache = {"Cache-Control": "no-store, no-cache, must-revalidate, max-age=0"}
        if (FRONTEND_DIST / "index.html").is_file():
            return FileResponse(FRONTEND_DIST / "index.html", headers=no_cache)
        return FileResponse(WEB_LEGACY / "index.html", headers=no_cache)

    @app.get("/legacy")
    def legacy_index():
        return FileResponse(WEB_LEGACY / "index.html")

    @app.get("/api/health")
    def health():
        provider = resolve_provider()
        from tolrag.config import AAGNET_ROOT, AAGNET_WEIGHTS
        return {
            "application": "CAT-M",
            "version": PROJECT_VERSION,
            "input_contract": "ap242_qif_paired",
            "language": "en",
            "llm_configured": provider is not None,
            "provider": provider.name if provider else None,
            "model": provider.model if provider else os.getenv("DEEPSEEK_MODEL", "deepseek-flash"),
            "providers": list_provider_statuses(),
            "aagnet_assets_ready": AAGNET_ROOT.is_dir() and AAGNET_WEIGHTS.is_file(),
            "auth_required": bool(os.getenv("CAT_M_LAB_TOKEN", "").strip()),
            "deployment": "local_or_trusted_lab_network",
        }

    @app.get("/api/catalog")
    def catalog_resources():
        return {
            "machines": load_catalog("machines.json"),
            "tools": load_catalog("tools.json"),
            "processes": load_catalog("process_capabilities.json"),
            "fixtures": load_catalog("fixtures.json"),
            "providers": list_provider_statuses(),
        }

    @app.get("/api/examples")
    def list_examples():
        latest = {}
        for record in app.state.jobs.list():
            cid = record.get("case_id")
            if cid in latest or record["state"] != "completed" or record.get("execution_mode") != "llm":
                continue
            manifest = read_json(root / record["id"] / "result" / "run_manifest.json", {})
            if (
                manifest.get("cat_m", {}).get("language") == "en"
                and manifest.get("llm_execution", {}).get("capp_llm_used")
            ):
                latest[cid] = record["id"]
        return [
            {
                "id": "archive-" + row["case_id"],
                "case_id": row["case_id"],
                "latest_run_id": latest.get(row["case_id"]),
                "archived_result": (ARCHIVE / row["case_id"] / "run_manifest.json").is_file(),
                "ap242_name": Path(row["ap242"]).name,
                "qif_name": Path(row["qif"]).name,
                "role": row.get("role"),
                "geometry_family": row.get("geometry_family"),
                "input_mode": "ap242_qif_paired",
            }
            for row in examples()
        ]

    @app.get("/api/synthetic-examples")
    def list_synthetic_examples():
        return [
            {
                "id": "syn-" + row["case_id"],
                "case_id": row["case_id"],
                "title": row.get("title"),
                "material": row.get("material"),
                "face_count": row.get("face_count"),
                "feature_count": row.get("feature_count"),
                "pmi_count": row.get("pmi_count"),
                "data_origin": "synthetic_parametric_occ",
                "precomputed_ready": (SYN_RUNS / row["case_id"] / "run_manifest.json").is_file(),
                "ap242_name": Path(row["ap242_relpath"]).name,
                "qif_name": Path(row["qif_relpath"]).name,
                "input_mode": "ap242_qif_paired",
            }
            for row in synthetic_examples()
        ]

    @app.get("/api/examples/{case_id}/input/{kind}")
    def example_input(case_id: str, kind: str):
        row = next((item for item in examples() if item["case_id"] == case_id), None)
        if row is None or kind not in {"ap242", "qif"}:
            raise HTTPException(404, "Input not found")
        path = PROJECT_ROOT / "data" / "benchmark" / row[kind]
        return FileResponse(path, filename=path.name)

    @app.get("/api/runs")
    def runs():
        return app.state.jobs.list()

    async def persist(upload: UploadFile, folder: Path, stem: str, extensions: set, maximum: int):
        suffix = Path(upload.filename or "").suffix.lower()
        if suffix not in extensions:
            raise HTTPException(422, f"Unsupported {stem} extension")
        path, size = folder / (stem + suffix), 0
        with path.open("wb") as stream:
            while chunk := await upload.read(1024 * 1024):
                size += len(chunk)
                if size > maximum * 1024 * 1024:
                    raise HTTPException(413, f"{stem} exceeds {maximum} MiB")
                stream.write(chunk)
        await upload.close()
        return path

    def enqueue(folder, step, qif, material, notes, execution_mode, case_id="", provider=""):
        if execution_mode not in {"llm", "rules"}:
            raise HTTPException(422, "execution_mode must be llm or rules")
        if len(material) > 500 or len(notes) > 8000:
            raise HTTPException(422, "Manufacturing notes exceed the supported length")
        try:
            contract = validate_pair(step, qif)
        except InputContractError as error:
            raise HTTPException(422, str(error)) from error
        req_provider = provider.strip() or None
        if execution_mode == "llm" and resolve_provider(req_provider) is None:
            raise HTTPException(
                503,
                "The selected LLM provider has no configured API key. Select Rule baseline explicitly or configure .env.",
            )
        return app.state.jobs.submit(
            folder,
            {
                "step_file": step.name,
                "qif_file": qif.name,
                "material": material,
                "notes": notes,
                "execution_mode": execution_mode,
                "case_id": case_id,
                "provider": req_provider,
                "input_contract": contract,
            },
        )

    @app.post("/api/runs", status_code=202)
    async def submit(
        ap242: UploadFile = File(...),
        qif: UploadFile = File(...),
        material: str = Form(""),
        notes: str = Form(""),
        execution_mode: str = Form("llm"),
        provider: str = Form(""),
    ):
        folder = root / uuid.uuid4().hex
        folder.mkdir(parents=True)
        try:
            step = await persist(ap242, folder, "input_ap242", {".step", ".stp", ".p21"}, 500)
            quality = await persist(qif, folder, "input_qif", {".qif", ".xml"}, 250)
            return enqueue(folder, step, quality, material, notes, execution_mode, provider=provider)
        except Exception:
            if folder.resolve().parent == root.resolve() and not (folder / "status.json").exists():
                shutil.rmtree(folder)
            raise

    @app.post("/api/examples/{case_id}/runs", status_code=202)
    def rerun(
        case_id: str,
        execution_mode: str = Form("llm"),
        material: str = Form(""),
        provider: str = Form(""),
    ):
        row = next((item for item in examples() if item["case_id"] == case_id), None)
        syn_row = next((item for item in synthetic_examples() if item["case_id"] == case_id), None) if not row else None
        if not row and not syn_row:
            raise HTTPException(404, "Paired example not found")
        folder = root / uuid.uuid4().hex
        folder.mkdir(parents=True)
        try:
            if row:
                step_src = PROJECT_ROOT / "data" / "benchmark" / row["ap242"]
                qif_src = PROJECT_ROOT / "data" / "benchmark" / row["qif"]
                mat = material or row.get("material_hint", "")
            else:
                step_src = PROJECT_ROOT / "data" / "benchmark" / syn_row["ap242_relpath"]
                qif_src = PROJECT_ROOT / "data" / "benchmark" / syn_row["qif_relpath"]
                mat = material or syn_row.get("material", "")
            step = folder / ("input_ap242" + step_src.suffix)
            qif = folder / ("input_qif" + qif_src.suffix)
            shutil.copy2(step_src, step)
            shutil.copy2(qif_src, qif)
            return enqueue(folder, step, qif, mat, "", execution_mode, case_id, provider=provider)
        except Exception:
            if folder.resolve().parent == root.resolve() and not (folder / "status.json").exists():
                shutil.rmtree(folder)
            raise

    @app.get("/api/runs/{identifier}")
    def status(identifier: str):
        try:
            return read_json(app.state.jobs.path(identifier) / "status.json")
        except KeyError:
            raise HTTPException(404, "Run not found")

    @app.post("/api/runs/{identifier}/cancel")
    def cancel(identifier: str):
        try:
            return app.state.jobs.cancel(identifier)
        except KeyError:
            raise HTTPException(404, "Run not found")

    @app.get("/api/results/{identifier}")
    def result(identifier: str):
        folder, archived = result_folder(identifier)
        if not (folder / "run_manifest.json").is_file():
            raise HTTPException(409, "Result is not complete; inspect run status")
        return clean_json(result_payload(folder, identifier, archived))

    @app.get("/api/results/{identifier}/candidates")
    def result_candidates(identifier: str):
        folder, _ = result_folder(identifier)
        if not (folder / "run_manifest.json").is_file():
            raise HTTPException(409, "Result is not complete")
        return clean_json(list_candidates_for_study(folder))

    @app.post("/api/results/{identifier}/hitl-recompute")
    def hitl_recompute(identifier: str, payload: dict[str, Any] = Body(...)):
        folder, _ = result_folder(identifier)
        if not (folder / "run_manifest.json").is_file():
            raise HTTPException(409, "Source result is not complete")
        try:
            outcome = recompute_hitl_revision(folder, identifier, root, payload)
            return clean_json(outcome)
        except ValueError as err:
            raise HTTPException(422, str(err)) from err
        except FileNotFoundError as err:
            raise HTTPException(404, str(err)) from err

    @app.get("/api/compare")
    def compare_studies(left: str, right: str):
        l_folder, _ = result_folder(left)
        r_folder, _ = result_folder(right)
        if not (l_folder / "run_manifest.json").is_file() or not (r_folder / "run_manifest.json").is_file():
            raise HTTPException(409, "Both studies must be completed before comparison")
        return clean_json(compare_two_studies(l_folder, left, r_folder, right))

    @app.get("/api/results/{identifier}/pick-lookup")
    def pick_lookup(identifier: str):
        folder, _ = result_folder(identifier)
        if not (folder / "run_manifest.json").is_file():
            raise HTTPException(409, "Result is not complete")
        return clean_json(sms_pick_lookup(folder, identifier))

    @app.get("/api/results/{identifier}/highlight-surface")
    def highlight_surface(
        identifier: str,
        faces: str = "",
        field: str = "total",
        scale: int = 0,
        cmap: str = "cmm",
        contrast: str = "robust",
        edges: str = "feature",
        shaded: bool = True,
        xray: bool = True,
    ):
        folder, _ = result_folder(identifier)
        if not (folder / "run_manifest.json").is_file():
            raise HTTPException(409, "Result is not complete")
        try:
            face_ids = [int(x) for x in faces.split(",") if x.strip().lstrip("-").isdigit()]
            path = highlight_surface_asset(
                folder,
                identifier,
                face_ids,
                field,
                scale,
                cmap=cmap,
                contrast=contrast,
                edges=edges,
                shaded=shaded,
                xray=xray,
            )
        except ValueError as error:
            raise HTTPException(422, str(error))
        except FileNotFoundError:
            raise HTTPException(404, "Physical SMS field unavailable")
        return FileResponse(path, media_type="model/gltf-binary")

    @app.get("/api/results/{identifier}/assets/{name}")
    def asset(identifier: str, name: str):
        folder, _ = result_folder(identifier)
        if Path(name).name != name or Path(name).suffix.lower() not in EXTENSIONS:
            raise HTTPException(404, "Artifact not found")
        path = (folder / name).resolve()
        if path.parent != folder.resolve() or not path.is_file():
            raise HTTPException(404, "Artifact not found")
        return FileResponse(path)

    @app.get("/api/results/{identifier}/review/{name}")
    def review_asset(identifier: str, name: str):
        folder, _ = result_folder(identifier)
        if not (folder / "run_manifest.json").is_file():
            raise HTTPException(409, "Result is not complete")
        try:
            path = derived_asset(folder, identifier, name)
        except FileNotFoundError:
            raise HTTPException(404, "Review artifact unavailable")
        return FileResponse(path)

    @app.get("/api/results/{identifier}/calculation")
    def calculation(identifier: str, face_id: int | None = None, vertex_index: int | None = None):
        from .calculation import calculation_payload
        folder, _ = result_folder(identifier)
        if not (folder / "run_manifest.json").is_file():
            raise HTTPException(409, "Result is not complete")
        try:
            return clean_json(calculation_payload(folder, face_id, vertex_index))
        except ValueError as error:
            raise HTTPException(422, str(error))
        except FileNotFoundError:
            raise HTTPException(404, "Recorded SMS calculation unavailable")

    @app.get("/api/results/{identifier}/surface")
    def surface(
        identifier: str,
        field: str = "total",
        scale: int = 0,
        wireframe: bool = False,
        cmap: str = "coolwarm",
        contrast: str = "linear",
        edges: str | None = None,
        shaded: bool = False,
        smooth: bool = False,
        banded: bool = False,
    ):
        folder, _ = result_folder(identifier)
        if not (folder / "run_manifest.json").is_file():
            raise HTTPException(409, "Result is not complete")
        try:
            path = surface_asset(
                folder,
                identifier,
                field,
                scale,
                wireframe,
                cmap=cmap,
                contrast=contrast,
                edges=edges,
                shaded=shaded,
                smooth=smooth,
                banded=banded,
            )
        except ValueError as error:
            raise HTTPException(422, str(error))
        except FileNotFoundError:
            raise HTTPException(404, "Physical SMS field unavailable")
        return FileResponse(path, media_type="model/gltf-binary")

    @app.get("/api/results/{identifier}/figures/{name}")
    def figure(identifier: str, name: str):
        folder, _ = result_folder(identifier)
        if name not in {
            "case_evidence.png",
            "case_evidence.pdf",
            "case_evidence.svg",
            "association_cost_heatmap.png",
            "mapped_mesh_result.png",
        }:
            raise HTTPException(404, "Figure unavailable")
        path = folder / "figures" / name
        if not path.is_file():
            raise HTTPException(404, "Figure unavailable")
        return FileResponse(path)

    @app.get("/api/experiments/summary")
    def experiments_summary():
        return clean_json(load_experiments_hub_payload())

    @app.get("/api/experiments/figures/{exp_subdir}/{filename}")
    def experiment_figure(exp_subdir: str, filename: str):
        try:
            path = resolve_experiment_figure(exp_subdir, filename)
        except FileNotFoundError:
            raise HTTPException(404, "Experiment figure unavailable")
        return FileResponse(path)

    return app


app = create_app()
