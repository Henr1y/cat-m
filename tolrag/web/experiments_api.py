"""Read-only API payload for AEI Part I Scientific Validation & Benchmark Results."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from tolrag.config import PROJECT_ROOT
from .jobs import read_json


EXPERIMENT_MAP = {
    "p0_1_nist_empirical": ("p0_1_nist_empirical", "nist_empirical_validation_summary.json"),
    "p1_6_aagnet_generalization": ("p1_6_aagnet_generalization", "aagnet_generalization_summary.json"),
    "p0_4_sota_comparison": ("p0_4_sota_comparison", "sota_comparison_summary.json"),
    "p1_5_ablation_statistics": ("p1_5_ablation_statistics", "ablation_wilcoxon_summary.json"),
    "p1_5_perturbation_benchmark": ("p1_5_perturbation_benchmark", "perturbation_summary.json"),
    "p1_7_sms_sensitivity_uq": ("p1_7_sms_sensitivity_uq", "sms_sensitivity_uq_summary.json"),
}


def load_experiments_hub_payload() -> dict[str, Any]:
    exp_root = PROJECT_ROOT / "outputs" / "aei_experiments"
    payload: dict[str, Any] = {"available": {}, "figures": {}}
    for key, (sub, fname) in EXPERIMENT_MAP.items():
        fpath = exp_root / sub / fname
        if fpath.is_file():
            data = read_json(fpath, {})
            payload["available"][key] = data
            figs = data.get("figures") or {}
            if "png" in figs:
                png_name = Path(figs["png"]).name
                payload["figures"][key] = f"/api/experiments/figures/{sub}/{png_name}"
    return payload


def resolve_experiment_figure(exp_subdir: str, filename: str) -> Path:
    allowed_dirs = {v[0] for v in EXPERIMENT_MAP.values()}
    if exp_subdir not in allowed_dirs or Path(filename).name != filename:
        raise FileNotFoundError("Invalid experiment figure path")
    if Path(filename).suffix.lower() not in {".png", ".svg", ".pdf", ".csv"}:
        raise FileNotFoundError("Unsupported experiment asset suffix")
    target = (PROJECT_ROOT / "outputs" / "aei_experiments" / exp_subdir / filename).resolve()
    parent = (PROJECT_ROOT / "outputs" / "aei_experiments" / exp_subdir).resolve()
    if target.parent != parent or not target.is_file():
        raise FileNotFoundError("Experiment figure not found")
    return target
