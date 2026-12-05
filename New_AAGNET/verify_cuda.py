"""Verify same-checkpoint CPU/CUDA inference and one real paired public job."""
import argparse
from contextlib import contextmanager
import hashlib
import json
import time
import socket
import threading
from pathlib import Path

import torch

from tolrag.aagnet import AAGNetAdapter
from tolrag.aagnet_cuda import _TorchGraphView, _patch_model_for_cuda
from tolrag.config import PROJECT_ROOT, AAGNET_INSTANCE_THRESHOLD
from tolrag.neural_runtime import FEATURE_NAMES
from .runtime import postprocess


def membership(result):
    return sorted((r["feature_type"], tuple(r["face_ids"]), tuple(r["bottom_face_ids"]))
                  for r in result["instances"])


def compare(step, cpu, gpu):
    raw, sample = cpu.extract(step)
    graph = sample["graph"]
    with torch.inference_mode():
        ref = cpu._build_model()(graph)
        alt = _patch_model_for_cuda(gpu._build_model())(_TorchGraphView(graph, gpu.device))
        errors = {}
        for label, a, b in zip(("semantic", "instance", "bottom"), ref, alt):
            a = a.softmax(1) if label == "semantic" else a.sigmoid()
            b = b.softmax(1) if label == "semantic" else b.sigmoid()
            errors[label] = (a - b.cpu()).abs().max().item()
        args = (FEATURE_NAMES, AAGNET_INSTANCE_THRESHOLD, cpu.bottom_threshold)
        cpu_result = postprocess(raw, *ref, *args)
        gpu_result = postprocess(raw, *alt, *args)
    reference = cpu_result["model_evidence"]
    candidate = gpu_result["model_evidence"]
    assert reference["decoder"]["weights_sha256"] == candidate["decoder"]["weights_sha256"]
    assert reference["decoder"]["neural_device"] == "cpu" and candidate["decoder"]["neural_device"].startswith("cuda:")
    errors["connection"] = max((abs(x["decoder_score"] - y["decoder_score"]) for x, y in
                                zip(reference["adjacent_face_affinities"], candidate["adjacent_face_affinities"])), default=0)
    return {
        "faces": len(cpu_result["semantic_labels"]), "instances": len(cpu_result["instances"]),
        "max_absolute_probability_errors": errors,
        "identical_instances_classes_members_and_bottoms": membership(cpu_result) == membership(gpu_result),
        "identical_semantic_labels": cpu_result["semantic_labels"] == gpu_result["semantic_labels"],
        "weights_sha256": candidate["decoder"]["weights_sha256"],
    }


@contextmanager
def loopback_client(job_root):
    import httpx
    import uvicorn
    from tolrag.web.app import create_app

    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen(32)
        server = uvicorn.Server(uvicorn.Config(create_app(job_root), log_level="warning", access_log=False))
        thread = threading.Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
        thread.start()
        try:
            deadline = time.monotonic() + 30
            while not server.started:
                if not thread.is_alive() or time.monotonic() >= deadline:
                    raise RuntimeError("Local verification HTTP server failed to start")
                time.sleep(0.1)
            with httpx.Client(base_url=f"http://127.0.0.1:{listener.getsockname()[1]}",
                              timeout=60, trust_env=False) as client:
                yield client
        finally:
            server.should_exit = True
            thread.join(timeout=30)


def public_job(job_root, case, bench):
    with loopback_client(job_root) as client:
        paths = {field: bench / case[field] for field in ("ap242", "qif")}
        files = {field: (p.name, p.read_bytes()) for field, p in paths.items()}
        submitted = client.post("/api/runs", files=files, data={"execution_mode": "rules"})
        submitted.raise_for_status()
        job = submitted.json()["id"]
        deadline = time.monotonic() + 600
        while time.monotonic() < deadline:
            progress = client.get(f"/api/runs/{job}")
            progress.raise_for_status()
            state = progress.json()["state"]
            if state == "completed":
                break
            if state in ("failed", "cancelled", "interrupted"):
                raise RuntimeError(f"Public GPU job {job} ended in {state}")
            time.sleep(1)
        else:
            raise TimeoutError(f"Public GPU job {job}")
        client.get(f"/api/results/{job}").raise_for_status()
    result = job_root / job / "result"
    neural = json.loads((result / "aagnet_features.json").read_bytes())
    plan = json.loads((result / "capp_plan.json").read_bytes())
    crosswalk = json.loads((result / "ap242_qif_crosswalk.json").read_bytes())
    decoder = neural["model_evidence"]["decoder"]
    summary = neural["summary"]
    return {
        "transport": "loopback HTTP with production queue worker", "job_id": job, "case": case["case_id"], "state": state, "execution_mode": "rules",
        "input_sha256": {k: hashlib.sha256(v.read_bytes()).hexdigest() for k, v in paths.items()},
        "pair_identity": crosswalk["identity_audit"]["status"], "backbone_device": summary["neural_device"],
        "decoder_device": decoder["neural_device"], "decoder_name": decoder["name"],
        "weights_sha256": decoder["weights_sha256"], "gpu": summary["gpu_name"],
        "gpu_memory_mib_at_inference": summary["gpu_memory_mib"], "capp_operations": len(plan["operations"]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("job_root", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if not torch.cuda.is_available():
        raise RuntimeError("GPU hardware verification requires CUDA")
    cpu, _ = AAGNetAdapter("cpu")._load()
    cuda_wrapper, _ = AAGNetAdapter("cuda:0")._load()
    bench = PROJECT_ROOT / "data/benchmark"
    catalog = json.loads((bench / "cases.json").read_bytes())
    cases = [c for c in catalog["cases"] if c["case_id"] in catalog["official_paired_subset"]]
    parts = {c["case_id"]: compare(bench / c["ap242"], cpu, cuda_wrapper.runtime) for c in cases}
    public = public_job(args.job_root, next(c for c in cases if c["case_id"] == "CTC-01"), bench)
    tolerance = 1e-4
    passed = all(row["identical_instances_classes_members_and_bottoms"] and row["identical_semantic_labels"]
                 and max(row["max_absolute_probability_errors"].values()) <= tolerance for row in parts.values())
    passed &= (public["pair_identity"] == "passed" and public["capp_operations"] > 0
               and public["decoder_device"] == public["backbone_device"] == "cuda:0"
               and public["weights_sha256"] == parts["CTC-01"]["weights_sha256"])
    report = {"passed": passed, "absolute_tolerance": tolerance, "same_checkpoint_cases": parts, "public_job": public}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    print(json.dumps(report))
    raise SystemExit(0 if passed else 1)


if __name__ == "__main__":
    main()
