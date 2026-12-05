"""Fit only the residual connection head on a prepared official MFInstSeg subset."""
import argparse
from collections import Counter
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import sys
import time
from zipfile import ZipFile

import numpy as np
import torch
from torch.nn import functional as F

from tolrag.config import AAGNET_ROOT, AAGNET_WEIGHTS, AAGNET_INSTANCE_THRESHOLD
from tolrag.aagnet_cuda import _TorchGraphView, _patch_model_for_cuda
from tolrag.neural_runtime import AAGNetRuntime, FEATURE_NAMES
from .decoder import ConnectionHead, TARGETS, STOCK, decode, evidence, legacy_components, scores


@dataclass
class Part:
    graph: object
    baseline: list
    truth: set


def truth_instances(label, matrix, bottom):
    result = set()
    for i in np.flatnonzero(np.isin(label, TARGETS)):
        members = tuple(np.flatnonzero(matrix[i]))
        if i not in members or not all(label[j] == label[i] for j in members):
            raise ValueError("Inconsistent instance membership in source")
        result.add((FEATURE_NAMES[label[i]], members, tuple(j for j in members if bottom[j])))
    return result


def exact_metrics(parts, head=None, threshold=None):
    counts = Counter()
    for sample in parts:
        part = sample.graph
        if head is None:
            preds = []
            for group in sample.baseline:
                faces = tuple(sorted(group))
                cat = part.probabilities[faces[0]].argmax()
                if cat in TARGETS:
                    preds.append((FEATURE_NAMES[cat], faces, tuple(f for f in faces if part.bottoms[f] >= 0.5)))
        else:
            instances = decode(part, scores(head, part), threshold, sample.baseline, FEATURE_NAMES)
            preds = [(x["feature_type"], tuple(x["face_ids"]), tuple(x["bottom_face_ids"]))
                     for x in instances if x.get("instance_decoder")]
        counts["true"] += len(sample.truth)
        counts["predicted"] += len(preds)
        counts["complete"] += len(set(preds) & sample.truth)
        true_sets = [set(members) for _, members, _ in sample.truth]
        pred_sets = [set(members) for _, members, _ in preds]
        counts["split_true_instances"] += sum(sum(bool(a & b) for b in pred_sets) > 1 for a in true_sets)
        counts["merged_predictions"] += sum(sum(bool(b & a) for a in true_sets) > 1 for b in pred_sets)
    return {**counts, "complete_f1": 2 * counts["complete"] / max(1, counts["true"] + counts["predicted"])}


def train(archive_path, destination, cuda_index=0):
    if not torch.cuda.is_available():
        raise RuntimeError("GRC-ID training requires a CUDA-enabled PyTorch runtime and an available NVIDIA GPU.")
    device = torch.device("cuda", cuda_index)
    torch.cuda.set_device(device)
    torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    sys.path.insert(0, str(AAGNET_ROOT))
    from utils.data_utils import load_one_graph, load_statistics, standardization
    torch.set_num_threads(1)
    torch.manual_seed(20261125)
    runtime = AAGNetRuntime(AAGNET_WEIGHTS, device=device)
    backbone = _patch_model_for_cuda(runtime._build_model()).requires_grad_(False)
    stat = load_statistics(str(AAGNET_ROOT / "weights/attr_stat.json"))
    evaluation = {"val": [], "test": []}
    rows, offsets, targets, weights = [], [], [], []
    membership = {}
    with ZipFile(archive_path) as archive, torch.no_grad():
        for split in ("train", "val", "test"):
            ids = sorted(k for k in archive.namelist() if k.startswith(split + "/"))
            if not ids:
                raise ValueError(f"Empty split {split}")
            membership[split] = [Path(k).stem for k in ids]
            if any(set(membership[split]) & set(v) for k, v in membership.items() if k != split):
                raise ValueError("Part leakage between training and evaluation")
            for key in ids:
                raw, labels = json.loads(archive.read(key))
                graph = standardization(load_one_graph(key, raw), stat)["graph"]
                part = evidence(raw, *backbone(_TorchGraphView(graph, device)))
                n = len(part.probabilities)
                label = np.array([labels["seg"][str(i)] for i in range(n)])
                bottom = np.array([labels["bottom"][str(i)] for i in range(n)])
                matrix = np.asarray(labels["inst"], dtype=bool)
                if matrix.shape != (n, n) or len(labels["seg"]) != n or len(labels["bottom"]) != n:
                    raise ValueError(f"Face identity/label count mismatch in {key}")
                if split == "train":
                    a, b = part.edges.T
                    same = matrix[a, b] & (label[a] != STOCK) & (label[b] != STOCK)
                    relevant = np.isin(label[a], TARGETS) | np.isin(label[b], TARGETS)
                    if relevant.any():
                        hard = (label[a] == label[b]) & ~same
                        weights.append((1.0 + hard[relevant]).astype(np.float32))
                        rows.append(part.features[relevant])
                        offsets.append(part.affinity[relevant])
                        targets.append(same[relevant].astype(np.float32))
                else:
                    baseline = legacy_components(part, AAGNET_INSTANCE_THRESHOLD)
                    evaluation[split].append(Part(part, baseline, truth_instances(label, matrix, bottom)))
            print(f"Frozen inference complete for {len(ids)} {split} parts", flush=True)

    x, a, y, w = [torch.as_tensor(np.concatenate(v), device=device) for v in (rows, offsets, targets, weights)]
    with torch.device(device):
        head = ConnectionHead()
    initial = [p.detach().clone() for p in head.parameters()]
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.004, capturable=True)
    steps = 0
    for _ in range(24):
        for batch in torch.randperm(len(y), device=device).split(512):
            loss = F.binary_cross_entropy_with_logits(head(x[batch], a[batch]), y[batch], weight=w[batch])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            steps += 1
    training_devices = {
        "backbone": str(next(backbone.parameters()).device),
        "head": str(next(head.parameters()).device),
        "batch": str(x.device), "loss": str(loss.device),
        "gradient": str(next(head.parameters()).grad.device),
        "optimizer_state": sorted({str(t.device) for state in optimizer.state.values() for t in state.values()
                                   if torch.is_tensor(t)}),
    }
    if training_devices["optimizer_state"] != [str(device)] or any(
        value != str(device) for key, value in training_devices.items() if key != "optimizer_state"
    ):
        raise RuntimeError("Unexpected device in CUDA training")
    max_update = max((p.detach() - before).abs().max().item() for p, before in zip(head.parameters(), initial))
    if not torch.isfinite(loss).item() or not np.isfinite(max_update) or max_update == 0:
        raise RuntimeError("CUDA training did not produce a finite parameter update")
    head.eval()
    candidates = [0.5, 0.65, 0.75, 0.85, 0.90, 0.95, 0.975, 0.99]
    validation = {t: exact_metrics(evaluation["val"], head, t) for t in candidates}
    threshold = max(candidates, key=lambda t: (validation[t]["complete_f1"], -abs(t - AAGNET_INSTANCE_THRESHOLD)))
    destination.mkdir(parents=True, exist_ok=True)
    backbone_sha = hashlib.sha256(AAGNET_WEIGHTS.read_bytes()).hexdigest()
    checkpoint = {"format": "GRC-ID/1", "threshold": threshold, "backbone_sha256": backbone_sha,
                  "weights": {k: v.tolist() for k, v in head.state_dict().items()}}
    report = {
        "dataset": "MFInstSeg", "subset_counts": {k: len(v) for k, v in membership.items()},
        "sorted_part_ids_sha256": {k: hashlib.sha256("\n".join(v).encode()).hexdigest() for k, v in membership.items()},
        "backbone_sha256": backbone_sha,
        "seed": 20261125, "epochs": 24, "train_edges": len(y), "positive_edges": int(y.sum()),
        "validation": validation, "threshold": threshold, "baseline_threshold": AAGNET_INSTANCE_THRESHOLD,
        "test": {"legacy": exact_metrics(evaluation["test"]),
                 "GRC-ID": exact_metrics(evaluation["test"], head, threshold)},
        "metric": "Exact class, member face set and labelled bottom face set, pooled over holes and pockets.",
    }
    torch.cuda.synchronize(device)
    report["execution"] = {"devices": training_devices, "gpu": torch.cuda.get_device_name(device),
                           "capability": list(torch.cuda.get_device_capability(device)),
                           "torch_version": str(torch.__version__), "cuda_runtime": torch.version.cuda,
                           "optimizer_steps": steps, "max_abs_parameter_update": max_update, "peak_tensor_bytes": torch.cuda.max_memory_allocated(device),
                           "elapsed_seconds": round(time.perf_counter() - started, 3)}
    for name, obj in (("decoder.json", checkpoint), ("training_report.json", report)):
        temp = destination / (name + ".partial")
        temp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf8")
        temp.replace(destination / name)
    print(json.dumps(report["test"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("subset", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cuda-index", type=int, default=0)
    args = parser.parse_args()
    train(args.subset, args.output, args.cuda_index)
