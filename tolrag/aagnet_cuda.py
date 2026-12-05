from __future__ import annotations

import time
import types
from pathlib import Path
from typing import Any

import torch
from torch import nn


class _TorchGraphView:
    """Minimal CUDA graph interface used by the released AAGNet model.

    The released Windows DGL package is CPU-only.  AAGNet inference only needs
    node/edge tensors, EID-ordered endpoints and per-graph node counts, so this
    view preserves that contract while keeping the neural computation in
    PyTorch CUDA.
    """

    def __init__(self, graph: Any, device: torch.device) -> None:
        try:
            source, target = graph.edges(order="eid")
        except TypeError:
            source, target = graph.edges()
        self._source = source.to(device=device, dtype=torch.long)
        self._target = target.to(device=device, dtype=torch.long)
        self._batch_num_nodes = graph.batch_num_nodes().to(
            device=device, dtype=torch.long
        )
        self.ndata = {
            key: value.to(device, non_blocking=True)
            for key, value in graph.ndata.items()
        }
        self.edata = {
            key: value.to(device, non_blocking=True)
            for key, value in graph.edata.items()
        }

    def edges(self):
        return self._source, self._target

    def batch_num_nodes(self):
        return self._batch_num_nodes


class _TorchAvgPooling(nn.Module):
    def forward(self, graph: _TorchGraphView, features: torch.Tensor) -> torch.Tensor:
        counts = [int(value) for value in graph.batch_num_nodes().tolist()]
        return torch.stack(
            [chunk.mean(dim=0) for chunk in torch.split(features, counts, dim=0)],
            dim=0,
        )


def _cuda_pna_forward(
    self,
    graph: _TorchGraphView,
    node_features: torch.Tensor,
    edge_features: torch.Tensor | None = None,
) -> torch.Tensor:
    """Equivalent forward pass for AAGNet's sum/max PNA tower."""
    if edge_features is None:
        raise ValueError("AAGNet PNA inference requires edge attributes")
    source, target = graph.edges()
    messages = self.M(
        torch.cat(
            [
                node_features.index_select(0, source),
                node_features.index_select(0, target),
                edge_features,
            ],
            dim=-1,
        )
    )
    node_count, feature_count = node_features.shape

    summed = torch.zeros(
        (node_count, feature_count),
        dtype=messages.dtype,
        device=messages.device,
    )
    summed.index_add_(0, target, messages)

    maximum = torch.full_like(summed, torch.finfo(messages.dtype).min)
    scatter_index = target[:, None].expand(-1, feature_count)
    maximum.scatter_reduce_(
        0, scatter_index, messages, reduce="amax", include_self=True
    )
    degree = torch.zeros(
        node_count, dtype=torch.long, device=messages.device
    )
    degree.index_add_(0, target, torch.ones_like(target))
    maximum = torch.where(degree[:, None] > 0, maximum, torch.zeros_like(maximum))

    aggregated = torch.cat([summed, maximum], dim=1)
    output = self.U(torch.cat([node_features, aggregated], dim=-1))

    graph_sizes = graph.batch_num_nodes()
    normalizers = torch.cat(
        [
            torch.full(
                (int(size), 1),
                float(size) ** -0.5,
                dtype=output.dtype,
                device=output.device,
            )
            for size in graph_sizes.tolist()
        ],
        dim=0,
    )
    return self.norm_drop(output * normalizers)


def _patch_model_for_cuda(model: nn.Module) -> nn.Module:
    if getattr(model, "_tolrag_cuda_bridge", False):
        return model

    # Match the CPU reference for decisions close to instance thresholds.
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False

    graph_encoder = model.graph_encoder
    for node_conv in graph_encoder.node_convs:
        pna = node_conv.conv
        aggregator_names = [
            getattr(item, "__name__", "") for item in pna.aggregators
        ]
        if aggregator_names != ["aggregate_sum", "aggregate_max"]:
            raise RuntimeError(
                "Unsupported AAGNet PNA aggregators for CUDA bridge: "
                f"{aggregator_names}"
            )
        pna.forward = types.MethodType(_cuda_pna_forward, pna)
    graph_encoder.pool = _TorchAvgPooling()
    model._tolrag_cuda_bridge = True
    return model


class CudaAAGNetRuntime:
    """GPU inference wrapper around the project's released AAGNet runtime."""

    def __init__(self, runtime: Any, device: str = "cuda:0") -> None:
        self.runtime = runtime
        self.device = torch.device(device)
        if self.device.type != "cuda" or not torch.cuda.is_available():
            raise RuntimeError("CudaAAGNetRuntime requires an available CUDA device")

    def analyze(self, step_path: str | Path) -> dict[str, Any]:
        started = time.perf_counter()
        raw_aag, sample = self.runtime.extract(step_path)
        preprocess_seconds = time.perf_counter() - started
        cpu_graph = sample["graph"]
        surface_labels = self.runtime._surface_labels(raw_aag["graph_face_attr"])

        model = _patch_model_for_cuda(self.runtime._build_model())
        cuda_graph = _TorchGraphView(cpu_graph, self.device)
        torch.cuda.synchronize(self.device)
        inference_started = time.perf_counter()
        with torch.inference_mode():
            semantic, instance, bottom = model(cuda_graph)
        torch.cuda.synchronize(self.device)
        inference_seconds = time.perf_counter() - inference_started
        from New_AAGNET.runtime import postprocess
        from .neural_runtime import FEATURE_NAMES

        result = postprocess(raw_aag, semantic, instance, bottom, FEATURE_NAMES,
                             self.runtime.instance_threshold, self.runtime.bottom_threshold)
        summary = {
            "file": Path(step_path).name,
            "mode": "AAGNet CUDA inference with GRC-ID",
            "num_faces": int(raw_aag["graph"]["num_nodes"]),
            "num_directed_edges": len(raw_aag["graph"]["edges"][0]),
            "face_attribute_dim": int(cpu_graph.ndata["x"].shape[1]),
            "edge_attribute_dim": int(cpu_graph.edata["x"].shape[1]),
            "face_uv_grid": list(cpu_graph.ndata["grid"].shape[1:]),
            "surface_counts": {
                name: surface_labels.count(name)
                for name in sorted(set(surface_labels))
            },
            "preprocess_seconds": round(preprocess_seconds, 4),
            "inference_seconds": round(inference_seconds, 4),
            "weights_loaded": self.runtime.has_weights,
            "neural_device": str(self.device),
            "gpu_name": torch.cuda.get_device_name(self.device),
            "gpu_memory_mib": round(
                torch.cuda.memory_allocated(self.device) / 1048576.0, 2
            ),
            "cuda_bridge": "DGL graph data -> equivalent PyTorch CUDA message passing",
        }
        result.update({
            "summary": summary,
            "surface_labels": surface_labels,
            "edges": [list(map(int, edge)) for edge in zip(*raw_aag["graph"]["edges"])],
        })
        return result
