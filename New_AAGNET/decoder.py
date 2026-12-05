"""Symmetric residual edge prediction and scoped B-Rep instance decoding."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json

import networkx as nx
import numpy as np
import torch
from torch import nn

from . import ARTIFACT

NAME = "GRC-ID"
TARGETS = (1, 12, 13, 14, 15, 16)  # full MFInstSeg: holes and pockets
STOCK = 24
WIDTH = 16


@dataclass
class Evidence:
    probabilities: np.ndarray
    bottoms: np.ndarray
    edges: np.ndarray
    features: np.ndarray
    affinity: np.ndarray


def evidence(raw, semantic, instance, bottom):
    device = semantic.device
    probabilities = semantic.detach().softmax(1)
    bottoms = bottom.detach().sigmoid().flatten()
    logits = instance[0].detach()
    directed = np.asarray(raw["graph"]["edges"], dtype=int).T
    pairs, inverse = np.unique(np.sort(directed, axis=1), axis=0, return_inverse=True)
    geometry = np.zeros((len(pairs), 3), dtype=np.float32)
    edge_attr = np.asarray(raw["graph_edge_attr"], dtype=np.float32).reshape(len(directed), 12)
    np.maximum.at(geometry, inverse, edge_attr[:, :3])
    keep = pairs[:, 0] != pairs[:, 1]
    pairs, geometry = pairs[keep], geometry[keep]
    a, b = torch.as_tensor(pairs.T, device=device, dtype=torch.long)
    affinity = torch.maximum(logits[a, b], logits[b, a])
    surface = torch.as_tensor(raw["graph_face_attr"], device=device, dtype=semantic.dtype)[:, :5]
    pa, pb = probabilities[a], probabilities[b]
    common = torch.minimum(pa, pb)
    features = torch.column_stack((
        affinity.clamp(-15, 15) / 15, common.sum(1), common[:, TARGETS].amax(1),
        torch.minimum(bottoms[a], bottoms[b]), torch.maximum(bottoms[a], bottoms[b]),
        torch.minimum(surface[a], surface[b]), torch.maximum(surface[a], surface[b]),
        torch.as_tensor(geometry, device=device),
    ))
    # Host arrays carry immutable part evidence for graph assembly and metrics.
    probabilities, bottoms, features, affinity = (v.cpu().numpy() for v in (probabilities, bottoms, features, affinity))
    if not all(np.isfinite(x).all() for x in (features, affinity, probabilities, bottoms)):
        raise ValueError("Non-finite AAGNet face or edge evidence")
    return Evidence(probabilities, bottoms, pairs, features, affinity)



class ConnectionHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(18, WIDTH), nn.ReLU(), nn.Linear(WIDTH, 1))
        nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)

    def forward(self, features, affinity):
        return affinity + self.layers(features).flatten()


@lru_cache(maxsize=4)
def load_decoder(device='cpu'):
    payload = ARTIFACT.read_bytes()
    state = json.loads(payload)
    if state["format"] != "GRC-ID/1" or not 0 < state["threshold"] < 1:
        raise ValueError("Incompatible GRC-ID weights or threshold")
    model = ConnectionHead()
    model.load_state_dict({k: torch.tensor(v) for k, v in state["weights"].items()}, strict=True)
    if not all(torch.isfinite(p).all() for p in model.parameters()):
        raise ValueError("Invalid non-finite GRC-ID weights")
    return model.to(device).eval(), state["threshold"], hashlib.sha256(payload).hexdigest()


def verify_backbone(weight_path):
    expected = json.loads(ARTIFACT.read_bytes())["backbone_sha256"]
    if hashlib.sha256(weight_path.read_bytes()).hexdigest() != expected:
        raise ValueError("GRC-ID checkpoint requires its matching pretrained AAGNet backbone")


def scores(model, part):
    with torch.no_grad():
        device = next(model.parameters()).device
        features = torch.as_tensor(part.features, device=device)
        affinity = torch.as_tensor(part.affinity, device=device)
        return model(features, affinity).sigmoid().cpu().numpy()


def legacy_components(part, threshold):
    labels = part.probabilities.argmax(1)
    graph = nx.Graph()
    graph.add_nodes_from(np.flatnonzero(labels != STOCK))
    a, b = part.edges.T
    allowed = (labels[a] == labels[b]) & (labels[a] != STOCK)
    allowed &= torch.from_numpy(part.affinity).sigmoid().numpy() >= threshold
    graph.add_edges_from(part.edges[allowed])
    return list(nx.connected_components(graph))


def decode(part, edge_scores, threshold, original, names, bottom_threshold=0.5):
    """Retain baseline components outside scope. Only ambiguous neighboring
    singletons can join an in-scope seed across a top-class boundary."""
    probs = part.probabilities
    labels = probs.argmax(1)
    seeds = np.isin(labels, TARGETS)
    eligible = seeds.copy()
    for group in original:
        if len(group) == 1:
            face = next(iter(group))
            target_prob = probs[face, list(TARGETS)].max()
            if labels[face] != STOCK and target_prob >= 0.5 * probs[face, labels[face]]:
                eligible[face] = True
    graph = nx.Graph()
    graph.add_nodes_from(np.flatnonzero(seeds))
    a, b = part.edges.T
    allowed = eligible[a] & eligible[b] & (seeds[a] | seeds[b]) & (edge_scores >= threshold)
    graph.add_edges_from(part.edges[allowed])

    claimed = set(graph.nodes)
    groups = [(set(g), True) for g in nx.connected_components(graph)]
    groups.extend((g - claimed, False) for g in original if g - claimed)
    instances = []
    for group, locked in sorted(groups, key=lambda row: min(row[0])):
        faces = sorted(map(int, group))
        mean = probs[faces].mean(axis=0)
        category = TARGETS[int(mean[list(TARGETS)].argmax())] if locked else int(labels[faces[0]])
        record = {
            "instance_id": len(instances), "feature_type": names[category],
            "face_ids": faces, "bottom_face_ids": [f for f in faces if part.bottoms[f] >= bottom_threshold],
            "confidence": float(mean[category]),
        }
        if locked:
            record["instance_decoder"] = NAME
        instances.append(record)
    return instances
