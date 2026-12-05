"""Decode the three original heads before probabilities are reduced to top-k."""
import numpy as np
import torch

from .decoder import NAME, decode, evidence, legacy_components, load_decoder, scores


def postprocess(raw, semantic, instance, bottom, names, instance_threshold, bottom_threshold):
    part = evidence(raw, semantic, instance, bottom)
    model, threshold, digest = load_decoder(str(semantic.device))
    edge_scores = scores(model, part)
    original = legacy_components(part, instance_threshold)
    instances = decode(part, edge_scores, threshold, original, names, bottom_threshold)
    raw_prob = torch.from_numpy(part.affinity).sigmoid().numpy()
    predictions = []
    labels = []
    for face, row in enumerate(part.probabilities):
        top = np.argsort(-row, kind="stable")[:3]
        labels.append(names[top[0]])
        predictions.append({
            "face_id": face, "predicted_class": labels[-1], "confidence": float(row[top[0]]),
            "top_classes": [{"class": names[k], "probability": float(row[k])} for k in top],
            "bottom_probability": float(part.bottoms[face]),
        })
    decoded_labels = list(labels)
    for item in instances:
        for face in item["face_ids"]:
            decoded_labels[face] = item["feature_type"]
    return {
        "instances": instances, "semantic_labels": labels, "instance_labels": decoded_labels,
        "model_evidence": {
            "schema": "BIT-AAGNet-Raw-Evidence/1.0",
            "evidence_level": "pre_threshold_probabilities_not_empirically_calibrated",
            "feature_class_order": list(names), "face_predictions": predictions,
            "decoder": {"name": NAME, "weights_sha256": digest, "threshold": threshold,
                        "neural_device": str(next(model.parameters()).device)},
            "thresholds": {"instance": instance_threshold, "bottom": bottom_threshold},
            "adjacent_face_affinities": [
                {"face_ids": pair.tolist(), "affinity": float(raw_score),
                 "decoder_score": float(score), "brep_adjacent": True}
                for pair, raw_score, score in zip(part.edges, raw_prob, edge_scores)
            ],
        },
    }
