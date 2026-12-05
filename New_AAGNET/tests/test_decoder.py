import numpy as np
import torch

from New_AAGNET.decoder import ConnectionHead, NAME, decode, evidence, legacy_components, load_decoder, scores
from tolrag.neural_runtime import FEATURE_NAMES
from tolrag.feature_consolidation import consolidate_manufacturing_features
from tolrag.schemas import FaceDescriptor


def example(reverse=False):
    pairs = [[0, 1], [1, 0], [1, 2], [2, 1], [2, 3], [3, 2]]
    if reverse:
        pairs = pairs[::-1]
    categories = torch.full((4, 25), -12.0)
    categories[0, 14] = categories[2, 14] = 4
    categories[1, 22], categories[1, 14] = 4, 3.9
    categories[3, 24] = 4
    raw = {"graph": {"edges": list(zip(*pairs))}, "graph_edge_attr": [[1,0,0] + [0]*9]*6,
           "graph_face_attr": [[1,0,0,0,0]]*4}
    return evidence(raw, categories, torch.ones(1, 4, 4), torch.tensor([8.,-8.,-8.,-8.]))


def test_symmetry_initial_residual_and_finite_trained_weights():
    part = example()
    np.testing.assert_array_equal(part.features, example(True).features)
    np.testing.assert_allclose(scores(ConnectionHead(), part), torch.ones(3).sigmoid().numpy())
    model, t, _ = load_decoder()
    assert 0 < t < 1
    assert np.isfinite(scores(model, part)).all()


def test_cross_class_ambiguous_face_can_join_without_merging_stock_or_rejected_edge():
    part = example()
    result = decode(part, np.array([0.99,0.1,0.99]), 0.5, legacy_components(part, 0.95), FEATURE_NAMES)
    assert [(x["feature_type"], x["face_ids"]) for x in result] == [
        ("rectangular_pocket",[0,1]), ("rectangular_pocket",[2])]
    assert result[0]["bottom_face_ids"] == [0]
    assert all(x["instance_decoder"] == NAME for x in result)


def test_legacy_consolidator_respects_decoder_partition_and_preserves_unknown_roles():
    frags = [{"feature_id": str(i), "feature_type": "blind_hole", "face_ids": [i],
              "instance_decoder": NAME, "bottom_face_ids": [], "model_quality_status": "accepted",
              "aagnet_confidence": 0.99} for i in range(2)]
    descriptors = [FaceDescriptor(face_id=i, surface_type="cone", area_mm2=1,
                                  centroid_mm=[0,0,0], bbox_mm=[0]*6) for i in range(2)]
    aagnet = {"edges": [[0,1]], "model_evidence": {
        "adjacent_face_affinities": [{"face_ids":[0,1],"affinity":0.999}]}}
    features, _, audit = consolidate_manufacturing_features(frags, descriptors, {}, {}, aagnet)
    assert audit["merge_links_used"] == []
    assert [f["face_roles"]["unknown_faces"] for f in features] == [[0],[1]]
    assert not any(f["planning_eligible"] for f in features)

def test_training_fails_before_reading_data_when_cuda_is_unavailable(monkeypatch, tmp_path):
    import pytest
    from New_AAGNET.train import train

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="requires a CUDA-enabled"):
        train(tmp_path / "absent.zip", tmp_path / "result")
    assert not (tmp_path / "result").exists()
