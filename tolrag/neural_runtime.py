"""CPU inference adapter for pinned upstream AAGNet weights and topology."""
from __future__ import annotations
import json
import time
from pathlib import Path
import torch

FEATURE_NAMES = ['chamfer', 'through_hole', 'triangular_passage', 'rectangular_passage', '6sides_passage',
                 'triangular_through_slot', 'rectangular_through_slot', 'circular_through_slot',
                 'rectangular_through_step', '2sides_through_step', 'slanted_through_step', 'Oring',
                 'blind_hole', 'triangular_pocket', 'rectangular_pocket', '6sides_pocket',
                 'circular_end_pocket', 'rectangular_blind_slot', 'v_circular_end_blind_slot',
                 'h_circular_end_blind_slot', 'triangular_blind_step', 'circular_blind_step',
                 'rectangular_blind_step', 'round', 'stock']


class AAGNetRuntime:
    def __init__(self, weight_path: Path, device='cpu', instance_threshold=0.95):
        self.weight_path = Path(weight_path)
        self.root = self.weight_path.parents[1]
        self.device = torch.device(device)
        self.instance_threshold = instance_threshold
        self.bottom_threshold = 0.5
        self.has_weights = True
        self.model = None

    def _build_model(self):
        if self.model is not None:
            return self.model
        from models.inst_segmentors import AAGNetSegmentor
        self.model = AAGNetSegmentor(
            num_classes=25, arch='AAGNetGraphEncoder', edge_attr_dim=12, node_attr_dim=10,
            edge_attr_emb=64, node_attr_emb=64, edge_grid_dim=0, node_grid_dim=7,
            edge_grid_emb=0, node_grid_emb=64, num_layers=3, delta=2, mlp_ratio=2,
            drop=0.25, drop_path=0.25, head_hidden_dim=64, conv_on_edge=False,
            use_uv_gird=True, use_edge_attr=True, use_face_attr=True)
        state = torch.load(self.weight_path, map_location='cpu', weights_only=True)
        self.model.load_state_dict(state, strict=True)
        self.model.to(self.device).eval()
        return self.model

    def extract(self, step_path):
        from dataset.AAGExtractor import AAGExtractor
        from utils.data_utils import load_one_graph, load_statistics, standardization
        schema = json.loads((self.root / 'feature_lists' / 'all.json').read_text())
        raw = AAGExtractor(str(step_path), schema).process()
        sample = load_one_graph(str(step_path), raw)
        standardization(sample, load_statistics(str(self.root / 'weights' / 'attr_stat.json')))
        return raw, sample

    @staticmethod
    def _surface_labels(attributes):
        # Upstream feature_lists/all.json: Plane, Cylinder, Cone, Sphere, Torus.
        names = ['plane', 'cylinder', 'cone', 'sphere', 'torus']
        return [next((name for i, name in enumerate(names) if row[i] > 0.5), 'other') for row in attributes]

    def analyze(self, step_path):
        started = time.perf_counter()
        raw, sample = self.extract(step_path)
        graph = sample['graph'].to(self.device)
        with torch.inference_mode():
            semantic, instance, bottom = self._build_model()(graph)
        from New_AAGNET.runtime import postprocess

        result = postprocess(raw, semantic, instance, bottom, FEATURE_NAMES,
                             self.instance_threshold, self.bottom_threshold)
        result.update({
            "summary": {"num_faces": len(result["semantic_labels"]), "weights_loaded": True,
                        "mode": "AAGNet CPU inference with GRC-ID",
                        "elapsed_seconds": time.perf_counter() - started},
            "surface_labels": self._surface_labels(raw["graph_face_attr"]),
            "edges": [list(map(int, edge)) for edge in zip(*raw["graph"]["edges"])],
        })
        return result


def export_colored_glb(step, labels, bottoms, destination, inference_mode=True):
    import trimesh
    from .step_geometry import mesh_step_faces, normalize_scene
    scene = trimesh.Scene()
    _, meshes = mesh_step_faces(Path(step))
    for i, mesh in enumerate(meshes):
        if mesh is None:
            continue
        import hashlib
        code = hashlib.sha256(str(labels[i]).encode()).digest()
        mesh.visual.face_colors = [60+code[0]//2, 60+code[1]//2, 60+code[2]//2, 255]
        scene.add_geometry(mesh, geom_name=f'Face-{i}')
    normalize_scene(scene)
    destination.write_bytes(scene.export(file_type='glb'))
    return destination
