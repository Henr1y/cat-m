from __future__ import annotations

import importlib
import sys
import warnings
from pathlib import Path
from typing import Any

from .config import AAGNET_INSTANCE_THRESHOLD, AAGNET_ROOT, AAGNET_WEIGHTS
from .schemas import dump_json


def _ensure_model_evidence(result: dict[str, Any], runtime: Any) -> None:
    """Add an explicit fallback evidence contract for the released CPU demo.

    CUDA inference exposes pre-threshold logits in ``aagnet_cuda``.  The
    upstream CPU wrapper returns only postprocessed labels, so this fallback is
    intentionally marked approximate instead of pretending to be calibrated.
    """

    if result.get("model_evidence"):
        return
    face_to_instance: dict[int, dict[str, Any]] = {}
    for instance in result.get("instances", []):
        for face_id in instance.get("face_ids", []):
            face_to_instance[int(face_id)] = instance
    predictions = []
    for face_id, label in enumerate(result.get("semantic_labels", [])):
        instance = face_to_instance.get(face_id, {})
        predictions.append(
            {
                "face_id": face_id,
                "predicted_class": label,
                "confidence": instance.get("confidence"),
                "top_classes": [
                    {"class": label, "probability": instance.get("confidence")}
                ],
                "bottom_probability": (
                    1.0 if face_id in instance.get("bottom_face_ids", []) else 0.0
                ),
            }
        )
    instance_by_face = {
        face_id: str(instance.get("instance_id"))
        for face_id, instance in face_to_instance.items()
    }
    links = []
    seen: set[tuple[int, int]] = set()
    for source, target in result.get("edges", []):
        pair = tuple(sorted((int(source), int(target))))
        if pair[0] == pair[1] or pair in seen:
            continue
        seen.add(pair)
        links.append(
            {
                "face_ids": list(pair),
                "affinity": (
                    1.0
                    if instance_by_face.get(pair[0]) == instance_by_face.get(pair[1])
                    and pair[0] in instance_by_face
                    else 0.0
                ),
                "brep_adjacent": True,
            }
        )
    result["model_evidence"] = {
        "schema": "BIT-AAGNet-Raw-Evidence/1.0",
        "evidence_level": "postprocessed_cpu_fallback_not_calibrated",
        "thresholds": {
            "instance": float(getattr(runtime, "instance_threshold", 0.5)),
            "bottom": float(getattr(runtime, "bottom_threshold", 0.5)),
        },
        "face_predictions": predictions,
        "adjacent_face_affinities": links,
        "note": "CPU 外部包装未暴露 logits；概率字段仅为后处理回退证据。",
    }


def _prepend_import_path(path: Path) -> None:
    value = str(path)
    if value not in sys.path:
        sys.path.insert(0, value)


def _torch_status() -> dict[str, Any]:
    try:
        import torch

        cuda_ready = bool(torch.cuda.is_available())
        return {
            "available": True,
            "torch_version": torch.__version__,
            "cuda_available": cuda_ready,
            "device": "cuda:0" if cuda_ready else "cpu",
            "device_name": torch.cuda.get_device_name(0) if cuda_ready else "CPU",
        }
    except Exception as exc:
        return {
            "available": False,
            "cuda_available": False,
            "device": "cpu",
            "device_name": "CPU",
            "error": f"{type(exc).__name__}: {exc}",
        }


def _patch_aagnet_step_loader() -> None:
    """Allow semantic-PMI AP242 files whose single solid is wrapped in a compound.

    The released extractor asserts ``TopoDS_Solid``.  AP242 presentation and
    PMI roots commonly make ``STEPControl_Reader.OneShape`` a compound even
    when it contains exactly one manufacturing solid.  Unwrapping that one
    solid keeps the original B-Rep faces; multi-solid files remain rejected.
    """

    extractor_module = importlib.import_module("dataset.AAGExtractor")
    extractor_class = extractor_module.AAGExtractor
    if getattr(extractor_class, "_tolrag_ap242_loader", False):
        return

    def load_ap242_solid(self):
        from OCC.Core.STEPControl import STEPControl_Reader

        from tolrag.step_geometry import select_manufacturing_solid

        reader = STEPControl_Reader()
        if reader.ReadFile(str(self.step_file)) != 1:
            raise ValueError(f"STEP 文件读取失败：{self.step_file}")
        reader.TransferRoots()
        shape = reader.OneShape()
        solid, _ = select_manufacturing_solid(shape)
        return solid

    extractor_class.load_body_from_step = load_ap242_solid
    extractor_class._tolrag_ap242_loader = True


class AAGNetAdapter:
    """Lazy adapter for the released AAGNet model and its STEP face ordering.

    AAGNet nodes and the Open CASCADE bridge both enumerate the same transferred
    B-Rep faces.  The semantic mapper still verifies the face count before any
    PMI-to-feature association is accepted.
    """

    def __init__(self, device: str = "auto") -> None:
        runtime = _torch_status()
        self.device = runtime["device"] if device in {"", "auto"} else device
        self.device_reason = (
            "PyTorch CUDA bridge" if self.device.startswith("cuda") else "CPU fallback"
        )
        self._runtime = None
        self._visualization = None

    @property
    def status(self) -> dict[str, Any]:
        runtime = _torch_status()
        from New_AAGNET import ARTIFACT

        missing = [
            str(path)
            for path in (AAGNET_ROOT, AAGNET_WEIGHTS, ARTIFACT)
            if not path.exists()
        ]
        return {
            "ready": not missing and runtime["available"],
            "root": str(AAGNET_ROOT),
            "weights": str(AAGNET_WEIGHTS),
            "decoder": "GRC-ID",
            "decoder_weights": str(ARTIFACT),
            "device": self.device,
            "device_reason": self.device_reason,
            "runtime": runtime,
            "missing": missing,
        }

    def _load(self):
        if self._runtime is not None:
            return self._runtime, self._visualization
        if not AAGNET_ROOT.is_dir():
            raise FileNotFoundError(f"AAGNet 项目不存在：{AAGNET_ROOT}")
        if not AAGNET_WEIGHTS.is_file():
            raise FileNotFoundError(f"AAGNet 权重不存在：{AAGNET_WEIGHTS}")
        warnings.filterwarnings(
            "ignore",
            message=r"Importing from timm\.models\.layers is deprecated.*",
            category=FutureWarning,
        )
        warnings.filterwarnings(
            "ignore", message=r"TypedStorage is deprecated.*", category=UserWarning
        )
        from New_AAGNET.decoder import verify_backbone

        verify_backbone(AAGNET_WEIGHTS)
        _prepend_import_path(AAGNET_ROOT)
        _patch_aagnet_step_loader()
        inference = importlib.import_module("tolrag.neural_runtime")
        try:
            self._visualization = importlib.import_module("web_demo.visualization")
        except ModuleNotFoundError as exc:
            if exc.name not in {'web_demo', 'web_demo.inference', 'web_demo.visualization'}:
                raise
            self._visualization = inference
        # The released visualization loader enumerates every Face in OneShape.
        # For semantic-PMI AP242 that can include presentation-only geometry and
        # therefore disagree with the gAAG built from the product Solid.  Make
        # visualization consume the exact same selected Solid as the bridge and
        # extractor; no face-index approximation is introduced.
        from .step_geometry import load_step_shape

        self._visualization._load_step = load_step_shape
        base_runtime = inference.AAGNetRuntime(
            weight_path=AAGNET_WEIGHTS,
            device=self.device,
            instance_threshold=AAGNET_INSTANCE_THRESHOLD,
        )
        if self.device.startswith("cuda"):
            from .aagnet_cuda import CudaAAGNetRuntime

            self._runtime = CudaAAGNetRuntime(base_runtime, device=self.device)
        else:
            self._runtime = base_runtime
        return self._runtime, self._visualization

    def analyze(self, step_path: Path, output_dir: Path) -> dict[str, Any]:
        runtime, visualization = self._load()
        result = runtime.analyze(step_path)
        evidence_runtime = getattr(runtime, "runtime", runtime)
        _ensure_model_evidence(result, evidence_runtime)
        bottom_face_ids = {
            int(face_id)
            for instance in result.get("instances", [])
            for face_id in instance.get("bottom_face_ids", [])
        }
        model_path = visualization.export_colored_glb(
            step_path,
            result.get("instance_labels", result["semantic_labels"]),
            bottom_face_ids,
            output_dir / "aagnet_features.glb",
            inference_mode=True,
        )
        result["model_path"] = str(model_path)
        result["runtime_device"] = self.device
        result["runtime_device_reason"] = self.device_reason
        dump_json(output_dir / "aagnet_features.json", result)
        return result
