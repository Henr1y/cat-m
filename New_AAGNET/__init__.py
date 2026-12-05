"""Geometry- and Role-Conditioned Instance Decoding for AAGNet."""

import os
from pathlib import Path

DEFAULT_CHECKPOINT = Path(__file__).parent / "checkpoints" / "cuda_v1" / "decoder.json"
ARTIFACT = Path(os.environ.get("CAT_M_GRC_CHECKPOINT") or DEFAULT_CHECKPOINT).expanduser().resolve()
