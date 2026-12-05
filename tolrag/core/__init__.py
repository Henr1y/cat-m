"""Core configuration, dual-source contracts, input modes, and schema helpers."""
from tolrag.config import (
    AAGNET_ROOT,
    AAGNET_WEIGHTS,
    CATALOG_ROOT,
    DATA_ROOT,
    KG_ROOT,
    KNOWLEDGE_ROOT,
    OUTPUT_ROOT,
    PROJECT_ROOT,
    PROJECT_VERSION,
    ProviderConfig,
    ensure_project_dirs,
    resolve_provider,
)
from tolrag.contracts import (
    InputContractError,
    enforce_semantic_gate,
    sha256,
    unified_evidence_graph,
    validate_pair,
)
from tolrag.english import contains_cjk, display_name
from tolrag.input_modes import INPUT_MODE_AP242_ONLY, INPUT_MODE_PAIRED, mode_contract
from tolrag.schemas import dump_json

__all__ = [
    "AAGNET_ROOT",
    "AAGNET_WEIGHTS",
    "CATALOG_ROOT",
    "DATA_ROOT",
    "INPUT_MODE_AP242_ONLY",
    "INPUT_MODE_PAIRED",
    "InputContractError",
    "KG_ROOT",
    "KNOWLEDGE_ROOT",
    "OUTPUT_ROOT",
    "PROJECT_ROOT",
    "PROJECT_VERSION",
    "ProviderConfig",
    "contains_cjk",
    "display_name",
    "dump_json",
    "enforce_semantic_gate",
    "ensure_project_dirs",
    "mode_contract",
    "resolve_provider",
    "sha256",
    "unified_evidence_graph",
    "validate_pair",
]
