from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .config import CATALOG_ROOT, KG_ROOT, KNOWLEDGE_ROOT, OUTPUT_ROOT


EMBEDDING_MODEL_ID = "BAAI/bge-m3"
_EMBEDDER: "_BgeEmbedder | None" = None
_EMBEDDER_ERROR: str | None = None


class _BgeEmbedder:
    """Process-wide lazy bge-m3 dense encoder (CLS pooling, L2-normalized)."""

    def __init__(self) -> None:
        import torch
        from transformers import AutoModel, AutoTokenizer

        self._torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(EMBEDDING_MODEL_ID)
        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if self.device.startswith("cuda") else torch.float32
        self.model = (
            AutoModel.from_pretrained(EMBEDDING_MODEL_ID, torch_dtype=dtype)
            .to(self.device)
            .eval()
        )

    def encode(self, texts: list[str], batch_size: int = 16) -> np.ndarray:
        torch = self._torch
        chunks: list[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, len(texts), batch_size):
                batch = self.tokenizer(
                    texts[start : start + batch_size],
                    padding=True,
                    truncation=True,
                    max_length=512,
                    return_tensors="pt",
                ).to(self.device)
                hidden = self.model(**batch).last_hidden_state[:, 0]
                normalized = torch.nn.functional.normalize(hidden, dim=-1)
                chunks.append(normalized.float().cpu().numpy())
        return np.concatenate(chunks, axis=0) if chunks else np.zeros((0, 1024), dtype=np.float32)


def _shared_embedder() -> "_BgeEmbedder":
    global _EMBEDDER, _EMBEDDER_ERROR
    if _EMBEDDER is None:
        if _EMBEDDER_ERROR is not None:
            raise RuntimeError(_EMBEDDER_ERROR)
        try:
            _EMBEDDER = _BgeEmbedder()
        except Exception as exc:
            _EMBEDDER_ERROR = f"{type(exc).__name__}: {exc}"
            raise RuntimeError(_EMBEDDER_ERROR) from exc
    return _EMBEDDER


@dataclass
class KnowledgeHit:
    source: str
    content: str
    score: float
    kind: str = "document"

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "content": self.content,
            "score": round(float(self.score), 4),
            "kind": self.kind,
        }


def _flatten_json(value: Any, prefix: str = "") -> list[str]:
    if isinstance(value, dict):
        lines = []
        for key, item in value.items():
            label = f"{prefix}.{key}" if prefix else str(key)
            lines.extend(_flatten_json(item, label))
        return lines
    if isinstance(value, list):
        lines = []
        for index, item in enumerate(value):
            lines.extend(_flatten_json(item, f"{prefix}[{index}]"))
        return lines
    return [f"{prefix}: {value}"]


def _chunk_text(text: str, target: int = 900) -> list[str]:
    paragraphs = [
        paragraph.strip()
        for paragraph in re.split(r"\n\s*\n", text)
        if paragraph.strip()
    ]
    chunks: list[str] = []
    current = ""
    for paragraph in paragraphs:
        if current and len(current) + len(paragraph) > target:
            chunks.append(current)
            current = paragraph
        else:
            current = f"{current}\n\n{paragraph}".strip()
    if current:
        chunks.append(current)
    return chunks


class KnowledgeStore:
    """Local hybrid RAG: bge-m3 dense retrieval + structured KG subgraphs.

    ``retrieval_mode``:
      - "embedding": bge-m3 dense document retrieval (default when available);
      - "tfidf": char n-gram TF-IDF, retained as the documented ablation baseline;
      - "auto": try embedding lazily on first query, fall back to TF-IDF and
        record the reason honestly in ``retrieval_status``.
    The environment variable TOLRAG_RETRIEVAL_MODE overrides the constructor.
    """

    def __init__(self, retrieval_mode: str | None = None) -> None:
        mode = (retrieval_mode or os.getenv("TOLRAG_RETRIEVAL_MODE") or "auto").lower()
        if mode not in {"auto", "embedding", "tfidf", "disabled"}:
            raise ValueError("retrieval_mode must be auto/embedding/tfidf/disabled")
        self.retrieval_mode = mode
        initial_active = {
            "tfidf": "tfidf",
            "disabled": "disabled",
        }.get(mode, "pending_first_query")
        self.retrieval_status: dict[str, Any] = {
            "requested_mode": mode,
            "active_mode": initial_active,
            "embedding_model": None,
            "fallback_reason": (
                "retrieval intentionally disabled (no_rag ablation arm)"
                if mode == "disabled"
                else None
            ),
        }
        self.documents: list[dict[str, str]] = []
        self.triples: list[dict[str, Any]] = []
        self._vectorizer = None
        self._matrix = None
        self._embeddings: np.ndarray | None = None
        self.reload()

    def reload(self) -> None:
        self.documents = []
        for root in (KNOWLEDGE_ROOT, CATALOG_ROOT):
            if not root.exists():
                continue
            for path in sorted(root.rglob("*")):
                if not path.is_file() or path.suffix.lower() not in {
                    ".md",
                    ".txt",
                    ".json",
                }:
                    continue
                if path.suffix.lower() == ".json":
                    payload = json.loads(path.read_text(encoding="utf-8"))
                    text = "\n".join(_flatten_json(payload))
                else:
                    text = path.read_text(encoding="utf-8", errors="ignore")
                for index, chunk in enumerate(_chunk_text(text)):
                    self.documents.append(
                        {
                            "source": f"{path.name}#{index + 1}",
                            "content": chunk,
                        }
                    )

        self.triples = []
        for path in sorted(KG_ROOT.glob("*.json")):
            payload = json.loads(path.read_text(encoding="utf-8"))
            rows = payload if isinstance(payload, list) else payload.get("triples", [])
            self.triples.extend(row for row in rows if isinstance(row, dict))
        self._embeddings = None
        self._fit()

    def _corpus_digest(self) -> str:
        hasher = hashlib.sha256()
        for item in self.documents:
            hasher.update(item["source"].encode("utf-8"))
            hasher.update(item["content"].encode("utf-8"))
        return hasher.hexdigest()[:24]

    def _ensure_embeddings(self) -> bool:
        """Lazily encode the corpus with bge-m3; disk-cached per corpus digest."""

        if self.retrieval_mode == "tfidf" or not self.documents:
            return False
        if self._embeddings is not None:
            return True
        if self.retrieval_status.get("fallback_reason"):
            return False
        cache_dir = OUTPUT_ROOT / "cache"
        cache_path = cache_dir / f"knowledge_embeddings_{self._corpus_digest()}.npz"
        try:
            if cache_path.is_file():
                payload = np.load(cache_path, allow_pickle=False)
                matrix = np.asarray(payload["embeddings"], dtype=np.float32)
                if len(matrix) == len(self.documents):
                    self._embeddings = matrix
                    self.retrieval_status.update(
                        {
                            "active_mode": "embedding",
                            "embedding_model": EMBEDDING_MODEL_ID,
                            "corpus_embedding_cache": str(cache_path),
                        }
                    )
                    return True
            embedder = _shared_embedder()
            matrix = embedder.encode([item["content"] for item in self.documents])
            cache_dir.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(cache_path, embeddings=matrix)
            self._embeddings = matrix
            self.retrieval_status.update(
                {
                    "active_mode": "embedding",
                    "embedding_model": EMBEDDING_MODEL_ID,
                    "embedding_device": embedder.device,
                    "corpus_embedding_cache": str(cache_path),
                }
            )
            return True
        except Exception as exc:
            if self.retrieval_mode == "embedding":
                raise
            self.retrieval_status.update(
                {
                    "active_mode": "tfidf",
                    "fallback_reason": f"{type(exc).__name__}: {exc}",
                }
            )
            return False

    def _fit(self) -> None:
        self._vectorizer = None
        self._matrix = None
        if not self.documents:
            return
        try:
            from sklearn.feature_extraction.text import TfidfVectorizer

            self._vectorizer = TfidfVectorizer(
                analyzer="char",
                ngram_range=(2, 4),
                min_df=1,
                sublinear_tf=True,
            )
            self._matrix = self._vectorizer.fit_transform(
                item["content"] for item in self.documents
            )
        except Exception:
            self._vectorizer = None
            self._matrix = None

    @staticmethod
    def _tokens(text: str) -> set[str]:
        lowered = text.lower()
        latin = re.findall(r"[a-z0-9.+/&-]{2,}", lowered)
        chinese = [
            lowered[index : index + 2]
            for index in range(max(0, len(lowered) - 1))
            if "\u4e00" <= lowered[index] <= "\u9fff"
        ]
        return set(latin + chinese)

    def _document_hits(self, query: str, top_k: int) -> list[KnowledgeHit]:
        if not self.documents:
            return []
        if self._ensure_embeddings():
            try:
                query_vector = _shared_embedder().encode([query])[0]
            except Exception as exc:
                if self.retrieval_mode == "embedding":
                    raise
                self.retrieval_status.update(
                    {
                        "active_mode": "tfidf",
                        "fallback_reason": f"query encoding failed: {type(exc).__name__}: {exc}",
                    }
                )
            else:
                scores = self._embeddings @ query_vector
                order = np.argsort(-scores)[:top_k]
                return [
                    KnowledgeHit(
                        source=self.documents[int(index)]["source"],
                        content=self.documents[int(index)]["content"],
                        score=float(scores[int(index)]),
                        kind="document_embedding",
                    )
                    for index in order
                    if float(scores[int(index)]) > 0.15
                ]
        if self.retrieval_status.get("active_mode") == "pending_first_query":
            self.retrieval_status["active_mode"] = "tfidf"
        if self._vectorizer is not None and self._matrix is not None:
            vector = self._vectorizer.transform([query])
            scores = (self._matrix @ vector.T).toarray().reshape(-1)
        else:
            query_tokens = self._tokens(query)
            scores = np.asarray(
                [
                    len(query_tokens & self._tokens(item["content"]))
                    / max(len(query_tokens), 1)
                    for item in self.documents
                ],
                dtype=float,
            )
        order = np.argsort(-scores)[:top_k]
        return [
            KnowledgeHit(
                source=self.documents[int(index)]["source"],
                content=self.documents[int(index)]["content"],
                score=float(scores[int(index)]),
            )
            for index in order
            if float(scores[int(index)]) > 0
        ]

    def _kg_hits(self, query: str, limit: int) -> list[KnowledgeHit]:
        query_tokens = self._tokens(query)
        scored: list[KnowledgeHit] = []
        for row in self.triples:
            text = " ".join(
                str(row.get(key, ""))
                for key in ("head", "relation", "tail", "source", "keywords")
            )
            overlap = len(query_tokens & self._tokens(text))
            if not overlap:
                continue
            content = (
                f"({row.get('head', '')}) --{row.get('relation', '')}--> "
                f"({row.get('tail', '')})"
            )
            if row.get("constraint"):
                content += f"；约束: {row['constraint']}"
            scored.append(
                KnowledgeHit(
                    source=str(row.get("source", "manufacturing_kg.json")),
                    content=content,
                    score=min(1.0, 0.35 + overlap * 0.12),
                    kind="kg",
                )
            )
        return sorted(scored, key=lambda item: item.score, reverse=True)[:limit]

    def kg_subgraph(
        self,
        seed_terms: list[str],
        *,
        max_rows: int = 12,
    ) -> list[dict[str, Any]]:
        """Conditional KG subgraph: seed-head triples plus one-hop expansion.

        Seeds are feature types, process names, material or IT-grade terms.
        First layer: triples whose head/keywords match a seed. Second layer:
        triples whose head appears in a first-layer tail (Feature -> Process ->
        Capability/Risk paths). Deterministic and fully traceable.
        """

        if self.retrieval_mode == "disabled":
            return []
        seed_tokens: set[str] = set()
        for term in seed_terms:
            seed_tokens |= self._tokens(str(term))
        if not seed_tokens:
            return []

        def row_text(row: dict[str, Any], keys: tuple[str, ...]) -> str:
            return " ".join(str(row.get(key, "")) for key in keys)

        first_layer = []
        for row in self.triples:
            head_tokens = self._tokens(row_text(row, ("head", "keywords")))
            if seed_tokens & head_tokens:
                first_layer.append(row)
        tail_tokens: set[str] = set()
        for row in first_layer:
            tail_tokens |= self._tokens(str(row.get("tail", "")))
        second_layer = []
        first_ids = {id(row) for row in first_layer}
        for row in self.triples:
            if id(row) in first_ids:
                continue
            head_tokens = self._tokens(str(row.get("head", "")))
            if head_tokens and head_tokens <= tail_tokens | seed_tokens:
                second_layer.append(row)
            elif head_tokens & tail_tokens and len(head_tokens & tail_tokens) >= 2:
                second_layer.append(row)

        hits: list[KnowledgeHit] = []
        for depth, rows in ((1, first_layer), (2, second_layer)):
            for row in rows:
                content = (
                    f"({row.get('head', '')}) --{row.get('relation', '')}--> "
                    f"({row.get('tail', '')})"
                )
                if row.get("constraint"):
                    content += f"；约束: {row['constraint']}"
                hits.append(
                    KnowledgeHit(
                        source=str(row.get("source", "manufacturing_kg.json")),
                        content=content,
                        score=1.0 if depth == 1 else 0.6,
                        kind=f"kg_subgraph_hop{depth}",
                    )
                )
        hits.sort(key=lambda item: item.score, reverse=True)
        return [item.to_dict() for item in hits[:max_rows]]

    @property
    def status(self) -> dict[str, Any]:
        return {
            "documents": len(self.documents),
            "kg_triples": len(self.triples),
            **self.retrieval_status,
        }

    def query(self, query: str, top_k: int = 6) -> list[dict[str, Any]]:
        if self.retrieval_mode == "disabled":
            return []
        kg = self._kg_hits(query, max(2, top_k // 2))
        docs = self._document_hits(query, top_k)
        merged = sorted(kg + docs, key=lambda item: item.score, reverse=True)
        return [item.to_dict() for item in merged[:top_k]]

    @staticmethod
    def format_context(hits: list[dict[str, Any]]) -> str:
        if not hits:
            return "本地知识库未命中。"
        return "\n\n".join(
            f"[{index}] {item['source']} ({item['kind']}, {item['score']:.3f})\n"
            f"{item['content']}"
            for index, item in enumerate(hits, start=1)
        )


def load_catalog(name: str) -> list[dict[str, Any]]:
    path = CATALOG_ROOT / name
    if not path.is_file():
        return []
    value = json.loads(path.read_text(encoding="utf-8"))
    return value if isinstance(value, list) else value.get("items", [])

