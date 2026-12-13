"""Semantic Cache — caching of LLM responses via dense embedding similarity."""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from typing import Any, cast

import numpy as np

from noema.context import get_tenant_id
from noema.embeddings import get_embedder
from noema.logging import get_logger

log = get_logger(__name__)


@dataclass
class CacheEntry:
    prompt_hash: str
    response: str
    model: str
    tokens_used: int = 0
    timestamp: float = 0.0
    hit_count: int = 1
    embedding: list[float] = field(default_factory=list)
    scope: str = ""
    expires_at: float = 0.0


class SemanticCache:
    def __init__(self, max_size: int = 500, similarity_threshold: float = 0.92) -> None:
        if max_size < 1:
            raise ValueError("cache max_size must be positive")
        self.max_size = max_size
        self.similarity_threshold = similarity_threshold
        self._entries: dict[str, CacheEntry] = {}
        self._embedder = get_embedder()
        self._stats = {"hits": 0, "misses": 0, "evictions": 0}

    def _hash_prompt(self, messages: list[dict[str, str]]) -> str:
        content = json.dumps(messages, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(content.encode()).hexdigest()[:32]

    def _scope(
        self, messages: list[dict[str, str]], model: str, tenant_id: str, namespace: str
    ) -> str:
        # Structured encoding avoids ambiguous delimiters in user-controlled IDs.
        roles = [
            (m.get("role", ""), m.get("content", "") if m.get("role") != "user" else "")
            for m in messages
        ]
        encoded = json.dumps([tenant_id, model, namespace, roles], ensure_ascii=False)
        return hashlib.sha256(encoded.encode()).hexdigest()

    def _cache_key(self, messages: list[dict[str, str]], scope: str) -> str:
        return f"v2:{scope}:{self._hash_prompt(messages)}"

    def _insert(self, key: str, entry: CacheEntry) -> None:
        if key not in self._entries and len(self._entries) >= self.max_size:
            oldest = min(self._entries, key=lambda k: self._entries[k].timestamp)
            del self._entries[oldest]
            self._stats["evictions"] += 1
        self._entries[key] = entry

    def _prompt_text(self, messages: list[dict[str, str]]) -> str:
        return " ".join(m.get("content", "") for m in messages)

    def _compute_embedding(self, text: str) -> list[float]:
        vec = self._embedder.embed_one(text).flatten()
        return vec.tolist()

    def get(
        self,
        messages: list[dict[str, str]],
        model: str,
        tenant_id: str = "",
        *,
        namespace: str = "",
        semantic: bool = True,
    ) -> str | None:
        scope = self._scope(messages, model, tenant_id or get_tenant_id(), namespace)
        prompt_hash = self._cache_key(messages, scope)
        now = time.time()
        entry = self._entries.get(prompt_hash)
        if entry is not None and entry.expires_at <= now:
            del self._entries[prompt_hash]
            entry = None

        if entry is not None:
            entry.hit_count += 1
            self._stats["hits"] += 1
            log.debug("cache_exact_hit", key=prompt_hash[:8], model=model)
            return entry.response

        if semantic and len(self._entries) > 10:
            query_text = self._prompt_text(messages)
            qvec = np.asarray(self._compute_embedding(query_text), dtype=np.float32)
            keys: list[str] = []
            vectors: list[list[float]] = []
            for key, entry in self._entries.items():
                if entry.scope != scope or entry.expires_at <= now:
                    continue
                if entry.embedding and len(entry.embedding) == len(qvec):
                    keys.append(key)
                    vectors.append(entry.embedding)

            if vectors:
                # Vectorized similarity: embed_one output is L2-normalized, so
                # a matrix-vector product is exactly cosine similarity.
                sims = np.asarray(vectors, dtype=np.float32) @ qvec
                best_idx = int(np.argmax(sims))
                best_sim = float(sims[best_idx])
                if best_sim >= self.similarity_threshold:
                    entry = self._entries[keys[best_idx]]
                    entry.hit_count += 1
                    self._stats["hits"] += 1
                    log.debug(
                        "cache_semantic_hit", key=keys[best_idx][:8], similarity=round(best_sim, 3)
                    )
                    return entry.response

        self._stats["misses"] += 1
        return None

    def set(
        self,
        messages: list[dict[str, str]],
        response: str,
        model: str,
        tokens_used: int = 0,
        tenant_id: str = "",
        *,
        namespace: str = "",
        semantic: bool = True,
        ttl: int = 3600,
    ) -> None:
        if ttl <= 0:
            return
        scope = self._scope(messages, model, tenant_id or get_tenant_id(), namespace)
        prompt_hash = self._cache_key(messages, scope)
        now = time.time()
        embedding = self._compute_embedding(self._prompt_text(messages)) if semantic else []
        self._insert(
            prompt_hash,
            CacheEntry(
                prompt_hash=prompt_hash,
                response=response,
                model=model,
                tokens_used=tokens_used,
                timestamp=now,
                embedding=embedding,
                scope=scope,
                expires_at=now + ttl,
            ),
        )

    @staticmethod
    def _cosine_similarity(a: list[float], b: list[float]) -> float:
        if not a or not b or len(a) != len(b):
            return 0.0
        dot = sum(x * y for x, y in zip(a, b, strict=False))
        norm_a = sum(x * x for x in a) ** 0.5
        norm_b = sum(y * y for y in b) ** 0.5
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return cast("float", dot / (norm_a * norm_b))

    def clear(self) -> None:
        self._entries.clear()
        self._stats = {"hits": 0, "misses": 0, "evictions": 0}

    def stats(self) -> dict[str, Any]:
        total = self._stats["hits"] + self._stats["misses"]
        return {
            "size": len(self._entries),
            "max_size": self.max_size,
            "hits": self._stats["hits"],
            "misses": self._stats["misses"],
            "hit_rate": round(self._stats["hits"] / total, 3) if total > 0 else 0,
            "evictions": self._stats["evictions"],
            "threshold": self.similarity_threshold,
            "semantic": self._embedder.is_semantic,
        }


_cache: SemanticCache | None = None


def get_cache() -> SemanticCache:
    global _cache
    if _cache is None:
        _cache = SemanticCache()
    return _cache
