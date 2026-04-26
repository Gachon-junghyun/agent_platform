# FILE: embedding/registry.py
# EmbeddingRegistry: 인덱스를 로드하고 노드/툴 인스턴스를 검색·반환하는 고수준 인터페이스
from __future__ import annotations

import importlib
import math
import os
import re
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv

from embedding import indexer, store
from embedding.store import IndexEntry, IndexFile


class EmbeddingRegistry:
    """
    노드와 툴을 description 임베딩으로 검색해 인스턴스화하는 레지스트리.

    ToolRegistry가 저수준(직접 등록·검색)이라면, EmbeddingRegistry는
    nodes/ 와 tools/ 를 자동 스캔한 결과를 영속 캐시로부터 로드한다.

    인스턴스는 클래스의 인자 없는 생성자로 생성된다. 노드가 의존성을
    필요로 하면(예: SummarizerNode(embedding_tool=...)) agents/ 에서
    인스턴스를 직접 만들어 override(name, instance)로 주입한다.
    """

    def __init__(self, index: IndexFile) -> None:
        self._index = index
        self._instances: Dict[str, Any] = {}
        self._client = None
        self._embed_model: Optional[str] = index.embed_model
        self._init_query_client()

    # ── 진입점 ────────────────────────────────────────────────────────────

    @classmethod
    def load(cls, force_rebuild: bool = False) -> "EmbeddingRegistry":
        """디스크에서 인덱스 로드. 없거나 stale하면 자동 빌드."""
        if force_rebuild:
            idx = indexer.build_index()
        else:
            idx = indexer.ensure_loaded()
        return cls(idx)

    # ── 인스턴스 관리 ─────────────────────────────────────────────────────

    def _instantiate(self, entry: IndexEntry) -> Any:
        if entry.name in self._instances:
            return self._instances[entry.name]
        mod = importlib.import_module(entry.module_path)
        cls = getattr(mod, entry.class_name)
        inst = cls()
        self._instances[entry.name] = inst
        return inst

    def override(self, name: str, instance: Any) -> None:
        """agent에서 인자가 있는 생성자로 만든 인스턴스를 등록."""
        self._instances[name] = instance

    # ── 조회 ──────────────────────────────────────────────────────────────

    def get(self, name: str) -> Optional[Any]:
        for e in self._index.entries:
            if e.name == name:
                return self._instantiate(e)
        return None

    def all(self) -> List[Any]:
        return [self._instantiate(e) for e in self._index.entries]

    def specs(self) -> List[dict]:
        return [
            {"name": e.name, "description": e.description, "kind": e.kind}
            for e in self._index.entries
        ]

    def search(self, query: str, top_k: int = 4) -> List[Any]:
        if not self._index.entries:
            return []
        top_k = min(top_k, len(self._index.entries))

        scores: List[float]
        q_emb = self._embed_query(query) if self._can_embed() else None

        if q_emb is not None:
            scores = []
            for e in self._index.entries:
                if e.embedding:
                    scores.append(self._cosine(q_emb, e.embedding))
                else:
                    scores.append(self._keyword_score(query, e.description))
        else:
            scores = [self._keyword_score(query, e.description) for e in self._index.entries]

        ranked = sorted(zip(scores, self._index.entries), key=lambda x: x[0], reverse=True)
        return [self._instantiate(e) for _, e in ranked[:top_k]]

    # ── 임베딩 백엔드 (쿼리용) ────────────────────────────────────────────

    def _init_query_client(self) -> None:
        load_dotenv()
        if not self._embed_model:
            return
        key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not key:
            return
        try:
            from google import genai
            self._client = genai.Client(api_key=key)
        except Exception:
            self._client = None

    def _can_embed(self) -> bool:
        return self._client is not None and self._embed_model is not None

    def _embed_query(self, text: str) -> Optional[List[float]]:
        try:
            r = self._client.models.embed_content(model=self._embed_model, contents=text)
            return list(r.embeddings[0].values)
        except Exception:
            return None

    @staticmethod
    def _cosine(a: List[float], b: List[float]) -> float:
        dot = sum(x * y for x, y in zip(a, b))
        norm = math.sqrt(sum(x ** 2 for x in a)) * math.sqrt(sum(x ** 2 for x in b))
        return dot / (norm + 1e-9)

    @staticmethod
    def _keyword_score(query: str, text: str) -> float:
        q = set(re.findall(r"\w+", query.lower()))
        t = set(re.findall(r"\w+", text.lower()))
        if not q or not t:
            return 0.0
        return len(q & t) / len(q | t)
