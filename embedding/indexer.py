# FILE: embedding/indexer.py
# nodes/ 와 tools/ 폴더를 자동 스캔해서 BaseNode/BaseTool 서브클래스를 발견하고
# description을 임베딩한 인덱스를 빌드해 디스크에 저장한다.
from __future__ import annotations

import importlib
import inspect
import os
import pkgutil
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from dotenv import load_dotenv

from core.base_node import BaseNode
from core.base_tool import BaseTool
from embedding import store
from embedding.store import IndexEntry, IndexFile


_EMBED_MODEL_CANDIDATES = [
    "text-embedding-004",
    "models/text-embedding-004",
    "embedding-001",
    "models/embedding-001",
]


# ── 발견 ──────────────────────────────────────────────────────────────────

def _iter_submodules(package_name: str) -> List[Tuple[str, Path]]:
    """package_name 패키지의 직속 모듈 목록을 (module_path, file_path)로 반환."""
    pkg = importlib.import_module(package_name)
    pkg_dir = Path(pkg.__file__).parent if pkg.__file__ else None
    if pkg_dir is None:
        return []
    out: List[Tuple[str, Path]] = []
    for info in pkgutil.iter_modules([str(pkg_dir)]):
        if info.ispkg or info.name.startswith("_"):
            continue
        full = f"{package_name}.{info.name}"
        out.append((full, pkg_dir / f"{info.name}.py"))
    return out


def _classes_in_module(module_path: str, base) -> List[type]:
    mod = importlib.import_module(module_path)
    found: List[type] = []
    for _, cls in inspect.getmembers(mod, inspect.isclass):
        if cls is base:
            continue
        if not issubclass(cls, base):
            continue
        if cls.__module__ != mod.__name__:
            continue   # re-export는 무시
        if inspect.isabstract(cls):
            continue
        if not getattr(cls, "name", "") or not getattr(cls, "description", ""):
            continue
        found.append(cls)
    return found


def discover() -> List[IndexEntry]:
    """nodes/ 와 tools/ 폴더의 모든 BaseNode/BaseTool 서브클래스 수집."""
    entries: List[IndexEntry] = []

    for mod_path, fp in _iter_submodules("nodes"):
        for cls in _classes_in_module(mod_path, BaseNode):
            entries.append(IndexEntry(
                name=cls.name,
                description=cls.description,
                module_path=mod_path,
                class_name=cls.__name__,
                kind="node",
                source_mtime=fp.stat().st_mtime if fp.exists() else 0.0,
            ))

    for mod_path, fp in _iter_submodules("tools"):
        for cls in _classes_in_module(mod_path, BaseTool):
            entries.append(IndexEntry(
                name=cls.name,
                description=cls.description,
                module_path=mod_path,
                class_name=cls.__name__,
                kind="tool",
                source_mtime=fp.stat().st_mtime if fp.exists() else 0.0,
            ))

    return entries


# ── 임베딩 ────────────────────────────────────────────────────────────────

class _Embedder:
    """Gemini 임베딩 사용 가능 시 사용, 아니면 None을 반환."""

    def __init__(self, api_key: Optional[str] = None) -> None:
        load_dotenv()
        self.client = None
        self.model: Optional[str] = None
        key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not key:
            print("  [Indexer] API 키 없음 → 임베딩 없이 키워드 검색 폴백")
            return
        try:
            from google import genai
            self.client = genai.Client(api_key=key)
            self.model = self._find_model()
        except Exception as e:
            print(f"  [Indexer] 임베딩 클라이언트 초기화 실패: {e}")
            self.client = None
        if self.client is not None and self.model is None:
            print("  [Indexer] 사용 가능한 임베딩 모델 없음 → 키워드 폴백")

    def _find_model(self) -> Optional[str]:
        for m in _EMBED_MODEL_CANDIDATES:
            try:
                r = self.client.models.embed_content(model=m, contents="test")
                _ = r.embeddings[0].values
                return m
            except Exception:
                continue
        return None

    def embed(self, text: str) -> Optional[List[float]]:
        if not self.client or not self.model:
            return None
        try:
            r = self.client.models.embed_content(model=self.model, contents=text)
            return list(r.embeddings[0].values)
        except Exception as e:
            print(f"  [Indexer] 임베딩 실패: {e}")
            return None


# ── 빌드 ──────────────────────────────────────────────────────────────────

def build_index(api_key: Optional[str] = None, verbose: bool = True) -> IndexFile:
    """nodes/, tools/ 자동 스캔 → 임베딩 → 디스크 저장."""
    entries = discover()
    if verbose:
        print(f"  [Indexer] 발견: {len(entries)}개 (nodes/tools 합산)")
        for e in entries:
            print(f"    - {e.kind}: {e.name} ({e.module_path}.{e.class_name})")

    embedder = _Embedder(api_key=api_key)
    for e in entries:
        e.embedding = embedder.embed(e.description)

    index = IndexFile(entries=entries, embed_model=embedder.model)
    fp = store.save(index)
    if verbose:
        print(f"  [Indexer] 저장: {fp}")
    return index


def ensure_loaded(api_key: Optional[str] = None) -> IndexFile:
    """
    캐시가 없거나 stale하면 새로 빌드, 아니면 로드.
    discover() 결과(클래스 단위)를 캐시 entries와 비교해 재빌드 여부를 판단한다.
    """
    cached = store.load()
    if cached is None:
        print("  [Indexer] 캐시 없음 → 신규 빌드")
        return build_index(api_key=api_key)

    fresh = discover()
    fresh_keys = {(e.name, e.module_path, e.class_name) for e in fresh}
    cached_keys = {(e.name, e.module_path, e.class_name) for e in cached.entries}

    if fresh_keys != cached_keys:
        print("  [Indexer] 노드/툴 목록 변경 감지 → 재빌드")
        return build_index(api_key=api_key)

    cached_mtime = {e.name: e.source_mtime for e in cached.entries}
    for e in fresh:
        prev = cached_mtime.get(e.name, 0.0)
        if abs(e.source_mtime - prev) > 1.0:
            print(f"  [Indexer] {e.name} 소스 변경 감지 → 재빌드")
            return build_index(api_key=api_key)

    print(f"  [Indexer] 캐시 사용: {len(cached.entries)}개 entry")
    return cached


# ── CLI ──────────────────────────────────────────────────────────────────

def _add_project_root_to_path() -> None:
    root = Path(__file__).resolve().parent.parent
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))


if __name__ == "__main__":
    _add_project_root_to_path()
    build_index()
