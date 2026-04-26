# FILE: embedding/store.py
# 노드/툴 임베딩 인덱스의 디스크 저장/로드
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional


_CACHE_DIR = Path(__file__).resolve().parent / ".cache"
_CACHE_FILE = _CACHE_DIR / "index.json"


@dataclass
class IndexEntry:
    name: str
    description: str
    module_path: str          # 예: nodes.summarizer
    class_name: str           # 예: SummarizerNode
    kind: str                 # "node" | "tool"
    embedding: Optional[List[float]] = None
    source_mtime: float = 0.0  # 원본 .py 파일 수정 시각

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "module_path": self.module_path,
            "class_name": self.class_name,
            "kind": self.kind,
            "embedding": self.embedding,
            "source_mtime": self.source_mtime,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "IndexEntry":
        return cls(
            name=d["name"],
            description=d["description"],
            module_path=d["module_path"],
            class_name=d["class_name"],
            kind=d["kind"],
            embedding=d.get("embedding"),
            source_mtime=d.get("source_mtime", 0.0),
        )


@dataclass
class IndexFile:
    """디스크에 저장되는 인덱스 전체 구조."""
    entries: List[IndexEntry] = field(default_factory=list)
    embed_model: Optional[str] = None  # 폴백 모드면 None


def cache_path() -> Path:
    return _CACHE_FILE


def exists() -> bool:
    return _CACHE_FILE.exists()


def save(index: IndexFile) -> Path:
    _CACHE_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "embed_model": index.embed_model,
        "entries": [e.to_dict() for e in index.entries],
    }
    _CACHE_FILE.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return _CACHE_FILE


def load() -> Optional[IndexFile]:
    if not _CACHE_FILE.exists():
        return None
    try:
        data = json.loads(_CACHE_FILE.read_text(encoding="utf-8"))
    except Exception:
        return None
    return IndexFile(
        entries=[IndexEntry.from_dict(e) for e in data.get("entries", [])],
        embed_model=data.get("embed_model"),
    )


def is_stale(index: IndexFile, source_files: Dict[str, float]) -> bool:
    """
    인덱스에 등록된 entry들의 source_mtime과 현재 파일의 mtime을 비교.
    source_files: {module_path: mtime}
    파일이 사라지거나 수정 시각이 다르면 stale.
    """
    indexed_modules = {e.module_path for e in index.entries}
    if set(source_files.keys()) != indexed_modules:
        return True
    for e in index.entries:
        cur = source_files.get(e.module_path)
        if cur is None or abs(cur - e.source_mtime) > 1e-6:
            return True
    return False
