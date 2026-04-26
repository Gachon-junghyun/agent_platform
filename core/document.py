# FILE: core/document.py
# 에이전트 공통 문서 단위
from dataclasses import dataclass


@dataclass
class Document:
    id: str
    filename: str
    content: str
