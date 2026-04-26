# FILE: core/base_node.py
# 모든 노드의 추상 기반 클래스
from abc import ABC, abstractmethod
from typing import Any

from core.base_state import BaseState


class BaseNode(ABC):
    """
    LLM을 호출하는 재사용 가능한 처리 단계.

    name, description은 임베딩 검색의 유일한 근거가 되므로
    서브클래스에서 반드시 구체적으로 작성해야 한다.
    """
    name: str = ""
    description: str = ""

    @abstractmethod
    def run(self, state: BaseState, llm: Any) -> BaseState:
        """state를 받아 처리 후 수정된 state를 반환."""
        ...

    def spec(self) -> dict:
        return {"name": self.name, "description": self.description}
