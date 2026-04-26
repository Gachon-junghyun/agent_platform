# FILE: nodes/summarizer.py
# 문서 리스트를 user_goal 기준으로 요약하는 노드
from typing import Any, Optional

from core.base_node import BaseNode
from core.base_state import BaseState
from core.ai.base import call_llm


_DEFAULT_SYSTEM = """너는 전문 요약 작성자다.

규칙:
1. 입력으로 들어온 문서들을 user_goal에 부합하도록 요약한다.
2. user_goal에 직접적으로 관련된 내용을 우선한다.
3. 핵심 정보를 빠뜨리지 않으면서도 max_length 자 이내로 압축한다.
4. 마크다운 헤더, 코드블록 없이 일반 문단으로만 출력한다.
5. 한국어로 작성한다."""


class SummarizerNode(BaseNode):
    """
    state.documents 와 state.user_goal 을 입력으로 받아
    state.summary 에 요약문을 저장한다.

    툴 의존성이 필요하면 (예: RAG) embedding_tool 을 생성자에서 주입한다.
    노드는 tools/ 를 직접 import 하지 않는다.
    """

    name = "summarizer"
    description = (
        "문서 리스트를 읽고 user_goal 기준으로 핵심 내용을 한 편의 요약문으로 생성한다. "
        "긴 원문을 압축해 다음 단계가 처리하기 쉬운 형태로 만든다. "
        "RAG가 필요하면 생성자에서 embedding_tool을 주입받는다."
    )

    def __init__(
        self,
        system_prompt: str = _DEFAULT_SYSTEM,
        max_length: int = 2000,
        embedding_tool: Optional[Any] = None,
    ) -> None:
        self.system_prompt = system_prompt
        self.max_length = max_length
        self.embedding_tool = embedding_tool

    def run(self, state: BaseState, llm: Any) -> BaseState:
        docs = getattr(state, "documents", None) or []
        if not docs:
            state.log("[summarizer] documents 비어 있음 → 빈 요약 반환")
            state.summary = ""
            return state

        joined = "\n\n".join(
            f"[{getattr(d, 'filename', d.get('filename', '?') if isinstance(d, dict) else '?')}]\n"
            f"{getattr(d, 'content', d.get('content', '') if isinstance(d, dict) else '')}"
            for d in docs
        )

        user_msg = (
            f"user_goal: {state.user_goal}\n"
            f"max_length: {self.max_length}자 이내\n\n"
            f"문서:\n{joined}"
        )
        raw = call_llm(
            llm,
            system=self.system_prompt,
            user=user_msg,
            guideline=getattr(state, "active_guideline", ""),
        )
        state.summary = raw.strip()
        state.trace("summarizer", user_msg, raw, state.summary)
        return state
