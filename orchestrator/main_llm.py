# FILE: orchestrator/main_llm.py
# state 요약 + 후보 노드/툴 기반 다음 액션 결정
from dataclasses import dataclass
from typing import Any, List, Optional

from core.ai.base import call_llm
from core.utils.parse import parse_json


_SYSTEM_TEMPLATE = """너는 에이전트 오케스트레이터다. 현재 상태와 사용 가능한 후보 목록을 보고 다음에 실행할 노드를 결정한다.

아래 JSON만 출력한다:
{{
  "thought": "현재 상태를 보고 다음에 뭘 해야 할지 한 줄 판단",
  "action": "실행할 노드 이름 (완료면 null)",
  "next_query": "action 실행 후 다음 스텝에서 필요한 작업을 10단어 이내로 설명 (done=true면 빈 문자열)",
  "done": true 또는 false
}}

규칙:
- action은 반드시 제공된 후보 목록의 name 중 하나여야 한다.
- done=true는 task_plan의 모든 subtask가 충족됐다고 판단될 때만 사용한다.
- next_query는 다음 스텝의 시맨틱 검색에 쓰이므로 구체적으로 작성한다.
- 마크다운 없이 JSON만 출력한다.

반드시 지켜야 할 하드룰(constraints):
{constraints}"""

_USER_TEMPLATE = """현재 상태:
{state_summary}

실행 이력:
{history}

최근 호출한 노드(연속 호출 방지용):
{recent}

사용 가능한 후보:
{tool_specs}

다음 액션을 결정해라."""


@dataclass
class ActionDecision:
    thought: str
    action: Optional[str]
    done: bool
    next_query: str = ""


class MainLLM:
    def __init__(self, llm: Any, constraints: Optional[List[str]] = None) -> None:
        self._llm = llm
        self._constraints = constraints or []

    def decide(
        self,
        state: Any,
        candidate_tools: List[Any],
        guideline_store: Any,
        history: List[str],
        recent_actions: Optional[List[str]] = None,
    ) -> ActionDecision:
        tool_specs = "\n".join(
            f"- {t.name}: {t.description}"
            f"\n  [가이드라인: {guideline_store.get(t.name) or '기본'}]"
            for t in candidate_tools
        )
        constraints_block = "\n".join(f"- {c}" for c in self._constraints) or "(없음)"
        system = _SYSTEM_TEMPLATE.format(constraints=constraints_block)
        user = _USER_TEMPLATE.format(
            state_summary=self._summarize_state(state),
            history="\n".join(history) or "(없음)",
            recent="\n".join(recent_actions or []) or "(없음)",
            tool_specs=tool_specs,
        )
        raw = call_llm(self._llm, system=system, user=user)
        return self._parse(raw)

    @staticmethod
    def _summarize_state(state: Any) -> str:
        lines = [f"목표: {getattr(state, 'user_goal', '?')}"]
        # 일반화: state의 dataclass 필드 중 truthy 값만 한 줄씩 표시
        for attr in dir(state):
            if attr.startswith("_") or attr in {"user_goal", "logs", "node_traces", "active_guideline"}:
                continue
            try:
                val = getattr(state, attr)
            except Exception:
                continue
            if callable(val):
                continue
            if val is None or val == "" or val == [] or val == {}:
                lines.append(f"  ✗ {attr} 없음")
                continue
            if isinstance(val, (str,)):
                lines.append(f"  ✓ {attr}: {len(val)}자")
            elif isinstance(val, (list, dict)):
                lines.append(f"  ✓ {attr}: {len(val)}개 항목")
            else:
                lines.append(f"  ✓ {attr}: {val}")
        return "\n".join(lines)

    @staticmethod
    def _parse(raw: str) -> ActionDecision:
        try:
            data = parse_json(raw)
            return ActionDecision(
                thought=data.get("thought", ""),
                action=data.get("action"),
                done=bool(data.get("done", False)),
                next_query=data.get("next_query", ""),
            )
        except Exception:
            return ActionDecision(thought="파싱 실패", action=None, done=True)
