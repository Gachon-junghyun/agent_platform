# FILE: nodes/planner.py
# user_goal을 분석해서 실행 계획과 노드별 가이드라인을 생성하는 노드
from typing import Any, List, Optional

from core.base_node import BaseNode
from core.base_state import BaseState
from core.ai.base import call_llm
from core.utils.parse import parse_json


_DEFAULT_SYSTEM = """너는 에이전트 실행 계획을 수립하는 Planner다.

너의 역할은 단순히 "무엇을 할지"가 아니라
"어떤 노드를 어떤 순서로, 어떤 기준으로 써야 하는지"까지 결정하는 것이다.

사용 가능한 노드 목록:
{available_nodes}

규칙:
1. user_goal을 분석해서 task_type을 결정한다.
2. 어떤 노드를 어떤 순서로 호출해야 목표가 달성되는지 subtasks에 적는다.
3. 각 노드가 이번 실행에서 어떻게 동작해야 하는지 guidelines를 직접 작성한다.
   - guidelines는 해당 노드의 system instruction에 주입된다.
   - 너무 일반적이지 않게, 이 user_goal에 맞춰 구체적으로 작성한다.
4. 반드시 아래 JSON 형식으로만 응답한다. 마크다운 금지.

출력 형식:
{{
  "task_type": "한 단어로 작업 유형 (예: summarize, qa, analyze)",
  "subtasks": ["1단계 설명", "2단계 설명", ...],
  "guidelines": {{
    "노드이름": "이 노드는 이번 실행에서 이렇게 동작해야 한다"
  }}
}}"""


class PlannerNode(BaseNode):
    """
    user_goal과 사용 가능한 노드 목록을 받아 task_plan을 생성한다.

    출력: state.task_plan = {
        "task_type": "...",
        "subtasks": [...],
        "guidelines": { node_name: guideline_text }
    }

    Orchestrator는 이 guidelines를 GuidelineStore에 주입하고
    이후 각 노드 실행 시 system instruction으로 사용한다.
    """

    name = "planner"
    description = (
        "user_goal을 분석해 실행할 노드 순서를 결정하고, "
        "각 노드가 따라야 할 가이드라인까지 LLM이 직접 작성하는 계획 수립 노드. "
        "에이전트 시작 시 항상 가장 먼저 실행되어야 한다."
    )

    def __init__(
        self,
        system_prompt: str = _DEFAULT_SYSTEM,
        available_nodes: Optional[List[dict]] = None,
    ) -> None:
        self.system_prompt = system_prompt
        self.available_nodes = available_nodes or []

    def with_nodes(self, nodes: List[dict]) -> "PlannerNode":
        """오케스트레이터가 런타임에 available_nodes를 주입할 때 사용."""
        self.available_nodes = nodes
        return self

    def run(self, state: BaseState, llm: Any) -> BaseState:
        nodes_block = "\n".join(
            f"- {n.get('name')}: {n.get('description')}" for n in self.available_nodes
        ) or "(주입된 노드 없음)"

        system = self.system_prompt.format(available_nodes=nodes_block)
        user_msg = f"user_goal: {state.user_goal}\n\n위 목표에 맞는 task_plan을 JSON으로 작성하라."

        raw = call_llm(
            llm,
            system=system,
            user=user_msg,
            guideline=getattr(state, "active_guideline", ""),
        )
        try:
            plan = parse_json(raw)
        except Exception as e:
            state.log(f"[planner] JSON 파싱 실패: {e} → 빈 plan 반환")
            plan = {"task_type": "unknown", "subtasks": [], "guidelines": {}}

        plan.setdefault("task_type", "unknown")
        plan.setdefault("subtasks", [])
        plan.setdefault("guidelines", {})
        state.task_plan = plan
        state.trace("planner", user_msg, raw, plan)
        return state
