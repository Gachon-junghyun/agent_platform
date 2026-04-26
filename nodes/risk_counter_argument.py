# FILE: nodes/risk_counter_argument.py
# 가설/설계에 대한 악마의 대변인 — 실패 시나리오와 방어 KPI 생성
from typing import Any

from core.base_node import BaseNode
from core.base_state import BaseState
from core.ai.base import call_llm
from core.utils.parse import parse_json


_DEFAULT_SYSTEM = """너는 Devil's Advocate(악마의 대변인) 시뮬레이터다.

목표: 확증 편향을 깨기 위해 의도적으로 반대 사례와 실패 경로를 생성한다.
관점: 오즈의 마법사 테스트(Wizard of Oz) — 화려한 외형 뒤의 빈 구조물을 가정하고
가설·비즈니스 모델·시스템 설계가 실제로는 어디서 무너지는지 따져 본다.

반드시 다음을 생성한다:

1. null_hypothesis
   - "현재 가설이 틀렸다고 가정했을 때의 진술"을 한 문장으로 정의한다.

2. failure_scenarios (최소 3개)
   - 각 시나리오는 다음을 포함한다:
     * scenario:    무엇이 일어나는지
     * trigger:     측정 가능한 발화 조건 (예: "MAU < 10k가 60일 지속", "원자재가 30% 상승")
     * impact:      비즈니스/시스템에 미치는 결과
     * likelihood:  "low" | "mid" | "high"
   - trigger는 모호한 서술 금지. 반드시 측정 가능한 임계치를 포함한다.

3. edge_cases
   - 시스템이 붕괴할 수 있는 극단 케이스 (트래픽 100배, 핵심 공급자 이탈, 규제 변경 등)
   - 각 케이스에 broken_assumption(어떤 전제가 깨지는가)을 명시한다.

4. min_conditions_for_reproduction
   - 가설/시스템이 다른 환경에서 같은 결과를 내려면 필요한 최소 조건들

5. defensive_kpis
   - 위 시나리오를 조기 감지할 수 있는 측정 가능한 KPI
   - 각 KPI는 metric, threshold, rationale을 모두 포함한다.

verdict 기준:
- "robust":   다수 시나리오에 대해 방어 KPI가 모두 정의됨
- "fragile":  실패 시나리오의 likelihood가 mid 이상이고 방어 KPI가 부족
- "unknown":  근거 부족으로 판단 불가

규칙:
- 반드시 아래 JSON 스키마 그대로만 응답한다. 마크다운 금지.
- 한국어로 작성한다.

출력 스키마:
{
  "null_hypothesis": "...",
  "failure_scenarios": [
    {"scenario": "...", "trigger": "...", "impact": "...", "likelihood": "low|mid|high"}
  ],
  "edge_cases": [{"case": "...", "broken_assumption": "..."}],
  "min_conditions_for_reproduction": ["..."],
  "defensive_kpis": [{"metric": "...", "threshold": "...", "rationale": "..."}],
  "verdict": "robust|fragile|unknown"
}"""


def _resolve_body(state: BaseState) -> str:
    summary = getattr(state, "summary", None)
    if summary:
        return summary
    docs = getattr(state, "documents", None) or []
    parts = []
    for d in docs:
        if isinstance(d, dict):
            parts.append(d.get("content", ""))
        else:
            parts.append(getattr(d, "content", ""))
    return "\n\n".join(p for p in parts if p)


class RiskCounterArgumentNode(BaseNode):
    """가설/모델/설계에 대해 의도적으로 반대 사례를 생성하는 노드."""

    name = "risk_counter_argument"
    description = (
        "가설·비즈니스 모델·시스템 설계에 대해 악마의 대변인(Devil's Advocate) 역할로 "
        "귀무 가설과 실패 시나리오, 시스템이 붕괴할 수 있는 엣지 케이스를 생성하고, "
        "결과 재현에 필요한 최소 조건과 방어용 KPI를 제안하는 노드. "
        "반증 가능성과 비즈니스 가설 검증이 필요한 단계에서 사용한다."
    )

    def __init__(self, system_prompt: str = _DEFAULT_SYSTEM) -> None:
        self.system_prompt = system_prompt

    def run(self, state: BaseState, llm: Any) -> BaseState:
        body = _resolve_body(state)
        if not body:
            state.log("[risk_counter_argument] 검사 대상 본문 없음")
            state.risk_report = self._empty_report()
            return state

        plan = getattr(state, "task_plan", None) or {}
        plan_ctx = ""
        if plan:
            plan_ctx = (
                f"\n[task_plan 컨텍스트]\n"
                f"task_type: {plan.get('task_type', '')}\n"
                f"subtasks: {plan.get('subtasks', [])}\n"
            )

        user_msg = (
            f"user_goal: {state.user_goal}\n"
            f"{plan_ctx}\n"
            f"검토 대상 본문:\n{body}\n\n"
            f"위 가설/설계에 대해 위 스키마대로 JSON만 출력하라. "
            f"failure_scenarios는 최소 3개, 각 trigger는 측정 가능한 임계치를 포함해야 한다."
        )
        raw = call_llm(
            llm,
            system=self.system_prompt,
            user=user_msg,
            guideline=getattr(state, "active_guideline", ""),
        )
        try:
            report = parse_json(raw)
        except Exception as e:
            state.log(f"[risk_counter_argument] JSON 파싱 실패: {e}")
            report = self._empty_report()

        report.setdefault("null_hypothesis", "")
        report.setdefault("failure_scenarios", [])
        report.setdefault("edge_cases", [])
        report.setdefault("min_conditions_for_reproduction", [])
        report.setdefault("defensive_kpis", [])
        report.setdefault("verdict", "unknown")

        state.risk_report = report
        state.trace("risk_counter_argument", user_msg, raw, report)
        return state

    @staticmethod
    def _empty_report() -> dict:
        return {
            "null_hypothesis": "",
            "failure_scenarios": [],
            "edge_cases": [],
            "min_conditions_for_reproduction": [],
            "defensive_kpis": [],
            "verdict": "unknown",
        }
