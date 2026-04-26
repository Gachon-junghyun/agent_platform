# FILE: nodes/logical_consistency.py
# 텍스트의 내부 논리 일관성을 검사하는 노드
from typing import Any

from core.base_node import BaseNode
from core.base_state import BaseState
from core.ai.base import call_llm
from core.utils.parse import parse_json


_DEFAULT_SYSTEM = """너는 논리적 타당성 스캐너다.

입력 텍스트의 내부 논리가 충돌 없이 성립하는지 다음 4가지 관점에서 검사한다.

1. P→Q 분해
   - 텍스트의 주요 주장을 전제(P)와 결론(Q)으로 분해한다.
   - 각 쌍을 "deductive"(연역) 또는 "inductive"(귀납)로 표시한다.

2. 논리적 오류
   - 후건 긍정, 성급한 일반화, 인신공격, 허수아비 공격 등 흔한 오류를 찾는다.
   - 발견하면 원문 발췌(quote)와 설명(explanation)을 함께 제공한다.

3. 모순
   - 텍스트 내에서 서로 충돌하는 두 진술을 짝지어 보고한다.

4. 숨겨진 전제(hidden assumptions)
   - 명시되지 않았으나 결론이 성립하려면 반드시 참이어야 하는 가정을 뽑아낸다.

verdict 기준:
- "consistent":          오류·모순·위험한 숨겨진 전제 모두 없음
- "partially_consistent": 일부 약점은 있으나 핵심 논리는 유지
- "inconsistent":        명백한 오류 또는 모순이 존재

규칙:
- 반드시 아래 JSON 스키마 그대로만 응답한다. 마크다운 금지.
- 한국어로 작성한다. 발견한 항목이 없으면 빈 리스트를 반환한다.

출력 스키마:
{
  "p_q_pairs": [{"premise": "...", "conclusion": "...", "type": "deductive|inductive"}],
  "fallacies": [{"type": "...", "quote": "...", "explanation": "..."}],
  "contradictions": [{"statement_a": "...", "statement_b": "...", "reason": "..."}],
  "hidden_assumptions": ["...", "..."],
  "verdict": "consistent|partially_consistent|inconsistent"
}"""


def _resolve_body(state: BaseState) -> str:
    """검사 대상 본문 추출. summary 우선, 없으면 documents join."""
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


class LogicalConsistencyCheckerNode(BaseNode):
    """텍스트의 P→Q, 논리 오류, 모순, 숨겨진 전제를 검사한다."""

    name = "logical_consistency_checker"
    description = (
        "텍스트의 주장에서 전제(P)와 결론(Q)을 추출해 P→Q 형식으로 분해하고, "
        "후건 긍정·성급한 일반화·인신공격 등 흔한 논리적 오류, 텍스트 내 모순, "
        "명시되지 않은 숨겨진 전제(hidden assumptions)를 식별하는 노드. "
        "주장·설계서·리포트의 내부 논리를 검사할 때 사용한다."
    )

    def __init__(self, system_prompt: str = _DEFAULT_SYSTEM) -> None:
        self.system_prompt = system_prompt

    def run(self, state: BaseState, llm: Any) -> BaseState:
        body = _resolve_body(state)
        if not body:
            state.log("[logical_consistency] 검사 대상 본문 없음")
            state.logic_report = self._empty_report()
            return state

        user_msg = (
            f"user_goal: {state.user_goal}\n\n"
            f"검사 대상 본문:\n{body}\n\n"
            f"위 본문에 대해 위 스키마대로 JSON만 출력하라."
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
            state.log(f"[logical_consistency] JSON 파싱 실패: {e}")
            report = self._empty_report()

        report.setdefault("p_q_pairs", [])
        report.setdefault("fallacies", [])
        report.setdefault("contradictions", [])
        report.setdefault("hidden_assumptions", [])
        report.setdefault("verdict", "partially_consistent")

        state.logic_report = report
        state.trace("logical_consistency_checker", user_msg, raw, report)
        return state

    @staticmethod
    def _empty_report() -> dict:
        return {
            "p_q_pairs": [],
            "fallacies": [],
            "contradictions": [],
            "hidden_assumptions": [],
            "verdict": "partially_consistent",
        }
