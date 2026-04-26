# FILE: nodes/evidence_grounding.py
# 주장이 객관적 데이터·신뢰 출처에 기반하는지 검증하는 노드
from typing import Any, List, Optional

from core.base_node import BaseNode
from core.base_state import BaseState
from core.ai.base import call_llm
from core.utils.parse import parse_json


_FACT_EXTRACT_SYSTEM = """너는 사실 단서 추출기다.

입력 텍스트에서 검증 가능한 주장 단위를 뽑아낸다.
각 단서는 다음 카테고리 중 하나로 분류한다:
- "number":  통계, 수치, 비율, 금액, 인구 등
- "date":    날짜, 연도, 시점
- "entity":  고유명사 (인물·기업·제품·기관·법령 등)
- "quote":   특정 출처의 인용문

규칙:
- 검증 불가능한 주관적 의견은 제외한다.
- 반드시 아래 JSON 스키마 그대로만 응답한다. 마크다운 금지.
- 한국어로 작성한다.

출력 스키마:
{
  "facts": [{"claim": "...", "category": "number|date|entity|quote"}]
}"""


_VERIFY_SYSTEM = """너는 사실 검증 평가자다.

각 주장(claim)과 관련 검색 결과(snippets)를 받아 다음을 판단한다.

- match:      검색 결과가 주장을 뒷받침하면 true, 모순/근거부족이면 false
- delta_pct:  수치 주장이면 (검색치 - 주장치)/주장치 * 100. 비수치면 0.0
- weight:     검증 신뢰도 0.0~1.0 (다중 일치 출처 0.9, 단일 일치 0.7, 자체 지식만 0.4)
- source:     근거 스니펫의 짧은 식별자 또는 "self_knowledge"

규칙:
- 검색 결과가 비어 있으면 자체 지식으로만 추론하고 weight는 0.5 이하로 제한한다.
- 반드시 아래 JSON 스키마만 출력한다.

출력 스키마:
{
  "verifications": [
    {"claim": "...", "source": "...", "match": true, "delta_pct": 0.0, "weight": 0.0}
  ]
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


class EvidenceGroundingNode(BaseNode):
    """주장의 사실 단서를 추출하고 search_tool로 교차 확인해 신뢰점수를 산출한다."""

    name = "evidence_grounding"
    description = (
        "텍스트에서 날짜·통계·고유명사 같은 사실 단서를 추출한 뒤, "
        "주입된 search_tool로 교차 확인하고 출처별 가중치를 적용해 신뢰 점수를 산출하는 노드. "
        "search_tool이 없으면 LLM 자체 지식으로만 검토하고 confidence는 보수적으로 잡는다. "
        "리포트의 객관성·근거성을 평가할 때 사용한다."
    )

    def __init__(
        self,
        system_prompt: str = _FACT_EXTRACT_SYSTEM,
        search_tool: Optional[Any] = None,
        min_confidence: float = 0.6,
    ) -> None:
        self.system_prompt = system_prompt
        self.search_tool = search_tool
        self.min_confidence = min_confidence

    def run(self, state: BaseState, llm: Any) -> BaseState:
        body = _resolve_body(state)
        if not body:
            state.log("[evidence_grounding] 검사 대상 본문 없음")
            state.evidence_report = self._empty_report()
            return state

        guideline = getattr(state, "active_guideline", "")

        # 1단계: 사실 단서 추출
        extract_msg = (
            f"user_goal: {state.user_goal}\n\n"
            f"본문:\n{body}\n\n"
            f"검증 가능한 사실 단서만 추출하라."
        )
        raw_extract = call_llm(llm, system=self.system_prompt, user=extract_msg, guideline=guideline)
        try:
            facts = parse_json(raw_extract).get("facts", [])
        except Exception as e:
            state.log(f"[evidence_grounding] facts 파싱 실패: {e}")
            facts = []

        # 2단계: 검증
        verifications = self._verify(llm, facts, guideline)

        # 신뢰 점수 계산
        weight_sum = sum(v.get("weight", 0.0) for v in verifications)
        match_weight = sum(v.get("weight", 0.0) for v in verifications if v.get("match"))
        confidence = (match_weight / weight_sum) if weight_sum > 0 else 0.0

        low_conf = [
            v["claim"] for v in verifications
            if v.get("weight", 0.0) < self.min_confidence or not v.get("match")
        ]

        if confidence >= 0.8 and not low_conf:
            verdict = "well_grounded"
        elif confidence >= 0.5:
            verdict = "partially_grounded"
        else:
            verdict = "weak_evidence"

        report = {
            "facts": facts,
            "verifications": verifications,
            "low_confidence_items": low_conf,
            "confidence_score": round(confidence, 3),
            "verdict": verdict,
        }
        state.evidence_report = report
        state.trace("evidence_grounding", extract_msg, raw_extract, report)
        return state

    def _verify(self, llm: Any, facts: List[dict], guideline: str) -> List[dict]:
        if not facts:
            return []
        # 검색 스니펫 수집
        bundles = []
        for f in facts:
            claim = f.get("claim", "")
            snippets = self._search(claim)
            bundles.append({"claim": claim, "category": f.get("category", ""), "snippets": snippets})

        verify_msg = (
            f"검증 대상:\n{bundles}\n\n"
            f"각 claim에 대해 verifications 배열을 채워라."
        )
        raw = call_llm(llm, system=_VERIFY_SYSTEM, user=verify_msg, guideline=guideline)
        try:
            parsed = parse_json(raw).get("verifications", [])
        except Exception:
            parsed = []

        # search_tool 없을 때 weight 상한 적용
        if self.search_tool is None:
            for v in parsed:
                v["weight"] = min(float(v.get("weight", 0.0)), 0.5)
        return parsed

    def _search(self, query: str) -> List[dict]:
        if self.search_tool is None or not query:
            return []
        try:
            res = self.search_tool.run(query)
            return res or []
        except Exception:
            return []

    @staticmethod
    def _empty_report() -> dict:
        return {
            "facts": [],
            "verifications": [],
            "low_confidence_items": [],
            "confidence_score": 0.0,
            "verdict": "weak_evidence",
        }
