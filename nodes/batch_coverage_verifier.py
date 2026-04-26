# FILE: nodes/batch_coverage_verifier.py
# 긴 컨텍스트에서 누락이 발생하는 LLM 단점을 보완하는 배치 병렬 커버리지 검증 노드
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List

from core.base_node import BaseNode
from core.base_state import BaseState
from core.ai.base import call_llm
from core.utils.parse import parse_json


_CHECKLIST_SYSTEM = """너는 검증 항목 추출기다.

user_goal과 (있다면) 기존 산출물들을 보고, 최종 결과가 갖춰야 할
검증 가능한 체크리스트 항목을 5~10개 뽑아낸다.

규칙:
- 각 항목은 "Y/N으로 답할 수 있게" 구체적이어야 한다 ("좋다" 같은 추상 금지).
- user_goal에 직접 명시된 요구사항을 우선한다.
- 반드시 아래 JSON 스키마만 출력한다. 마크다운 금지. 한국어.

출력 스키마:
{
  "checklist": ["...", "..."]
}"""


_BATCH_SYSTEM = """너는 부분 커버리지 채점기다.

주어진 batch 본문이 checklist의 각 항목을 다루고 있는지 다음 3단계로 채점한다:
- "full":     해당 batch 안에 항목이 충분히 다뤄짐
- "partial":  관련 언급은 있으나 충분치 않음
- "none":     관련 내용 없음

규칙:
- 이 batch 밖의 내용은 추측하지 않는다.
- evidence는 batch 본문에서의 짧은 발췌(없으면 빈 문자열).
- 반드시 아래 JSON 스키마만 출력한다.

출력 스키마:
{
  "scores": [
    {"item": "...", "level": "full|partial|none", "evidence": "..."}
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


def _split_batches(text: str, batch_size: int) -> List[str]:
    if not text:
        return []
    if len(text) <= batch_size:
        return [text]
    return [text[i:i + batch_size] for i in range(0, len(text), batch_size)]


class BatchCoverageVerifierNode(BaseNode):
    """긴 본문/누적 산출물을 배치로 분할해 병렬 LLM 호출로 누락을 검증한다."""

    name = "batch_coverage_verifier"
    description = (
        "긴 문서나 누적된 노드 산출물에서 누락이 있는지 검증하는 노드. "
        "user_goal과 이전 산출물에서 검증 체크리스트를 LLM으로 추출하고, "
        "본문을 batch_size 단위로 분할해 병렬 LLM 호출로 항목별 커버리지를 채점한 뒤 머지한다. "
        "긴 컨텍스트로 인한 LLM 누락(needle-in-haystack 문제)과 멀티노드 산출물의 빠진 결과를 보완할 때 사용한다."
    )

    def __init__(
        self,
        checklist_prompt: str = _CHECKLIST_SYSTEM,
        batch_prompt: str = _BATCH_SYSTEM,
        batch_size: int = 4000,
        max_workers: int = 4,
    ) -> None:
        self.checklist_prompt = checklist_prompt
        self.batch_prompt = batch_prompt
        self.batch_size = batch_size
        self.max_workers = max_workers

    def run(self, state: BaseState, llm: Any) -> BaseState:
        body = _resolve_body(state)
        body += self._extra_context(state)
        if not body:
            state.log("[batch_coverage_verifier] 검사 대상 본문 없음")
            state.coverage_report = self._empty_report()
            return state

        guideline = getattr(state, "active_guideline", "")

        # 1. 체크리스트 추출
        checklist = self._extract_checklist(state, llm, guideline)
        if not checklist:
            state.log("[batch_coverage_verifier] 체크리스트 추출 실패")
            state.coverage_report = self._empty_report()
            return state

        # 2. 본문을 배치로 분할
        batches = _split_batches(body, self.batch_size)

        # 3. 배치별 병렬 채점
        batch_results = self._score_batches_parallel(llm, checklist, batches, guideline)

        # 4. 머지
        merged = self._merge(checklist, batch_results)
        score = len(merged["fully_covered"]) / max(len(checklist), 1)
        if score >= 0.9 and not merged["missing"]:
            verdict = "complete"
        elif score >= 0.6:
            verdict = "partial"
        else:
            verdict = "major_gaps"

        report = {
            "checklist": checklist,
            "batches": batch_results,
            "merged": merged,
            "coverage_score": round(score, 3),
            "verdict": verdict,
        }
        state.coverage_report = report
        state.trace(
            "batch_coverage_verifier",
            f"checklist={checklist}, batches={len(batches)}",
            str(report),
            report,
        )
        return state

    # ── 단계별 헬퍼 ───────────────────────────────────────────────────────

    def _extra_context(self, state: BaseState) -> str:
        """이전 노드 산출물도 누락 검증 대상에 포함."""
        out = []
        for key in ("logic_report", "evidence_report", "risk_report"):
            val = getattr(state, key, None)
            if val:
                out.append(f"\n\n[{key}]\n{val}")
        return "".join(out)

    def _extract_checklist(self, state: BaseState, llm: Any, guideline: str) -> List[str]:
        msg = (
            f"user_goal: {state.user_goal}\n\n"
            f"이 목표가 충족됐다고 말하려면 무엇이 갖춰져야 하는가? "
            f"검증 가능한 체크리스트를 JSON으로 출력하라."
        )
        raw = call_llm(llm, system=self.checklist_prompt, user=msg, guideline=guideline)
        try:
            return parse_json(raw).get("checklist", []) or []
        except Exception as e:
            state.log(f"[batch_coverage_verifier] checklist 파싱 실패: {e}")
            return []

    def _score_one_batch(
        self, llm: Any, checklist: List[str], batch_text: str, idx: int, guideline: str,
    ) -> Dict[str, Any]:
        msg = (
            f"checklist: {checklist}\n\n"
            f"batch[{idx}] 본문:\n{batch_text}\n\n"
            f"각 항목을 full/partial/none으로 채점하라."
        )
        raw = call_llm(llm, system=self.batch_prompt, user=msg, guideline=guideline)
        try:
            scores = parse_json(raw).get("scores", [])
        except Exception:
            scores = []
        return {"index": idx, "char_len": len(batch_text), "scores": scores}

    def _score_batches_parallel(
        self, llm: Any, checklist: List[str], batches: List[str], guideline: str,
    ) -> List[Dict[str, Any]]:
        results: List[Dict[str, Any]] = []
        if not batches:
            return results
        workers = min(self.max_workers, len(batches))
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {
                ex.submit(self._score_one_batch, llm, checklist, b, i, guideline): i
                for i, b in enumerate(batches)
            }
            for fut in as_completed(futs):
                try:
                    results.append(fut.result())
                except Exception as e:
                    results.append({"index": futs[fut], "char_len": 0, "scores": [], "error": str(e)})
        results.sort(key=lambda r: r["index"])
        return results

    @staticmethod
    def _merge(checklist: List[str], batch_results: List[Dict[str, Any]]) -> Dict[str, Any]:
        # item별 최고 등급(full > partial > none)으로 통합
        best: Dict[str, Dict[str, str]] = {}
        rank = {"full": 2, "partial": 1, "none": 0}
        for item in checklist:
            best[item] = {"level": "none", "evidence": ""}
        for br in batch_results:
            for s in br.get("scores", []):
                item = s.get("item", "")
                if item not in best:
                    continue
                lvl = s.get("level", "none")
                if rank.get(lvl, 0) > rank.get(best[item]["level"], 0):
                    best[item] = {"level": lvl, "evidence": s.get("evidence", "")}

        fully = [k for k, v in best.items() if v["level"] == "full"]
        partial = [
            {"item": k, "evidence": v["evidence"]}
            for k, v in best.items() if v["level"] == "partial"
        ]
        missing = [k for k, v in best.items() if v["level"] == "none"]
        return {"fully_covered": fully, "partially_covered": partial, "missing": missing}

    @staticmethod
    def _empty_report() -> dict:
        return {
            "checklist": [],
            "batches": [],
            "merged": {"fully_covered": [], "partially_covered": [], "missing": []},
            "coverage_score": 0.0,
            "verdict": "major_gaps",
        }
