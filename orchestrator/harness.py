# FILE: orchestrator/harness.py
# EmbeddingRegistry 기반 ReAct 루프 실행 엔진
import re
from typing import Any, Callable, List, Optional, Tuple

from core.base_node import BaseNode
from core.base_tool import AgentTool, BaseTool
from embedding.registry import EmbeddingRegistry
from orchestrator.guideline_store import GuidelineStore
from orchestrator.guideline_refiner import GuidelineRefiner
from orchestrator.main_llm import MainLLM


class OrchestratorHarness:
    """
    노드/툴 시맨틱 검색 기반 ReAct 루프.

    실행 흐름:
      1) required_first 의 노드/툴을 순서대로 실행.
         첫 번째가 Planner 같은 계획 노드면 state.task_plan.guidelines 로
         GuidelineStore가 자동 초기화된다.
      2) ReAct 루프: MainLLM이 다음 노드를 선택 → 실행 → 다음 쿼리 갱신.
         constraints(하드룰)는 system 프롬프트에 그대로 전달된다.
      3) required_last 의 노드/툴을 순서대로 실행.

    Args:
        llm:             메인 오케스트레이터 LLM
        registry:        EmbeddingRegistry (노드+툴 시맨틱 검색)
        required_first:  항상 가장 먼저 실행할 name 목록 (예: ["planner"])
        required_last:   항상 마지막에 실행할 name 목록 (예: ["auditor"])
        constraints:     사람이 정의하는 하드룰 문자열 목록.
                         MainLLM 시스템 프롬프트에 주입된다.
        node_llm:        노드/툴 내부에서 사용할 LLM (None이면 llm 재사용)
        refiner_llm:     가이드라인 개선 LLM (None이면 llm 재사용)
        judge_fn:        (name, state) -> ("pass"|"fail", reason). None이면 항상 pass.
        search_top_k:    registry 검색 시 반환할 후보 수
        max_steps:       ReAct 루프 최대 횟수
        max_retries:     실행당 최대 재시도 횟수
    """

    def __init__(
        self,
        llm: Any,
        registry: EmbeddingRegistry,
        required_first: Optional[List[str]] = None,
        required_last: Optional[List[str]] = None,
        constraints: Optional[List[str]] = None,
        node_llm: Any = None,
        refiner_llm: Any = None,
        judge_fn: Optional[Callable[[str, Any], Tuple[str, str]]] = None,
        search_top_k: int = 4,
        max_steps: int = 12,
        max_retries: int = 2,
    ) -> None:
        self._registry = registry
        self._required_first = list(required_first or [])
        self._required_last = list(required_last or [])
        self._constraints = list(constraints or [])
        self._main = MainLLM(llm, constraints=self._constraints)
        self._node_llm = node_llm or llm
        self._refiner = GuidelineRefiner(refiner_llm or llm)
        self._store = GuidelineStore({})
        self._judge_fn = judge_fn
        self._top_k = search_top_k
        self._max_steps = self._read_max_steps_from_constraints(max_steps)
        self._max_retries = max_retries

    # ── 메인 진입점 ───────────────────────────────────────────────────────

    def run(self, state: Any) -> Any:
        history: List[str] = []

        print(f"\n{'='*60}")
        print(f"[Orchestrator] 목표: {state.user_goal}")
        print(f"[Orchestrator] required_first: {self._required_first}")
        print(f"[Orchestrator] required_last:  {self._required_last}")
        print(f"[Orchestrator] constraints:    {self._constraints}")
        print(f"[Orchestrator] 등록 entry:     {[s['name'] for s in self._registry.specs()]}")
        print(f"{'='*60}\n")

        # 1. required_first 실행 (Planner 등)
        for name in self._required_first:
            self._inject_planner_context(name)
            state = self._run_one(name, state, history, label="required_first")
            self._absorb_planner_guidelines(name, state)

        # 2. ReAct 루프
        next_query = "다음 단계 결정"
        recent_actions: List[str] = []
        loop_done = False
        for step in range(1, self._max_steps + 1):
            candidates = self._registry.search(next_query, top_k=self._top_k)
            candidates = [
                c for c in candidates
                if c.name not in self._required_last
                and c.name not in self._required_first
            ]
            cand_names = [c.name for c in candidates]
            print(f"  [Step {step}] 검색 쿼리: '{next_query}' → 후보: {cand_names}")

            if not candidates:
                print(f"  [Step {step}] 후보 없음 → ReAct 종료")
                break

            decision = self._main.decide(state, candidates, self._store, history, recent_actions)
            print(f"  [Step {step}] thought: {decision.thought}")

            if decision.done or decision.action is None:
                loop_done = True
                print(f"\n[Orchestrator] ReAct 루프 종료 ({step}스텝)\n")
                break

            target = self._registry.get(decision.action)
            if target is None:
                state.log(f"[Orchestrator] 알 수 없는 action: {decision.action}")
                break

            if self._violates_repeat_rule(decision.action, recent_actions):
                state.log(f"[Orchestrator] '{decision.action}' 연속 호출 한도 초과 → 종료")
                break

            state = self._run_one(decision.action, state, history, label=f"step{step}")
            recent_actions.append(decision.action)
            recent_actions = recent_actions[-5:]
            next_query = decision.next_query or ""

        if not loop_done:
            print(f"\n[Orchestrator] max_steps({self._max_steps}) 도달\n")

        # 3. required_last 실행 (Auditor 등)
        for name in self._required_last:
            state = self._run_one(name, state, history, label="required_last")

        return state

    # ── 1회 실행 ──────────────────────────────────────────────────────────

    def _run_one(self, name: str, state: Any, history: List[str], label: str) -> Any:
        target = self._registry.get(name)
        if target is None:
            state.log(f"[Orchestrator/{label}] 미등록: {name}")
            return state
        state = self._run_with_retry(target, state, name)
        history.append(f"[{label}] {name} 실행 완료")
        return state

    def _run_with_retry(self, target: Any, state: Any, name: str) -> Any:
        for attempt in range(self._max_retries + 1):
            guideline = self._store.get(name)
            new_state = self._invoke(target, state, guideline)

            if self._judge_fn is None:
                return new_state

            verdict, reason = self._judge_fn(name, new_state)
            if verdict == "pass":
                return new_state

            print(f"  [Judge] {name} FAIL (시도 {attempt + 1}) — {reason}")
            if attempt < self._max_retries:
                new_gl = self._refiner.refine(
                    name, guideline,
                    tool_output=str(reason),
                    fail_reason=reason,
                )
                self._store.update(name, new_gl)
                print(f"  [Refiner] {name} 가이드라인 업데이트")
            state = new_state

        return state

    def _invoke(self, target: Any, state: Any, guideline: str) -> Any:
        """BaseNode 와 AgentTool 둘 다 지원. 일반 BaseTool은 직접 실행하지 않는다."""
        if isinstance(target, AgentTool):
            return target.run(state, self._node_llm, guideline)
        if isinstance(target, BaseNode):
            prev = getattr(state, "active_guideline", "")
            state.active_guideline = guideline
            try:
                return target.run(state, self._node_llm)
            finally:
                state.active_guideline = prev
        if isinstance(target, BaseTool):
            state.log(
                f"[Orchestrator] '{getattr(target, 'name', '?')}'는 일반 BaseTool — "
                "Orchestrator가 직접 실행하지 않습니다. 노드 안에서 호출하세요."
            )
            return state
        state.log(f"[Orchestrator] 알 수 없는 target 타입: {type(target).__name__}")
        return state

    # ── Planner 통합 ──────────────────────────────────────────────────────

    def _inject_planner_context(self, name: str) -> None:
        """required_first 안의 PlannerNode에 사용 가능한 노드 목록을 주입."""
        target = self._registry.get(name)
        if target is None:
            return
        if hasattr(target, "with_nodes") and callable(getattr(target, "with_nodes")):
            specs = [
                s for s in self._registry.specs()
                if s["name"] != name and s["name"] not in self._required_first
            ]
            target.with_nodes(specs)

    def _absorb_planner_guidelines(self, name: str, state: Any) -> None:
        """Planner가 state.task_plan.guidelines 에 작성한 내용을 GuidelineStore에 흡수."""
        plan = getattr(state, "task_plan", None)
        if not plan or not isinstance(plan, dict):
            return
        guidelines = plan.get("guidelines") or {}
        for node_name, gl in guidelines.items():
            if not isinstance(gl, str) or not gl.strip():
                continue
            self._store.update(node_name, gl.strip())
        if guidelines:
            print(f"  [Orchestrator] Planner 가이드라인 흡수: {list(guidelines.keys())}")

    # ── constraints 안전망 ────────────────────────────────────────────────

    def _read_max_steps_from_constraints(self, default: int) -> int:
        for c in self._constraints:
            m = re.search(r"max_steps\s*[:=]\s*(\d+)", c)
            if m:
                return int(m.group(1))
        return default

    def _violates_repeat_rule(self, action: str, recent: List[str]) -> bool:
        for c in self._constraints:
            m = re.search(r"연속\s*(\d+)\s*회", c)
            if m:
                n = int(m.group(1))
                if n <= 1:
                    continue
                tail = recent[-(n - 1):]
                if len(tail) >= n - 1 and all(a == action for a in tail):
                    return True
        return False
