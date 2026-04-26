# FILE: agents/example/run.py
# 예제 에이전트 실행 진입점. 조합 + 튜닝만 담당, 로직 없음.
import argparse
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from core.ai import get_llm
from core.utils.ingest import load_documents
from embedding.registry import EmbeddingRegistry
from orchestrator.harness import OrchestratorHarness
from agents.example.state import ExampleState
from agents.example.prompts import PLANNER_SYSTEM


def main() -> None:
    parser = argparse.ArgumentParser(description="예제 에이전트 실행")
    parser.add_argument("--goal", required=True, help="user_goal")
    parser.add_argument("--model", default="gemini", help="gemini | ollama | deepseek")
    parser.add_argument("--data-dir", default="data", help="문서 입력 폴더")
    args = parser.parse_args()

    # 1. LLM과 문서 준비
    llm = get_llm(args.model)
    docs = load_documents(args.data_dir)

    # 2. 인덱스 로드 (없으면 자동 빌드)
    registry = EmbeddingRegistry.load()

    # 3. Planner 프롬프트는 agent에서 정의 → 인스턴스에 주입
    planner = registry.get("planner")
    if planner is not None and hasattr(planner, "system_prompt"):
        planner.system_prompt = PLANNER_SYSTEM

    # 4. state 준비
    state = ExampleState(user_goal=args.goal, documents=docs)

    # 5. Orchestrator 구성
    harness = OrchestratorHarness(
        llm=llm,
        registry=registry,
        required_first=["planner"],
        required_last=[],            # 예제는 auditor 없이 종료
        constraints=[
            "max_steps: 12",
            "같은 노드 연속 3회 이상 호출 금지",
        ],
        max_steps=12,
    )

    # 6. 실행
    state = harness.run(state)
    print("\n" + "=" * 60)
    print("[결과]")
    print("=" * 60)
    print(state.summary or state.final_output or "(결과 없음)")


if __name__ == "__main__":
    main()
