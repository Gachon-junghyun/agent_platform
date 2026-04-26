# PLATFORM.md — agent_platform 레이어 헌법

> 이 문서는 플랫폼의 핵심 법칙이다. 새로 코드를 추가할 때 이 문서를 위반하면 그 코드는 잘못 짠 것이다.

사용법

python -m agents.example.run --goal "이 문서들을 참고해서 매력있게 유머를 가질 수 있는 방법을 알려줘, 항목을 빠짐없이 다뤘는지 검증해줘"
---

## 1. 개념 정의

| 레이어 | 역할 | 핵심 규칙 |
|--------|------|-----------|
| `core/` | 추상 기반 클래스. `BaseNode`, `BaseTool`, `BaseState`, `Document`, AI 클라이언트, 파싱·로딩 유틸 | 외부 import 없음. 절대 수정하지 않는다 |
| `nodes/` | LLM을 호출하는 재사용 가능한 처리 단계 | `core/`만 참조. 노드끼리 참조 금지 |
| `tools/` | 순수 기능 단위. 기본적으로 LLM 직접 호출 안 함 | `core/`만 참조. 툴끼리 참조 금지 |
| `embedding/` | 노드·툴 자동 발견 + 영속 임베딩 인덱스 | `core/`, `nodes/`, `tools/` 참조 가능 |
| `orchestrator/` | ReAct 루프 실행 엔진 | `core/`, `tools/`, `embedding/` 참조 가능 |
| `agents/` | 프롬프트 + 파이프라인만. 로직 없음 | 위 모두 참조 가능. 에이전트끼리 참조 금지 |

---

## 2. 의존성 다이어그램

```
         core/
        ↗     ↖
   nodes/     tools/
        ↖     ↗
        embedding/
             ↑
        orchestrator/
             ↑
          agents/
```

허용:
```
core/        → 아무것도 import 안 함
nodes/       → core/
tools/       → core/
embedding/   → core/, nodes/, tools/
orchestrator/ → core/, tools/, embedding/
agents/      → 모두 가능
```

금지:
```
nodes/끼리   import 금지
tools/끼리   import 금지
agents/끼리  import 금지
core/        → nodes/, tools/, embedding/, agents/ 금지
nodes/       → tools/ 금지 (툴이 필요하면 agent에서 주입)
```

---

## 3. 임베딩 인덱스 사용법

노드·툴의 description은 코드가 변하지 않는 한 불변이다. 따라서 매 실행마다
임베딩을 재계산할 필요 없이 한 번 빌드해 디스크에 저장한다.

### 최초 1회 또는 nodes/tools/ 변경 후

```bash
python -m embedding.indexer
```

### 에이전트에서 사용

```python
from embedding.registry import EmbeddingRegistry

registry = EmbeddingRegistry.load()        # 캐시 자동 로드
results = registry.search("문서를 요약하는 노드")
node = registry.get("summarizer")
```

`EmbeddingRegistry.load()` 는 캐시(`embedding/.cache/index.json`)가 없거나
소스 파일의 mtime이 바뀌었으면 자동으로 `build_index()` 를 호출한다.
강제 재빌드는 `EmbeddingRegistry.load(force_rebuild=True)`.

---

## 4. 새 노드 추가하는 법

1. `nodes/my_node.py` 에 `BaseNode` 상속 클래스를 작성한다.
2. `name`, `description` 을 명확하게 작성한다 (임베딩 검색에 직접 사용된다).
3. `python -m embedding.indexer` 로 인덱스를 재빌드한다.
4. 끝. 에이전트 코드를 수정할 필요 없다.

```python
# FILE: nodes/my_node.py
from core.base_node import BaseNode
from core.base_state import BaseState
from core.ai.base import call_llm

DEFAULT_PROMPT = "..."

class MyNode(BaseNode):
    name = "my_node"
    description = "이 설명이 임베딩 검색에 그대로 쓰인다. 구체적으로 작성한다."

    def __init__(self, system_prompt: str = DEFAULT_PROMPT):
        self.system_prompt = system_prompt

    def run(self, state: BaseState, llm) -> BaseState:
        raw = call_llm(llm, self.system_prompt, state.user_goal)
        state.my_result = raw
        return state
```

---

## 5. 툴이 필요한 노드 (의존성 주입)

노드는 `tools/` 를 직접 import 하지 않는다.
필요한 툴은 생성자에서 주입받고, 에이전트에서 연결한다.

```python
# nodes/rag_node.py
class RAGNode(BaseNode):
    def __init__(self, embedding_tool=None):
        self.embedding_tool = embedding_tool

# agents/my_agent/run.py
from tools.embedding_tool import EmbeddingTool
from nodes.rag_node import RAGNode

instance = RAGNode(embedding_tool=EmbeddingTool())
registry.override("rag_node", instance)   # 인덱스의 디폴트 인스턴스를 교체
```

---

## 6. OrchestratorHarness 사용법

LLM이 Planner의 결과를 보고 다음 노드를 스스로 결정한다.
사람이 정하는 것은 `constraints` (하드룰) 뿐이다.

```python
harness = OrchestratorHarness(
    llm=llm,
    registry=EmbeddingRegistry.load(),
    required_first=["planner"],   # 항상 첫 번째
    required_last=["auditor"],    # 항상 마지막
    constraints=[
        "max_steps: 12",
        "같은 노드 연속 3회 이상 호출 금지",
    ],
)
```

Planner가 실행되면 `state.task_plan.guidelines` 에 LLM이 나머지 노드의
동작 방침을 직접 작성한다. Orchestrator는 이 guidelines를 GuidelineStore에
흡수한 뒤 ReAct 루프를 돌리며 다음 노드를 선택한다.

`required_first`, `required_last` 의 노드는 ReAct 루프의 후보에서 제외되어
중복 호출되지 않는다.

---

## 7. 노드 description 잘 쓰는 법

description은 임베딩 검색의 유일한 근거다. 잘못 쓰면 Orchestrator가 노드를 못 찾는다.

**나쁜 예:**
```python
description = "summarizer node"  # 너무 짧다
```

**좋은 예:**
```python
description = (
    "문서 리스트를 읽고 user_goal 기준으로 핵심 내용을 요약문으로 생성한다. "
    "checklist 항목이 있으면 항목별 커버리지를 포함한다."
)
```

규칙:
- 이 노드가 무엇을 받아서 무엇을 만드는지 명시
- 언제 써야 하는지 힌트 포함
- 최소 1문장, 권장 2~3문장

---

## 8. 금지 사항

- `nodes/` 끼리 import
- `tools/` 끼리 import
- `agents/` 끼리 import
- `core/` 에서 `nodes/`, `tools/`, `embedding/`, `agents/` import
- `nodes/` 에서 `tools/` 직접 import (생성자 주입을 사용한다)
- agent 파일에 LLM 호출 로직을 직접 작성
- `initial_guidelines` 하드코딩 (Planner가 LLM으로 생성해야 한다)

---

## 9. 참조 예시 테이블

| 만들고 싶은 것 | 참조 파일 |
|---|---|
| 새 노드 추가 | `nodes/summarizer.py` |
| 새 툴 추가 | `tools/code_executor.py` |
| 에이전트 state | `agents/example/state.py` |
| Planner 프롬프트 | `agents/example/prompts.py` |
| 전체 실행 흐름 | `agents/example/run.py` |
| 임베딩 인덱스 재빌드 | `python -m embedding.indexer` |
