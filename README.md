# agent_platform

A layered Python framework where an LLM picks the next processing node from a semantic index of auto-discovered nodes and tools, under human-defined hard rules.

## 한 줄 소개

처리 단계(노드)를 파일 하나로 추가하면 자동으로 색인되고, 어떤 단계를 어떤 순서로 실행할지는 LLM이 ReAct 루프에서 고르는 범용 에이전트 실행 플랫폼이다.

## 무엇을 왜 만들었나

LLM 에이전트를 만들 때마다 "요약", "논리 검사", "누락 검증" 같은 단계를 새로 엮고, 단계 사이의 호출 순서를 코드에 박아 넣게 된다. 이 저장소는 그 부분을 분리한다. 재사용할 단계는 `nodes/`와 `tools/`에 파일 하나로 두고, 에이전트(`agents/`)는 프롬프트와 조립 코드만 갖는다. 실행 순서는 사람이 정하지 않는다. 사람이 정하는 것은 "최대 12스텝", "같은 노드 연속 3회 이상 호출 금지" 같은 하드룰(`constraints`)뿐이고, 나머지는 Planner 노드가 쓴 계획과 오케스트레이터 LLM의 판단에 맡긴다(`PLATFORM.md` 6절의 설계 의도).

저장소에는 이 구조를 시험하기 위한 예제 에이전트 하나(`agents/example`)가 들어 있다. `data/`의 문서를 읽고 사용자 목표에 맞게 요약한 뒤, 목표가 요구하는 항목을 빠뜨리지 않았는지 검증하는 흐름이다. 실제 LLM을 붙인 실행은 아직 검증하지 못했고, 이 문서의 동작 설명은 코드 읽기와 가짜 LLM을 붙인 오프라인 실행에 근거한다.

## 핵심 구조

레이어는 아래 방향으로만 import 할 수 있다. 규칙의 원문은 `PLATFORM.md` 2절이다. 같은 계층 안에서 서로 import 하는 것(`nodes`끼리, `tools`끼리, `agents`끼리)도 금지다.

```mermaid
flowchart BT
    core["core/ (BaseNode, BaseTool, BaseState, call_llm, parse_json)"]
    nodes["nodes/ (PlannerNode, SummarizerNode, ...)"]
    tools["tools/ (CodeExecutorTool, make_python_tool, ...)"]
    embedding["embedding/ (indexer.discover, EmbeddingRegistry)"]
    orchestrator["orchestrator/ (OrchestratorHarness, MainLLM)"]
    agents["agents/example/run.py"]
    nodes --> core
    tools --> core
    embedding --> core
    embedding -.->|"discover()가 동적 import"| nodes
    embedding -.->|"discover()가 동적 import"| tools
    orchestrator --> core
    orchestrator --> embedding
    agents --> orchestrator
    agents --> embedding
    agents --> core
```

예제 에이전트를 실행했을 때의 호출 흐름은 다음과 같다.

```mermaid
flowchart TD
    run["agents/example/run.py main()"] --> getllm["core.ai.get_llm"]
    run --> load["core.utils.ingest.load_documents"]
    run --> reg["EmbeddingRegistry.load()"]
    reg --> ensure["indexer.ensure_loaded (캐시 비교 후 build_index)"]
    run --> harness["OrchestratorHarness.run"]
    harness --> planner["required_first: PlannerNode.run"]
    planner --> absorb["_absorb_planner_guidelines"]
    absorb --> store["GuidelineStore.update"]
    harness --> search["EmbeddingRegistry.search (top_k=4)"]
    search --> decide["MainLLM.decide"]
    decide --> runone["_run_one"]
    runone --> retry["_run_with_retry"]
    retry --> invoke["_invoke (BaseNode 또는 AgentTool)"]
    retry --> judge["judge_fn (선택)"]
    judge -->|"fail"| refine["GuidelineRefiner.refine"]
    refine --> store
    runone --> search
```

## 주요 기능

노드는 `core/base_node.py`의 `BaseNode`를 상속하고 `name`과 `description`을 갖는다. `description`이 임베딩 검색의 유일한 근거이므로, `PLATFORM.md` 7절은 입력과 출력, 사용 시점을 적도록 요구한다. 현재 들어 있는 노드는 여섯 개다.

- `planner`: 사용자 목표에서 작업 유형, 하위 작업, 노드별 가이드라인을 JSON으로 만든다. 오케스트레이터가 사용 가능한 노드 목록을 `with_nodes`로 주입한다.
- `summarizer`: 문서를 목표 기준으로 요약한다.
- `logical_consistency_checker`: 전제와 결론 분해, 논리 오류, 모순, 숨은 전제를 찾는다.
- `evidence_grounding`: 날짜, 수치, 고유명사 같은 사실 단서를 뽑아 주입된 `search_tool`로 교차 확인하고 신뢰 점수를 낸다. `search_tool`이 없으면 가중치 상한을 0.5로 둔다.
- `risk_counter_argument`: 귀무 가설, 실패 시나리오, 방어용 지표를 만든다.
- `batch_coverage_verifier`: 목표에서 검증 체크리스트를 뽑고, 본문을 4000자 단위로 쪼개 `ThreadPoolExecutor`로 병렬 채점한 뒤 항목별 최고 등급(full, partial, none)으로 합친다.

오케스트레이터(`orchestrator/harness.py`)는 다음을 한다.

- `required_first`와 `required_last`로 지정한 노드를 항상 앞과 뒤에서 실행하고, ReAct 후보에서는 뺀다.
- `constraints` 문자열을 오케스트레이터 LLM 프롬프트에 그대로 전달하는 동시에, `max_steps: N`과 "연속 N회" 표현은 정규식으로 읽어 코드에서도 강제한다(`_read_max_steps_from_constraints`, `_violates_repeat_rule`).
- Planner가 쓴 가이드라인을 `GuidelineStore`에 넣고, 노드를 실행할 때 `state.active_guideline`으로 주입하여 `call_llm`이 system 프롬프트 끝에 붙이게 한다.
- `judge_fn`을 넘기면 실패 판정 시 `GuidelineRefiner`가 가이드라인을 고쳐 쓰고 같은 노드를 최대 `max_retries`회 다시 실행한다.

그 밖의 부품은 다음과 같다.

- `core/ai`: Gemini, DeepSeek(OpenAI 호환), Ollama 클라이언트와 `get_llm` 팩토리, 세 클라이언트를 같은 모양으로 부르는 `call_llm`.
- `core/utils/parse.py`: LLM 응답에서 중괄호 균형으로 JSON 객체를 잘라 내고, 문자열 안의 잘못된 백슬래시 이스케이프를 고쳐 다시 파싱하는 `parse_json`.
- `core/utils/ingest.py`: `.txt`, `.md`, `.pdf` 문서 로더. PDF는 `pdfplumber`가 없으면 건너뛴다.
- `embedding`: `nodes/`와 `tools/`를 스캔해 `BaseNode`와 `BaseTool`의 구체 서브클래스를 찾고(`discover`), description 임베딩을 `embedding/.cache/index.json`에 저장한다. 임베딩 키나 모델이 없으면 단어 겹침(자카드) 점수로 폴백한다.
- `tools/factory.py`: 함수 하나를 LLM 도구(`make_llm_tool`, `@llm_tool`) 또는 LLM을 쓰지 않는 결정적 Python 도구(`make_python_tool`, `@python_tool`)로 감싸는 팩토리.
- `tools/code_executor.py`: LLM이 만든 코드를 제한된 builtins로 `exec` 하는 `CodeExecutorTool`.

## 실행 방법

요구 사항은 Python 3.10 이상이다(`pyproject.toml`). 아래에서 "(검증 안 함)"이 붙은 명령은 이 문서를 쓰는 동안 실행하지 않았다.

```bash
git clone <저장소 주소>
cd agent_platform

# 의존성 설치 (검증 안 함)
pip install -e .
pip install -e ".[ollama]"   # Ollama 로컬 모델을 쓸 때 (검증 안 함)
pip install -e ".[pdf]"      # PDF 문서를 읽을 때 (검증 안 함)

# 사용할 모델에 맞는 키를 .env 또는 환경변수로 설정 (검증 안 함)
#   GEMINI_API_KEY (또는 GOOGLE_API_KEY), DEEPSEEK_API_KEY
#   Ollama는 키 없이 기본 주소 http://localhost:11434 를 쓴다.

# 노드나 툴을 추가하거나 바꾼 뒤 임베딩 색인 재빌드 (검증 안 함)
python -m embedding.indexer

# 예제 에이전트 실행 (검증 안 함)
python -m agents.example.run --goal "이 문서들을 참고해서 매력있게 유머를 가질 수 있는 방법을 알려줘, 항목을 빠짐없이 다뤘는지 검증해줘" --model gemini

# 옵션 확인 (검증함: 도움말만 출력하고 종료)
python -m agents.example.run --help
```

`--model`은 `gemini`, `ollama`, `deepseek` 중 하나이고, `--data-dir`의 기본값은 현재 디렉터리 기준 `data`이다. `EmbeddingRegistry.load()`는 캐시가 없거나 노드와 툴 목록 또는 소스 수정 시각이 바뀌었으면 스스로 색인을 다시 만들기 때문에, `python -m embedding.indexer`를 따로 실행하지 않아도 첫 실행에서 색인이 만들어진다(코드 확인, 실행 검증 안 함).

새 노드를 추가하는 절차는 `PLATFORM.md` 4절에 있다. `nodes/`에 `BaseNode` 서브클래스를 만들고 `name`과 `description`을 쓴 다음 색인을 다시 만들면, 에이전트 코드를 고치지 않아도 검색 후보에 오른다.

## 폴더 구조

```text
agent_platform/
  PLATFORM.md          레이어 규칙, 인덱스 사용법, 노드 추가 절차
  fix_plz.md           개선 메모
  pyproject.toml       패키지 정의와 의존성
  core/                BaseNode, BaseTool(AgentTool 포함), BaseState, Document
    ai/                Gemini, DeepSeek, Ollama 클라이언트, get_llm, call_llm
    utils/             parse_json, 문서 로더(ingest)
  nodes/               planner, summarizer, logical_consistency, evidence_grounding,
                       risk_counter_argument, batch_coverage_verifier
  tools/               code_executor, python_runner, factory, registry
  embedding/           indexer(발견과 임베딩), store(디스크 캐시), registry(검색)
  orchestrator/        harness, main_llm, guideline_store, guideline_refiner
  agents/example/      run.py, state.py, prompts.py
  data/                예제 에이전트가 읽는 입력 텍스트 3개
```

## 배운 점과 한계

커밋이 하나뿐이라 시행착오를 이력으로 보일 수는 없다. 아래 내용은 `PLATFORM.md`, `fix_plz.md`, 코드 주석, 코드끼리 어긋나는 지점에서 읽어 낸 것이다. 가짜 LLM을 붙인 오프라인 실행이나 스크립트로 확인한 것은 그렇게 표시했고, 나머지는 코드 읽기에 의한 추정이다. 성능이나 정확도를 잰 수치는 없다.

### 설계에서 배운 점

#### 레이어 규칙과 중복 코드

`PLATFORM.md`는 노드끼리, 툴끼리 import 하는 것을 금지하고 `core/`는 수정하지 않는다고 못박는다. 의도는 새 노드를 넣어도 다른 코드가 흔들리지 않게 하는 것이었다. 그 대가로 본문을 꺼내는 `_resolve_body`가 네 노드에 똑같이 들어 있고, 코사인 유사도와 키워드 점수, 임베딩 모델 후보 목록은 `embedding/indexer.py`, `embedding/registry.py`, `tools/registry.py`에 나뉘어 있다. 공유 코드가 갈 곳이 닫힌 `core/`뿐이기 때문이다. `core/ai/base.py`의 `@core-candidate` 주석은 core로 올릴 후보를 태그로 남기는 임시 장치로 읽힌다. 규칙 준수 여부를 `ast`로 훑어 보니(오프라인) 위반은 `tools/factory.py`가 `tools.python_runner`를 import 하는 한 곳이었다. 이를 강제하는 린트나 테스트는 없으므로, 다음에는 이 스캔을 테스트로 옮겨 규칙이 문서에만 머물지 않게 해야 한다.

#### 임베딩 캐시와 무효화

`tools/registry.py`의 `ToolRegistry`는 `register`를 부를 때마다 description을 API로 임베딩한다. `PLATFORM.md` 3절은 description이 코드가 바뀌지 않는 한 불변이니 매 실행 다시 계산할 필요가 없다고 적고, `EmbeddingRegistry`가 디스크 캐시를 읽는 구조는 그 이유로 채택된 것으로 읽힌다. 지금 `ToolRegistry`는 어디서도 import 되지 않는다. 캐시 무효화는 `indexer.ensure_loaded`가 노드와 툴 목록, 소스 수정 시각(1초 초과 차이)을 비교하는 방식이고, `embedding/store.py`의 `is_stale`은 쓰이지 않는다. 수정 시각 비교는 내용이 같은 파일 복사나 git 체크아웃에도 재빌드를 일으킬 수 있다(재현 안 함). description 해시로 바꾸고 죽은 코드를 지우는 것이 남은 일이다.

#### 하드룰과 오케스트레이터

사람이 정하는 것을 하드룰로 줄이려고 `PLATFORM.md` 8절은 초기 가이드라인의 하드코딩을 금지하고 Planner가 LLM으로 쓰게 했다. 하드룰은 프롬프트로 알릴 뿐 아니라 `harness.py`가 정규식으로 다시 강제한다. 문장만으로는 LLM이 어길 수 있기 때문으로 읽힌다. 그런데 `MainLLM._parse`는 JSON 파싱에 실패하면 `done=True`를 돌려준다. 가짜 LLM 오프라인 실행에서 세 번째 스텝에 JSON이 아닌 응답을 주자 "파싱 실패"라는 thought와 함께 루프가 재시도 없이 끝났다. 다른 노드는 파싱 실패 시 빈 보고서와 로그를 남기는데 오케스트레이터만 다르다. 실제 모델에서는 검증 단계 전에 멈출 수 있으므로 재시도나 명시적 실패 상태가 필요하다.

#### 누락 검증

`batch_coverage_verifier`의 description은 긴 컨텍스트의 누락(needle-in-haystack)을 보완하려는 노드라고 밝히고, `tools/python_runner.py`의 주석은 완전성이 필요한 작업을 LLM 대신 Python으로 전수 검사하라고 적는다. 구현은 본문을 4000자씩 쪼개 `ThreadPoolExecutor`로 병렬 채점하고 항목별 최고 등급을 취한다. 코드에서 읽히는 한계는 셋이다. 체크리스트가 LLM이 만든 것이라 "빠뜨리지 않았다"의 기준이 LLM에 달려 있고, 배치를 겹침 없이 잘라 경계에 걸친 항목이 낮게 채점될 수 있으며, `_merge`가 항목 문자열의 정확한 일치를 요구해 LLM이 항목을 바꿔 쓰면 점수가 버려진다. 점수는 `full`만 세므로, 가짜 응답으로 `full` 하나와 `partial` 하나를 주면 `missing`이 비어도 0.5점으로 `major_gaps`가 나왔다. 발생 빈도는 재지 못했다.

#### 가이드라인 자가 개선 고리

`judge_fn`이 실패를 돌려주면 `GuidelineRefiner`가 가이드라인을 고쳐 쓰고, `GuidelineStore`가 이전 판을 `history`에 쌓으며, 같은 노드를 최대 `max_retries`회 다시 실행한다. 그러나 `agents/example/run.py`가 `judge_fn`을 넘기지 않아 이 경로는 예제에서 한 번도 돌지 않는다. `BaseState`의 `retry_count`와 `max_retries`도 읽는 곳이 없다. 고리가 결과를 실제로 좋게 하는지는 검증하지 못했고, 판정 함수를 붙여 실행해 보는 것이 다음 단계다.

### 알려진 결함

1. `core/utils/parse.py`의 `parse_json`은 코드블록과 앞뒤 설명이 붙은 응답, 문자열 안의 잘못된 이스케이프(`\d` 등)는 읽지만, 괄호가 닫히지 않은 응답은 `ValueError`로 떨어진다(오프라인 확인). 실제 모델의 깨짐 유형을 얼마나 덮는지는 재지 못했다.
2. 임베딩 키가 없을 때의 키워드 폴백(`embedding/registry.py`)은 한국어에서 거의 작동하지 않는다. 오프라인 실행에서 "문서를 요약하는 노드" 질의의 `summarizer` 점수가 0.0이었고 상위 후보가 `PlannerNode`, `EvidenceGroundingNode`, `RiskCounterArgumentNode`였다. 일부 항목만 임베딩이 없으면 코사인과 자카드 값이 한 정렬에 섞이기도 한다(코드 읽기). 임베딩 경로의 품질은 API가 필요해 시험하지 못했다.
3. `PLATFORM.md`의 예시가 쓰는 `auditor` 노드와 `tools.embedding_tool`은 저장소에 없다. `SummarizerNode.embedding_tool`은 저장만 하고 쓰지 않으며, `EvidenceGroundingNode`에 주입할 검색 도구 구현이 없어 예제에서 이 노드가 선택되면 근거 검증은 LLM 자체 지식에 머문다.
4. `tools/code_executor.py`의 프롬프트는 `json`, `re`, `math`, `collections`의 import를 허용한다고 하지만 제한된 builtins에 `__import__`가 없어 `import json` 문장은 실패한다. 가짜 LLM으로 시험하면 `None`이 돌아오고, 전역으로 주입된 모듈은 정상 동작한다. 예외는 모두 `None`으로 삼키며, 격리는 builtins 제한뿐이라 신뢰할 수 없는 코드에는 쓸 수 없다.
5. `CodeExecutorTool`은 색인에 올라 후보로 제시되지만 `harness.py:_invoke`는 일반 `BaseTool`을 실행하지 않고 로그만 남긴다. `AgentTool`을 구현한 클래스도 저장소에 없다.
6. `core/ai/base.py:call_llm`은 클래스 이름 문자열로 Gemini를 분기하고 공유 클라이언트의 `system_instruction`을 바꾼다. 병렬 호출마다 system 문자열이 다른 노드가 생기면 서로 덮어쓸 수 있다(재현 안 함).
7. `fix_plz.md`의 개선 항목이 남아 있다. `run.py`의 마지막 출력에 `coverage_report["merged"]["missing"]`을 함께 보이는 것(현재는 `summary` 또는 `final_output`만 출력), task 로그를 저장해 일부를 참조하고 task로 자동 생성하는 기능(계획, 미구현), 그리고 "필요한 task로"에서 끊긴 세 번째 메모이다.
