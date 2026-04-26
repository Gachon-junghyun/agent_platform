# FILE: tools/code_executor.py
import json
import re
import math
import collections
from typing import Any

from core.base_tool import BaseTool
from core.ai.base import call_llm


_SYSTEM_PROMPT = """너는 안전한 Python 코드를 생성하는 도우미다.

규칙:
1. exec()로 실행 가능한 Python 코드만 생성한다.
2. 최종 결과를 반드시 `result` 변수에 저장한다.
3. import는 json, re, math, collections 만 허용한다.
4. 파일 I/O, 네트워크, os, sys, subprocess 사용 금지.
5. 코드만 출력한다. 설명, 마크다운 코드블록 금지.

입력 데이터는 `data` 딕셔너리로 제공된다."""


_SAFE_BUILTINS = {
    "abs": abs, "all": all, "any": any, "bool": bool,
    "dict": dict, "enumerate": enumerate, "filter": filter,
    "float": float, "int": int, "isinstance": isinstance,
    "len": len, "list": list, "map": map, "max": max,
    "min": min, "print": print, "range": range, "round": round,
    "set": set, "sorted": sorted, "str": str, "sum": sum,
    "tuple": tuple, "type": type, "zip": zip,
}

_SAFE_GLOBALS = {
    "__builtins__": _SAFE_BUILTINS,
    "json": json,
    "re": re,
    "math": math,
    "collections": collections,
}


class CodeExecutorTool(BaseTool):
    """LLM이 Python 코드를 생성하고 exec로 실행해 result를 반환한다."""

    name = "code_executor"
    description = "LLM이 Python 코드를 생성하고 실행해 결과를 반환한다."

    def run(self, llm: Any, task: str, data: dict) -> Any:
        user_msg = f"작업: {task}\n\n데이터 키: {list(data.keys())}"
        code = call_llm(llm, _SYSTEM_PROMPT, user_msg)
        code = self._strip_fences(code)

        local_ns = {"data": data, "result": None}
        try:
            exec(code, dict(_SAFE_GLOBALS), local_ns)
            return local_ns.get("result")
        except Exception as e:
            return None

    @staticmethod
    def _strip_fences(code: str) -> str:
        code = re.sub(r"^```(?:python)?\n?", "", code.strip())
        code = re.sub(r"\n?```$", "", code)
        return code.strip()
