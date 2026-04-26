# FILE: agents/example/state.py
# 예제 에이전트 전용 state. BaseState 확장.
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from core.base_state import BaseState


@dataclass
class ExampleState(BaseState):
    documents: List[Any] = field(default_factory=list)
    task_plan: Optional[Dict[str, Any]] = None
    summary: Optional[str] = None
    final_output: Optional[str] = None
    logic_report: Optional[Dict[str, Any]] = None
    evidence_report: Optional[Dict[str, Any]] = None
    risk_report: Optional[Dict[str, Any]] = None
    coverage_report: Optional[Dict[str, Any]] = None
