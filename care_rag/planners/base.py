from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from ..schemas import QuestionInput, QueryPlan


class QueryPlanner(ABC):
    @abstractmethod
    def plan(
        self,
        question: QuestionInput,
        schema: dict[str, Any],
        previous_evidence=None,
        judge_feedback=None,
    ) -> QueryPlan:
        raise NotImplementedError
