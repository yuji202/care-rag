from __future__ import annotations

from abc import ABC, abstractmethod

from ..schemas import QuestionInput, QueryPlan, RawHit


class CARERetriever(ABC):
    @abstractmethod
    def retrieve(
        self,
        question: QuestionInput,
        query_plan: QueryPlan,
    ) -> list[RawHit]:
        raise NotImplementedError
