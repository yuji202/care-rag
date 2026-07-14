from __future__ import annotations

from ..schemas import QuestionInput, QueryPlan, RawHit


class MultiRetriever:
    def __init__(self, retrievers: list):
        self.retrievers = retrievers

    def retrieve(
        self,
        question: QuestionInput,
        query_plan: QueryPlan,
    ) -> list[RawHit]:
        all_hits: list[RawHit] = []

        for retriever in self.retrievers:
            hits = retriever.retrieve(
                question=question,
                query_plan=query_plan,
            )
            all_hits.extend(hits)

        return all_hits
