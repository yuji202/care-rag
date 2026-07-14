from __future__ import annotations

from typing import Any, Protocol

from .schemas import (
    EvidenceBundle,
    EvidenceItem,
    JudgeDecision,
    QueryPlan,
    QuestionInput,
    RawHit,
)


class GraphStoreProtocol(Protocol):
    def get_schema(self) -> dict[str, Any]:
        ...


class QueryPlannerProtocol(Protocol):
    def plan(self, question: QuestionInput, schema: dict[str, Any], **kwargs: Any) -> QueryPlan:
        ...


class RetrieverProtocol(Protocol):
    def retrieve(self, question: QuestionInput, query_plan: QueryPlan) -> list[RawHit]:
        ...


class EvidenceBuilderProtocol(Protocol):
    def build(
        self,
        question: QuestionInput,
        query_plan: QueryPlan,
        raw_hits: list[RawHit],
    ) -> EvidenceBundle:
        ...


class EvidenceJudgeProtocol(Protocol):
    def judge(
        self,
        question: QuestionInput,
        query_plan: QueryPlan,
        evidence_bundle: EvidenceBundle,
    ) -> JudgeDecision:
        ...


class AnswerGeneratorProtocol(Protocol):
    def generate(
        self,
        question: QuestionInput,
        approved_evidence: list[EvidenceItem],
        answer_constraints: list[str] | None = None,
        judge_decision: JudgeDecision | None = None,
        evidence_bundle: EvidenceBundle | None = None,
    ) -> str:
        ...
