from __future__ import annotations

from dataclasses import replace
from typing import Any

from .protocols import (
    AnswerGeneratorProtocol,
    EvidenceBuilderProtocol,
    EvidenceJudgeProtocol,
    GraphStoreProtocol,
    QueryPlannerProtocol,
    RetrieverProtocol,
)
from .schemas import (
    QuestionInput,
    CAREOutput,
    QueryPlan,
    RawHit,
    EvidenceBundle,
    JudgeDecision,
)


class CAREQueryEngine:
    def __init__(
        self,
        graph_store: GraphStoreProtocol,
        query_planner: QueryPlannerProtocol,
        retriever: RetrieverProtocol,
        evidence_builder: EvidenceBuilderProtocol,
        evidence_judge: EvidenceJudgeProtocol,
        answer_generator: AnswerGeneratorProtocol,
        max_reflection_rounds: int = 1,
    ):
        self.graph_store = graph_store
        self.query_planner = query_planner
        self.retriever = retriever
        self.evidence_builder = evidence_builder
        self.evidence_judge = evidence_judge
        self.answer_generator = answer_generator
        self.max_reflection_rounds = max_reflection_rounds

    def query(
        self,
        question: QuestionInput,
    ) -> CAREOutput:
        schema = self.graph_store.get_schema()

        initial_query_plan = self.query_planner.plan(
            question=question,
            schema=schema,
        )

        current_query_plan = initial_query_plan

        all_raw_hits: list[RawHit] = []

        final_bundle: EvidenceBundle | None = None
        final_decision: JudgeDecision | None = None
        final_query_plan: QueryPlan = initial_query_plan

        trace: dict[str, Any] = {
            "question_id": question.question_id,
            "question": question.question,
            "rounds": [],
        }

        for round_id in range(self.max_reflection_rounds + 1):
            raw_hits = self.retriever.retrieve(
                question=question,
                query_plan=current_query_plan,
            )

            all_raw_hits.extend(raw_hits)

            evidence_bundle = self.evidence_builder.build(
                question=question,
                query_plan=current_query_plan,
                raw_hits=all_raw_hits,
            )

            judge_decision = self.evidence_judge.judge(
                question=question,
                query_plan=current_query_plan,
                evidence_bundle=evidence_bundle,
            )

            trace["rounds"].append(
                {
                    "round_id": round_id,
                    "query_plan": current_query_plan,
                    "raw_hits_count": len(raw_hits),
                    "cumulative_raw_hits_count": len(all_raw_hits),
                    "coverage_report": evidence_bundle.coverage_report,
                    "answerable": judge_decision.answerable,
                    "n_approved": len(judge_decision.approved_evidence),
                    "n_rejected": len(judge_decision.rejected_evidence),
                    "missing_evidence": judge_decision.missing_evidence,
                    "judge_reason": judge_decision.reason,
                    "has_next_query_plan": judge_decision.next_query_plan is not None,
                }
            )

            final_bundle = evidence_bundle
            final_decision = judge_decision
            final_query_plan = current_query_plan

            if judge_decision.answerable:
                break

            if round_id >= self.max_reflection_rounds:
                break

            if judge_decision.next_query_plan is None:
                break

            current_query_plan = judge_decision.next_query_plan

        if final_bundle is None or final_decision is None:
            raise RuntimeError("CAREQueryEngine failed to produce evidence or judge decision.")

        answer_question = question
        if answer_question.task_type is None:
            answer_question = replace(
                answer_question,
                task_type=final_query_plan.task_type,
            )

        answer = self.answer_generator.generate(
            question=answer_question,
            approved_evidence=final_decision.approved_evidence,
            answer_constraints=final_query_plan.answer_constraints,
            judge_decision=final_decision,
            evidence_bundle=final_bundle,
        )

        return CAREOutput(
            question_id=question.question_id,
            answer=answer,
            query_plan=final_query_plan,
            evidence_bundle=final_bundle,
            judge_decision=final_decision,
            trace=trace,
        )
