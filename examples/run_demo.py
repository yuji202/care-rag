from __future__ import annotations

import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

from care_rag import CAREQueryEngine, QuestionInput
from care_rag.evidence import EvidenceBuilder, EvidenceJudge
from care_rag.generators import AnswerGenerator
from care_rag.graphstore import MemoryGraphStore
from care_rag.planners import RuleBasedQueryPlanner
from care_rag.retrievers import FairComparisonRetriever


def build_example_engine() -> CAREQueryEngine:
    data_path = PROJECT_ROOT / "data" / "examples" / "performance_records.json"
    graph_store = MemoryGraphStore.from_json(data_path)
    retriever = FairComparisonRetriever(graph_store=graph_store, limit=20)

    return CAREQueryEngine(
        graph_store=graph_store,
        query_planner=RuleBasedQueryPlanner(),
        retriever=retriever,
        evidence_builder=EvidenceBuilder(),
        evidence_judge=EvidenceJudge(top_k_approved=10),
        answer_generator=AnswerGenerator(max_evidence_items=5),
        max_reflection_rounds=0,
    )


def main() -> int:
    engine = build_example_engine()
    question = QuestionInput(
        question_id="example_q1",
        question=(
            "Which MOF has the highest CO2/CH4 selectivity for an "
            "equimolar mixture at 298 K and 1 bar by IAST?"
        ),
    )

    result = engine.query(question)

    print("QUESTION")
    print(question.question)
    print()
    print("ANSWER")
    print(result.answer)
    print()
    print("TRACE SUMMARY")
    print(
        json.dumps(
            {
                "task_type": result.query_plan.task_type,
                "conditions": result.query_plan.conditions,
                "approved_evidence": len(result.judge_decision.approved_evidence),
                "rejected_evidence": len(result.judge_decision.rejected_evidence),
                "judge_reason": result.judge_decision.reason,
            },
            ensure_ascii=False,
            indent=2,
        )
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
