from examples.run_demo import build_example_engine
from care_rag import QuestionInput


def test_demo_pipeline_ranks_only_comparable_evidence() -> None:
    engine = build_example_engine()

    result = engine.query(
        QuestionInput(
            question_id="test_q1",
            question=(
                "Which MOF has the highest CO2/CH4 selectivity for an "
                "equimolar mixture at 298 K and 1 bar by IAST?"
            ),
        )
    )

    assert "Mg-MOF-74" in result.answer
    assert "42.1" in result.answer
    assert result.judge_decision.approved_evidence
    assert result.judge_decision.rejected_evidence
    assert all(
        item.metadata.get("is_comparable") is True
        for item in result.judge_decision.approved_evidence
    )
