from __future__ import annotations

import re
from typing import Any

from .base import QueryPlanner
from .prompts import PLANNER_SYSTEM_PROMPT
from .rule_based_planner import RuleBasedQueryPlanner
from ..llm import OpenAIClient, parse_json_object
from ..schemas import QuestionInput, QueryPlan


class LLMQueryPlanner(QueryPlanner):
    """
    LLM-based query planner.

    The LLM is only allowed to produce a structured QueryPlan.
    It must not generate answers and must not approve evidence.
    Deterministic modules still handle retrieval, matching, grouping, and judging.
    """

    def __init__(
        self,
        llm_client: OpenAIClient | None = None,
        fallback_planner: QueryPlanner | None = None,
    ):
        self.llm_client = llm_client or OpenAIClient()
        self.fallback_planner = fallback_planner or RuleBasedQueryPlanner()

    def plan(
        self,
        question: QuestionInput,
        schema: dict[str, Any],
        previous_evidence=None,
        judge_feedback=None,
    ) -> QueryPlan:
        try:
            return self._plan_with_llm(
                question=question,
                schema=schema,
                previous_evidence=previous_evidence,
                judge_feedback=judge_feedback,
            )
        except Exception as exc:
            fallback_plan = self.fallback_planner.plan(
                question=question,
                schema=schema,
                previous_evidence=previous_evidence,
                judge_feedback=judge_feedback,
            )
            fallback_plan.answer_constraints.append(
                "LLM planner failed; fallback rule-based planner was used. "
                f"Error: {exc}"
            )
            return fallback_plan

    def _plan_with_llm(
        self,
        question: QuestionInput,
        schema: dict[str, Any],
        previous_evidence=None,
        judge_feedback=None,
    ) -> QueryPlan:
        instructions = self._build_instructions()
        input_text = self._build_input(
            question=question,
            schema=schema,
            previous_evidence=previous_evidence,
            judge_feedback=judge_feedback,
        )

        raw = self.llm_client.generate_text(
            instructions=instructions,
            input_text=input_text,
            max_output_tokens=1800,
        )

        obj = parse_json_object(raw)

        return self._object_to_query_plan(obj, question)

    def _build_instructions(self) -> str:
        return PLANNER_SYSTEM_PROMPT

    def _build_input(
        self,
        question: QuestionInput,
        schema: dict[str, Any],
        previous_evidence=None,
        judge_feedback=None,
    ) -> str:
        schema_summary = {
            "labels": schema.get("labels", [])[:80],
            "relationships": schema.get(
                "relationship_types",
                schema.get("relationships", []),
            )[:80],
        }

        return f"""
Question ID:
{question.question_id}

Question:
{question.question}

User-provided task_type:
{question.task_type}

KG schema summary:
{schema_summary}

Judge feedback:
{judge_feedback}
"""

    def _object_to_query_plan(
        self,
        obj: dict[str, Any],
        question: QuestionInput,
    ) -> QueryPlan:
        task_type = (
            question.task_type
            or obj.get("task_type")
            or "fact_qa"
        )

        if task_type not in {
            "fact_qa",
            "fair_comparison",
            "strategy_recommendation",
        }:
            task_type = "fact_qa"

        entities = obj.get("entities") or {}
        conditions = obj.get("conditions") or {}

        conditions = self._normalize_conditions(conditions)

        required_evidence = obj.get("required_evidence")
        if not required_evidence:
            required_evidence = self._default_required_evidence(
                task_type=task_type,
                conditions=conditions,
            )

        answer_constraints = obj.get("answer_constraints")
        if not answer_constraints:
            answer_constraints = self._default_answer_constraints(
                task_type=task_type,
                conditions=conditions,
            )

        query_paths = self._default_query_paths(task_type)

        return QueryPlan(
            task_type=task_type,
            entities=entities,
            conditions=conditions,
            query_paths=query_paths,
            required_evidence=required_evidence,
            answer_constraints=answer_constraints,
        )

    def _normalize_conditions(
        self,
        conditions: dict[str, Any],
    ) -> dict[str, Any]:
        normalized = {
            "gas_system": self._clean_value(conditions.get("gas_system")),
            "metric": self._clean_metric(conditions.get("metric")),
            "temperature": self._clean_value(conditions.get("temperature")),
            "pressure": self._clean_value(conditions.get("pressure")),
            "method": self._clean_method(conditions.get("method")),
            "feed_composition": self._clean_feed_composition(
                conditions.get("feed_composition")
            ),
        }

        return normalized

    def _default_required_evidence(
        self,
        task_type: str,
        conditions: dict[str, Any],
    ) -> list[str]:
        if task_type == "fair_comparison":
            required = [
                "material",
                "metric",
                "value",
                "gas_system",
                "temperature",
                "pressure",
                "method",
                "publication",
                "evidence_span",
            ]

            if conditions.get("feed_composition"):
                required.insert(4, "feed_composition")

            return required

        if task_type == "fact_qa":
            return [
                "material",
                "metric",
                "value",
                "publication",
                "evidence_span",
            ]

        return [
            "material",
            "publication",
            "evidence_span",
        ]

    def _default_answer_constraints(
        self,
        task_type: str,
        conditions: dict[str, Any],
    ) -> list[str]:
        if task_type == "fair_comparison":
            return [
                "If operating conditions are specified, strictly match them.",
                "If operating conditions are underspecified, automatically form condition-consistent evidence groups and rank only within the selected group.",
                "Do not perform a global ranking across heterogeneous conditions.",
                "Do not use rejected evidence for final ranking.",
                "If no comparable evidence is available, state that evidence is insufficient.",
            ]

        return [
            "Answer only using approved evidence.",
        ]

    def _default_query_paths(
        self,
        task_type: str,
    ) -> list[dict[str, Any]]:
        if task_type == "fair_comparison":
            return [
                {
                    "path_id": "task2_performance_record_path",
                    "start_type": "MOF_Material",
                    "relations": [
                        "HAS_PERFORMANCE_RECORD",
                        "HAS_METRIC_TYPE",
                        "UNDER_GAS_SYSTEM",
                        "HAS_FEED_COMPOSITION",
                        "UNDER_TEMPERATURE",
                        "UNDER_PRESSURE",
                        "MEASURED_BY",
                        "REPORTED_IN",
                    ],
                    "target_type": "Performance_Record",
                    "purpose": "retrieve condition-aware performance records for fair comparison",
                }
            ]

        return []

    def _clean_value(
        self,
        value: Any,
    ) -> str | None:
        if value is None:
            return None

        text = str(value).strip()

        if not text or text.lower() in {
            "none",
            "null",
            "not specified",
            "unspecified",
        }:
            return None

        return text

    def _clean_metric(
        self,
        value: Any,
    ) -> str | None:
        text = self._clean_value(value)

        if not text:
            return None

        lower = text.lower()

        if "selectivity" in lower:
            return "Selectivity"

        if "uptake" in lower:
            return "Gas_Uptake"

        if "capacity" in lower:
            return "Adsorption_Capacity"

        if "qst" in lower or "heat of adsorption" in lower:
            return "Qst"

        if "breakthrough" in lower:
            return "Breakthrough_Time"

        return text

    def _clean_method(
        self,
        value: Any,
    ) -> str | None:
        text = self._clean_value(value)

        if not text:
            return None

        lower = text.lower()

        if "iast" in lower:
            return "IAST"

        if "breakthrough" in lower:
            return "breakthrough"

        if "gcmc" in lower:
            return "GCMC"

        if "simulation" in lower:
            return "simulation"

        if "experiment" in lower or "experimental" in lower:
            return "experimental"

        return text

    def _clean_feed_composition(
        self,
        value: Any,
    ) -> str | None:
        text = self._clean_value(value)

        if not text:
            return None

        lower = text.lower()

        if "equimolar" in lower or "equal molar" in lower:
            return "50/50"

        match = re.search(
            r"(\d+(?:\.\d+)?)\s*[:/]\s*(\d+(?:\.\d+)?)",
            text,
        )

        if match:
            a = float(match.group(1))
            b = float(match.group(2))
            total = a + b

            if total > 0:
                a_pct = round(a / total * 100, 3)
                b_pct = round(b / total * 100, 3)
                return f"{self._fmt_number(a_pct)}/{self._fmt_number(b_pct)}"

        return text

    def _fmt_number(
        self,
        value: float,
    ) -> str:
        if abs(value - round(value)) < 1e-6:
            return str(int(round(value)))

        return str(value)
