from __future__ import annotations

from collections import Counter
from copy import deepcopy
from typing import Any

from ..schemas import (
    QuestionInput,
    QueryPlan,
    EvidenceItem,
    EvidenceBundle,
    JudgeDecision,
)
from .condition_grouping import ConditionGroupBuilder


class EvidenceJudge:
    """
    Rule-based evidence judge for CARE-RAG.

    It does not generate final answers.
    It only decides:
    1. whether the evidence is sufficient;
    2. which evidence items are approved;
    3. which evidence items are rejected;
    4. what evidence is missing;
    5. whether a follow-up query plan is needed.
    """

    def __init__(
        self,
        require_publication: bool = True,
        require_evidence_span: bool = True,
        allow_unit_missing_for_dimensionless: bool = True,
        top_k_approved: int = 20,
        auto_group_when_underspecified: bool = True,
        condition_group_builder: ConditionGroupBuilder | None = None,
    ):
        self.require_publication = require_publication
        self.require_evidence_span = require_evidence_span
        self.allow_unit_missing_for_dimensionless = allow_unit_missing_for_dimensionless
        self.top_k_approved = top_k_approved
        self.auto_group_when_underspecified = auto_group_when_underspecified
        self.condition_group_builder = condition_group_builder or ConditionGroupBuilder(
            min_group_size=2,
            require_known_feed_composition=True,
            require_known_temperature=True,
            require_known_pressure=True,
            require_known_method=True,
        )

    def judge(
        self,
        question: QuestionInput,
        query_plan: QueryPlan,
        evidence_bundle: EvidenceBundle,
    ) -> JudgeDecision:
        if query_plan.task_type == "fair_comparison":
            return self._judge_fair_comparison(
                question=question,
                query_plan=query_plan,
                evidence_bundle=evidence_bundle,
            )

        if query_plan.task_type == "fact_qa":
            return self._judge_fact_qa(
                question=question,
                query_plan=query_plan,
                evidence_bundle=evidence_bundle,
            )

        if query_plan.task_type == "strategy_recommendation":
            return self._judge_strategy_recommendation(
                question=question,
                query_plan=query_plan,
                evidence_bundle=evidence_bundle,
            )

        return JudgeDecision(
            answerable=False,
            approved_evidence=[],
            rejected_evidence=evidence_bundle.items,
            missing_evidence=["unsupported_task_type"],
            next_query_plan=None,
            reason=f"Unsupported task type: {query_plan.task_type}",
        )

    def _judge_fair_comparison(
        self,
        question: QuestionInput,
        query_plan: QueryPlan,
        evidence_bundle: EvidenceBundle,
    ) -> JudgeDecision:
        items = evidence_bundle.items

        if not items:
            return JudgeDecision(
                answerable=False,
                approved_evidence=[],
                rejected_evidence=[],
                missing_evidence=query_plan.required_evidence,
                next_query_plan=query_plan,
                reason="No retrieved evidence is available.",
            )

        if (
            self.auto_group_when_underspecified
            and self._should_auto_group_fair_comparison(query_plan)
        ):
            grouped_decision = self._judge_auto_grouped_fair_comparison(
                question=question,
                query_plan=query_plan,
                evidence_bundle=evidence_bundle,
            )

            if grouped_decision is not None:
                return grouped_decision

        comparable_items = [
            item for item in items
            if item.metadata.get("is_comparable") is True
        ]

        rejected_items = [
            item for item in items
            if item.metadata.get("is_comparable") is not True
        ]

        approved = []
        rejected_after_quality_check = []

        for item in comparable_items:
            missing = self._missing_required_fields_for_fair_comparison(
                item=item,
                query_plan=query_plan,
            )

            if missing:
                item.metadata["judge_missing_fields"] = missing
                rejected_after_quality_check.append(item)
            else:
                approved.append(item)

        approved = self._sort_by_numeric_value(approved)
        approved = approved[: self.top_k_approved]

        if approved:
            return JudgeDecision(
                answerable=True,
                approved_evidence=approved,
                rejected_evidence=rejected_items + rejected_after_quality_check,
                missing_evidence=[],
                next_query_plan=None,
                reason=(
                    f"Found {len(approved)} comparable evidence items with required "
                    "material, metric, value, conditions, publication, and evidence span."
                ),
            )

        missing_evidence = self._infer_missing_evidence(
            query_plan=query_plan,
            evidence_bundle=evidence_bundle,
            rejected_items=rejected_items + rejected_after_quality_check,
        )

        next_plan = self._build_next_query_plan_for_fair_comparison(
            query_plan=query_plan,
            rejected_items=rejected_items + rejected_after_quality_check,
            missing_evidence=missing_evidence,
        )

        reason = self._build_rejection_summary(
            evidence_bundle=evidence_bundle,
            rejected_items=rejected_items + rejected_after_quality_check,
            missing_evidence=missing_evidence,
        )

        return JudgeDecision(
            answerable=False,
            approved_evidence=[],
            rejected_evidence=rejected_items + rejected_after_quality_check,
            missing_evidence=missing_evidence,
            next_query_plan=next_plan,
            reason=reason,
        )

    def _should_auto_group_fair_comparison(
        self,
        query_plan: QueryPlan,
    ) -> bool:
        conditions = query_plan.conditions or {}

        if not conditions.get("gas_system"):
            return False

        grouping_fields = [
            "feed_composition",
            "temperature",
            "pressure",
            "method",
        ]

        return any(not conditions.get(field) for field in grouping_fields)

    def _judge_auto_grouped_fair_comparison(
        self,
        question: QuestionInput,
        query_plan: QueryPlan,
        evidence_bundle: EvidenceBundle,
    ) -> JudgeDecision | None:
        groups, selected_group = self.condition_group_builder.build_and_select(
            evidence_items=evidence_bundle.items,
            target_conditions=query_plan.conditions or {},
        )

        if selected_group is None:
            return JudgeDecision(
                answerable=False,
                approved_evidence=[],
                rejected_evidence=evidence_bundle.items,
                missing_evidence=[
                    "auto_condition_group",
                    "condition_consistent_evidence_group",
                ],
                next_query_plan=query_plan,
                reason=(
                    "The query is underspecified, but no sufficiently complete "
                    "condition-consistent evidence group could be formed."
                ),
            )

        ranked_items = self._sort_by_numeric_value(selected_group.items)
        approved = ranked_items[: self.top_k_approved]

        approved_ids = {item.evidence_id for item in approved}

        rejected = [
            item
            for item in evidence_bundle.items
            if item.evidence_id not in approved_ids
        ]

        group_info = selected_group.to_dict()
        group_info["n_candidate_groups"] = len(groups)

        for item in approved:
            item.metadata["is_comparable"] = True
            item.metadata["auto_condition_group"] = group_info

        return JudgeDecision(
            answerable=True,
            approved_evidence=approved,
            rejected_evidence=rejected,
            missing_evidence=[],
            next_query_plan=None,
            reason=(
                "The query did not specify all operating conditions. "
                "CARE-RAG automatically selected a condition-consistent comparison group: "
                f"{selected_group.reason} "
                f"Number of candidate groups: {len(groups)}."
            ),
        )

    def _missing_required_fields_for_fair_comparison(
        self,
        item: EvidenceItem,
        query_plan: QueryPlan,
    ) -> list[str]:
        missing = []

        required = query_plan.required_evidence or []

        for field in required:
            field = field.lower()

            if field in {"unit"} and self.allow_unit_missing_for_dimensionless:
                continue

            if field in {"publication", "paper"}:
                if self.require_publication and not self._is_non_empty(item.publication):
                    missing.append("publication")
                continue

            if field in {"evidence", "evidence_span", "span"}:
                if self.require_evidence_span and not self._is_non_empty(item.evidence_span):
                    missing.append("evidence_span")
                continue

            value = self._get_field_value(item, field)
            if not self._is_non_empty(value):
                missing.append(field)

        return sorted(set(missing))

    def _infer_missing_evidence(
        self,
        query_plan: QueryPlan,
        evidence_bundle: EvidenceBundle,
        rejected_items: list[EvidenceItem],
    ) -> list[str]:
        missing = set()

        coverage = evidence_bundle.coverage_report or {}

        for field in coverage.get("missing_fields", []):
            missing.add(field)

        if not coverage.get("has_comparable_evidence", False):
            missing.add("comparable_evidence")

        comparable_missing = coverage.get("comparable_missing_fields", [])
        for field in comparable_missing:
            missing.add(f"comparable_{field}")

        mismatch_counter = Counter()
        missing_counter = Counter()

        for item in rejected_items:
            match = item.metadata.get("match_result", {}) or {}

            for field in match.get("mismatched", []):
                mismatch_counter[field] += 1

            for field in match.get("missing", []):
                missing_counter[field] += 1

            for field in item.metadata.get("judge_missing_fields", []):
                missing_counter[field] += 1

        for field, count in mismatch_counter.most_common():
            missing.add(f"condition_mismatch:{field}")

        for field, count in missing_counter.most_common():
            missing.add(f"condition_missing:{field}")

        return sorted(missing)

    def _build_next_query_plan_for_fair_comparison(
        self,
        query_plan: QueryPlan,
        rejected_items: list[EvidenceItem],
        missing_evidence: list[str],
    ) -> QueryPlan | None:
        if not missing_evidence:
            return None

        next_plan = deepcopy(query_plan)

        constraints = list(next_plan.answer_constraints or [])
        constraints.append(
            "Previous retrieval did not find fully comparable evidence. "
            "Perform targeted supplementary retrieval for missing or mismatched fields."
        )

        if "condition_mismatch:gas_system" in missing_evidence:
            constraints.append(
                "Prioritize records with the exact target gas system or equivalent gas pair order."
            )

        if "condition_mismatch:pressure" in missing_evidence:
            constraints.append(
                "Retrieve additional records under the target pressure or unit-equivalent pressure."
            )

        if "condition_mismatch:temperature" in missing_evidence:
            constraints.append(
                "Retrieve additional records under the target temperature or unit-equivalent temperature."
            )

        if "condition_mismatch:method" in missing_evidence or "condition_missing:method" in missing_evidence:
            constraints.append(
                "Retrieve records with explicit measurement method. Do not assume IAST or breakthrough if missing."
            )

        if "publication" in missing_evidence or "comparable_publication" in missing_evidence:
            constraints.append(
                "Retrieve publication metadata through REPORTED_IN edges."
            )

        if "evidence_span" in missing_evidence or "comparable_evidence_span" in missing_evidence:
            constraints.append(
                "Retrieve Performance_Record.text as evidence span."
            )

        next_plan.answer_constraints = constraints

        next_plan.conditions = dict(next_plan.conditions)
        next_plan.conditions["_judge_feedback"] = {
            "missing_evidence": missing_evidence,
            "action": "targeted_supplementary_retrieval",
        }

        return next_plan

    def _build_rejection_summary(
        self,
        evidence_bundle: EvidenceBundle,
        rejected_items: list[EvidenceItem],
        missing_evidence: list[str],
    ) -> str:
        coverage = evidence_bundle.coverage_report or {}

        n_items = coverage.get("n_items", len(evidence_bundle.items))
        n_comparable = coverage.get("n_comparable_items", 0)

        mismatch_counter = Counter()
        missing_counter = Counter()

        for item in rejected_items:
            match = item.metadata.get("match_result", {}) or {}

            for field in match.get("mismatched", []):
                mismatch_counter[field] += 1

            for field in match.get("missing", []):
                missing_counter[field] += 1

        parts = [
            f"Retrieved {n_items} evidence items, but {n_comparable} are fully comparable.",
        ]

        if mismatch_counter:
            parts.append(f"Most common condition mismatches: {dict(mismatch_counter)}.")

        if missing_counter:
            parts.append(f"Most common missing condition fields: {dict(missing_counter)}.")

        if missing_evidence:
            parts.append(f"Missing evidence: {missing_evidence}.")

        return " ".join(parts)

    def _judge_fact_qa(
        self,
        question: QuestionInput,
        query_plan: QueryPlan,
        evidence_bundle: EvidenceBundle,
    ) -> JudgeDecision:
        approved = []

        for item in evidence_bundle.items:
            missing = []

            if not self._is_non_empty(item.material):
                missing.append("material")

            if not self._is_non_empty(item.metric) and not self._is_non_empty(item.value):
                missing.append("fact_value")

            if self.require_publication and not self._is_non_empty(item.publication):
                missing.append("publication")

            if self.require_evidence_span and not self._is_non_empty(item.evidence_span):
                missing.append("evidence_span")

            if missing:
                item.metadata["judge_missing_fields"] = missing
            else:
                approved.append(item)

        if approved:
            return JudgeDecision(
                answerable=True,
                approved_evidence=approved[: self.top_k_approved],
                rejected_evidence=[
                    item for item in evidence_bundle.items
                    if item not in approved
                ],
                missing_evidence=[],
                next_query_plan=None,
                reason=f"Found {len(approved)} evidence items sufficient for fact QA.",
            )

        return JudgeDecision(
            answerable=False,
            approved_evidence=[],
            rejected_evidence=evidence_bundle.items,
            missing_evidence=["sufficient_fact_evidence"],
            next_query_plan=query_plan,
            reason="No evidence item contains enough fact information with source support.",
        )

    def _judge_strategy_recommendation(
        self,
        question: QuestionInput,
        query_plan: QueryPlan,
        evidence_bundle: EvidenceBundle,
    ) -> JudgeDecision:
        approved = [
            item for item in evidence_bundle.items
            if self._is_non_empty(item.material)
            or self._is_non_empty(item.evidence_span)
        ]

        if approved:
            return JudgeDecision(
                answerable=True,
                approved_evidence=approved[: self.top_k_approved],
                rejected_evidence=[
                    item for item in evidence_bundle.items
                    if item not in approved
                ],
                missing_evidence=[],
                next_query_plan=None,
                reason=f"Found {len(approved)} evidence items usable for strategy recommendation.",
            )

        return JudgeDecision(
            answerable=False,
            approved_evidence=[],
            rejected_evidence=evidence_bundle.items,
            missing_evidence=["analogy_or_strategy_evidence"],
            next_query_plan=query_plan,
            reason="No usable strategy or analogy evidence was found.",
        )

    def _sort_by_numeric_value(
        self,
        items: list[EvidenceItem],
    ) -> list[EvidenceItem]:
        return sorted(
            items,
            key=lambda item: self._safe_float(item.value),
            reverse=True,
        )

    def _safe_float(
        self,
        value: Any,
    ) -> float:
        if value is None:
            return float("-inf")

        try:
            return float(str(value).replace(",", ""))
        except Exception:
            return float("-inf")

    def _get_field_value(
        self,
        item: EvidenceItem,
        field: str,
    ) -> Any:
        field = field.lower()

        if field in {"material", "mof", "mof_material"}:
            return item.material

        if field in {"metric", "performance_metric"}:
            return item.metric

        if field in {"value", "performance_value"}:
            return item.value

        if field == "unit":
            return item.unit

        if field in {
            "gas_system",
            "temperature",
            "pressure",
            "feed_composition",
            "method",
        }:
            return item.conditions.get(field)

        if field in {"publication", "paper"}:
            return item.publication

        if field in {"evidence", "evidence_span", "span"}:
            return item.evidence_span

        if field == "source":
            return item.source

        return item.metadata.get(field)

    def _is_non_empty(
        self,
        value: Any,
    ) -> bool:
        if value is None:
            return False

        if isinstance(value, str):
            return bool(value.strip())

        if isinstance(value, dict):
            if not value:
                return False
            return any(self._is_non_empty(v) for v in value.values())

        if isinstance(value, list):
            return any(self._is_non_empty(v) for v in value)

        return True
