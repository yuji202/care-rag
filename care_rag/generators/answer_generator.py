from __future__ import annotations

from typing import Any

from ..schemas import (
    QuestionInput,
    EvidenceItem,
    JudgeDecision,
    EvidenceBundle,
)


class AnswerGenerator:
    """Render final answers from evidence approved by the judge."""

    def __init__(
        self,
        max_evidence_items: int = 10,
        evidence_span_max_chars: int = 220,
    ):
        self.max_evidence_items = max_evidence_items
        self.evidence_span_max_chars = evidence_span_max_chars

    def generate(
        self,
        question: QuestionInput,
        approved_evidence: list[EvidenceItem],
        answer_constraints: list[str] | None = None,
        judge_decision: JudgeDecision | None = None,
        evidence_bundle: EvidenceBundle | None = None,
    ) -> str:
        if not approved_evidence:
            return self._generate_insufficient_answer(
                question=question,
                judge_decision=judge_decision,
                evidence_bundle=evidence_bundle,
            )

        if question.task_type == "fair_comparison":
            return self._generate_fair_comparison_answer(
                question=question,
                approved_evidence=approved_evidence,
                answer_constraints=answer_constraints,
            )

        if question.task_type == "fact_qa":
            return self._generate_fact_qa_answer(
                question=question,
                approved_evidence=approved_evidence,
                answer_constraints=answer_constraints,
            )

        if question.task_type == "strategy_recommendation":
            return self._generate_strategy_answer(
                question=question,
                approved_evidence=approved_evidence,
                answer_constraints=answer_constraints,
            )

        return self._generate_generic_answer(
            question=question,
            approved_evidence=approved_evidence,
            answer_constraints=answer_constraints,
        )

    def _generate_insufficient_answer(
        self,
        question: QuestionInput,
        judge_decision: JudgeDecision | None,
        evidence_bundle: EvidenceBundle | None,
    ) -> str:
        lines = []

        lines.append("The available evidence is insufficient for a reliable answer.")

        if question.task_type == "fair_comparison":
            lines.append(
                "No performance records were found that match the requested gas "
                "system, temperature, pressure, feed composition, and measurement "
                "method, so CARE-RAG will not rank materials across incomparable "
                "conditions."
            )

        if judge_decision is not None:
            if judge_decision.reason:
                lines.append(f"Evidence judge reason: {judge_decision.reason}")

            if judge_decision.missing_evidence:
                compact_missing = self._compact_missing_evidence(
                    judge_decision.missing_evidence
                )
                lines.append(f"Missing or mismatched evidence: {', '.join(compact_missing)}.")

        if evidence_bundle is not None:
            coverage = evidence_bundle.coverage_report or {}
            n_items = coverage.get("n_items")
            n_comparable = coverage.get("n_comparable_items")

            if n_items is not None and n_comparable is not None:
                lines.append(
                    f"The retrieval round found {n_items} evidence items, "
                    f"including {n_comparable} strictly comparable items."
                )

        lines.append(
            "For a follow-up retrieval, constrain gas system, pressure, "
            "temperature, feed composition, and measurement method, and keep "
            "publication metadata plus evidence spans."
        )

        return "\n".join(lines)

    def _generate_fair_comparison_answer(
        self,
        question: QuestionInput,
        approved_evidence: list[EvidenceItem],
        answer_constraints: list[str] | None,
    ) -> str:
        ranked = self._sort_by_numeric_value(approved_evidence)
        ranked = ranked[: self.max_evidence_items]

        best = ranked[0]

        auto_group = self._get_auto_condition_group(ranked)

        lines = []

        if auto_group:
            lines.append(
                "The question did not specify all operating conditions, so "
                "CARE-RAG first formed a condition-consistent evidence group "
                "instead of making a global ranking."
            )
            lines.append(
                "The selected comparable evidence group is: "
                f"{self._format_auto_group(auto_group)}."
            )
            lines.append(
                "The ranking below is valid only inside that condition group; "
                "it is not a global ranking across all operating conditions."
            )
        else:
            lines.append("CARE-RAG found approved, strictly comparable evidence for a fair comparison.")

        lines.append(
            f"Within the approved evidence, the best-performing material is "
            f"{best.material}: {best.metric} = "
            f"{self._format_value_unit(best.value, best.unit)}."
        )

        condition_text = self._format_conditions(best.conditions)
        if condition_text:
            lines.append(f"Matched conditions: {condition_text}.")

        pub_text = self._format_publication(best.publication)
        if pub_text:
            lines.append(f"Source publication: {pub_text}.")

        lines.append("")
        lines.append("Comparable evidence ranking:")

        for i, item in enumerate(ranked, start=1):
            lines.append(
                f"{i}. {item.material}: "
                f"{item.metric} = {self._format_value_unit(item.value, item.unit)}; "
                f"conditions: {self._format_conditions(item.conditions)}; "
                f"source: {self._format_publication(item.publication)}."
            )

        evidence_lines = self._format_evidence_spans(ranked)
        if evidence_lines:
            lines.append("")
            lines.append("Evidence spans:")
            lines.extend(evidence_lines)

        if answer_constraints:
            lines.append("")
            lines.append("Answer constraints:")
            for constraint in answer_constraints:
                lines.append(f"- {constraint}")

        return "\n".join(lines)

    def _get_auto_condition_group(
        self,
        items: list[EvidenceItem],
    ) -> dict[str, Any] | None:
        for item in items:
            group = item.metadata.get("auto_condition_group")
            if group:
                return group

        return None

    def _format_auto_group(
        self,
        group: dict[str, Any],
    ) -> str:
        conditions = group.get("normalized_conditions", {}) or {}

        parts = []

        if conditions.get("gas_system"):
            parts.append(f"gas system={conditions['gas_system']}")

        if conditions.get("feed_composition"):
            parts.append(f"feed composition={conditions['feed_composition']}")

        if conditions.get("temperature"):
            parts.append(f"temperature={conditions['temperature']}")

        if conditions.get("pressure"):
            parts.append(f"pressure={conditions['pressure']}")

        if conditions.get("method"):
            parts.append(f"method={conditions['method']}")

        if group.get("group_size"):
            parts.append(f"group size={group['group_size']}")

        return ", ".join(parts)

    def _generate_fact_qa_answer(
        self,
        question: QuestionInput,
        approved_evidence: list[EvidenceItem],
        answer_constraints: list[str] | None,
    ) -> str:
        items = approved_evidence[: self.max_evidence_items]

        lines = []
        lines.append("Answer based on approved evidence:")

        for i, item in enumerate(items, start=1):
            value_text = self._format_value_unit(item.value, item.unit)

            parts = []
            if item.material:
                parts.append(f"material: {item.material}")
            if item.metric:
                parts.append(f"metric: {item.metric}")
            if value_text:
                parts.append(f"value: {value_text}")

            condition_text = self._format_conditions(item.conditions)
            if condition_text:
                parts.append(f"conditions: {condition_text}")

            pub_text = self._format_publication(item.publication)
            if pub_text:
                parts.append(f"source: {pub_text}")

            lines.append(f"{i}. " + "; ".join(parts) + ".")

        evidence_lines = self._format_evidence_spans(items)
        if evidence_lines:
            lines.append("")
            lines.append("Evidence spans:")
            lines.extend(evidence_lines)

        return "\n".join(lines)

    def _generate_strategy_answer(
        self,
        question: QuestionInput,
        approved_evidence: list[EvidenceItem],
        answer_constraints: list[str] | None,
    ) -> str:
        items = approved_evidence[: self.max_evidence_items]

        lines = []
        lines.append("Strategy-related evidence based on approved evidence:")

        for i, item in enumerate(items, start=1):
            pub_text = self._format_publication(item.publication)
            span = self._shorten(item.evidence_span)

            lines.append(
                f"{i}. material/object: {item.material or 'not specified'}; "
                f"metric/evidence type: {item.metric or 'not specified'}; "
                f"source: {pub_text or 'not specified'}."
            )

            if span:
                lines.append(f"   evidence: {span}")

        lines.append(
            "These items are evidence-bounded strategy clues only; do not infer "
            "beyond the approved evidence."
        )

        return "\n".join(lines)

    def _generate_generic_answer(
        self,
        question: QuestionInput,
        approved_evidence: list[EvidenceItem],
        answer_constraints: list[str] | None,
    ) -> str:
        items = approved_evidence[: self.max_evidence_items]

        lines = []
        lines.append("Result based on approved evidence:")

        for i, item in enumerate(items, start=1):
            lines.append(
                f"{i}. {item.material or 'Unknown material'}; "
                f"{item.metric or 'Unknown metric'} = "
                f"{self._format_value_unit(item.value, item.unit)}; "
                f"conditions: {self._format_conditions(item.conditions)}; "
                f"source: {self._format_publication(item.publication)}."
            )

        return "\n".join(lines)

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

    def _format_value_unit(
        self,
        value: Any,
        unit: Any,
    ) -> str:
        if value is None:
            return "not provided"

        if unit:
            return f"{value} {unit}"

        return str(value)

    def _format_conditions(
        self,
        conditions: dict[str, Any] | None,
    ) -> str:
        if not conditions:
            return ""

        order = [
            "gas_system",
            "temperature",
            "pressure",
            "feed_composition",
            "method",
        ]

        labels = {
            "gas_system": "gas system",
            "temperature": "temperature",
            "pressure": "pressure",
            "feed_composition": "feed composition",
            "method": "method",
        }

        parts = []

        for key in order:
            value = conditions.get(key)
            if value:
                parts.append(f"{labels[key]}={value}")

        return ", ".join(parts)

    def _format_publication(
        self,
        publication: dict[str, Any] | None,
    ) -> str:
        if not publication:
            return ""

        title = publication.get("title")
        doi = publication.get("doi")
        year = publication.get("year")
        journal = publication.get("journal")

        parts = []

        if title:
            parts.append(str(title))

        if journal:
            parts.append(str(journal))

        if year:
            parts.append(str(year))

        if doi:
            parts.append(f"DOI: {doi}")

        return "; ".join(parts)

    def _format_evidence_spans(
        self,
        items: list[EvidenceItem],
    ) -> list[str]:
        lines = []

        for i, item in enumerate(items, start=1):
            span = self._shorten(item.evidence_span)
            if not span:
                continue

            material = item.material or f"Evidence {i}"
            lines.append(f"{i}. {material}: {span}")

        return lines

    def _shorten(
        self,
        text: str | None,
    ) -> str | None:
        if not text:
            return None

        text = " ".join(str(text).split())

        if len(text) <= self.evidence_span_max_chars:
            return text

        return text[: self.evidence_span_max_chars].rstrip() + "..."

    def _compact_missing_evidence(
        self,
        missing_evidence: list[str],
    ) -> list[str]:
        if not missing_evidence:
            return []

        # 去掉过长的 comparable_xxx 列表，只保留最有用的信息
        compact = []

        for item in missing_evidence:
            if item.startswith("comparable_") and item != "comparable_evidence":
                continue
            compact.append(item)

        return compact
