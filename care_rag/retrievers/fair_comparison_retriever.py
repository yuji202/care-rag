from __future__ import annotations

from typing import Any

from ..schemas import QuestionInput, QueryPlan, RawHit
from .condition_filter import ConditionFilter


class FairComparisonRetriever:
    def __init__(
        self,
        graph_store,
        condition_filter: ConditionFilter | None = None,
        limit: int = 50,
        supplementary_limit: int = 200,
    ):
        self.graph_store = graph_store
        self.condition_filter = condition_filter or ConditionFilter()
        self.limit = limit
        self.supplementary_limit = supplementary_limit

    def retrieve(
        self,
        question: QuestionInput,
        query_plan: QueryPlan,
    ) -> list[RawHit]:
        if query_plan.task_type != "fair_comparison":
            return []

        conditions = dict(query_plan.conditions or {})

        judge_feedback = conditions.pop("_judge_feedback", None)
        is_supplementary_round = bool(judge_feedback)

        limit = self.supplementary_limit if is_supplementary_round else self.limit

        rows = self.graph_store.find_fair_comparison_candidates(
            gas_system=conditions.get("gas_system"),
            metric=conditions.get("metric") or conditions.get("performance_metric"),
            method=conditions.get("method") or conditions.get("measurement_method"),
            limit=limit,
            targeted=is_supplementary_round,
        )

        hits: list[RawHit] = []

        for row in rows:
            record_conditions = self._extract_record_conditions(row)

            match_result = self.condition_filter.match(
                record_conditions=record_conditions,
                target_conditions=conditions,
            )

            publication = row.get("publication")

            if not publication and row.get("performance_record_id"):
                publication = self.graph_store.find_publication_for_performance_record(
                    row["performance_record_id"]
                )

            content = {
                "material": self._node_name(row.get("material")),
                "performance_record": row.get("performance_record"),
                "metric": self._extract_metric(row),
                "value": self._extract_value(row.get("metric_node")),
                "unit": self._extract_unit(row.get("metric_node")),
                "record_conditions": record_conditions,
                "target_conditions": conditions,
                "match_result": {
                    "is_comparable": match_result.is_comparable,
                    "score": match_result.score,
                    "missing": match_result.missing,
                    "mismatched": match_result.mismatched,
                    "matched": match_result.matched,
                    "reason": match_result.reason,
                },
                "publication": publication,
                "evidence": self._extract_evidence_span(row.get("performance_record")),
            }

            hits.append(
                RawHit(
                    retriever="fair_comparison_retriever",
                    content=content,
                    score=match_result.score,
                    metadata={
                        "is_comparable": match_result.is_comparable,
                        "is_supplementary_round": is_supplementary_round,
                        "performance_record_id": row.get("performance_record_id"),
                    },
                )
            )

        hits.sort(
            key=lambda hit: (
                bool(hit.metadata.get("is_comparable", False)),
                hit.score or 0.0,
                self._safe_float(hit.content.get("value")),
            ),
            reverse=True,
        )

        return hits

    def _extract_record_conditions(
        self,
        row: dict[str, Any],
    ) -> dict[str, Any]:
        gas_system = self._node_name(row.get("gas_system"))

        if not gas_system:
            gas_system = self._join_gas_names(row.get("measured_gases"))

        return {
            "gas_system": gas_system,
            "temperature": self._numeric_node_value(row.get("temperature")),
            "pressure": self._numeric_node_value(row.get("pressure")),
            "feed_composition": self._node_name(row.get("feed_composition")),
            "method": self._node_name(row.get("method")),
        }

    def _join_gas_names(
        self,
        gases: Any,
    ) -> str | None:
        if not gases:
            return None

        names = []

        if isinstance(gases, list):
            for gas in gases:
                name = self._node_name(gas)
                if name:
                    names.append(name)
        else:
            name = self._node_name(gases)
            if name:
                names.append(name)

        if not names:
            return None

        return "/".join(sorted(set(names)))

    def _node_name(
        self,
        node: Any,
    ) -> str | None:
        if not node:
            return None

        if isinstance(node, dict):
            return (
                node.get("canonical_name")
                or node.get("name")
                or node.get("title")
                or node.get("text")
                or node.get("label")
            )

        return str(node)

    def _numeric_node_value(
        self,
        node: Any,
    ) -> str | None:
        if not node:
            return None

        if isinstance(node, dict):
            numeric_value = node.get("numeric_value")
            unit = node.get("unit")

            if numeric_value is not None and unit:
                return f"{numeric_value} {unit}"

            if numeric_value is not None:
                return str(numeric_value)

            return (
                node.get("name")
                or node.get("text")
                or node.get("label")
            )

        return str(node)

    def _extract_metric(
        self,
        row: dict[str, Any],
    ) -> str | None:
        metric_labels = row.get("metric_labels")
        metric_node = row.get("metric_node")

        if metric_labels:
            labels = [
                label for label in metric_labels
                if label not in {"Entity", "Node"}
            ]

            if labels:
                if "Selectivity" in labels:
                    return "Selectivity"
                return labels[0]

        if isinstance(metric_node, dict):
            return (
                metric_node.get("name")
                or metric_node.get("text")
                or metric_node.get("label")
            )

        return None

    def _extract_value(
        self,
        metric_node: Any,
    ) -> str | None:
        if not isinstance(metric_node, dict):
            return None

        value = metric_node.get("value")

        if value is None:
            value = metric_node.get("numeric_value")

        if value is None:
            return None

        return str(value)

    def _extract_unit(
        self,
        metric_node: Any,
    ) -> str | None:
        if not isinstance(metric_node, dict):
            return None

        unit = metric_node.get("unit")

        if unit is None:
            return None

        return str(unit)

    def _extract_evidence_span(
        self,
        performance_record: Any,
    ) -> str | None:
        if not isinstance(performance_record, dict):
            return None

        return (
            performance_record.get("text")
            or performance_record.get("evidence_span")
            or performance_record.get("raw_text")
            or performance_record.get("sentence")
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
