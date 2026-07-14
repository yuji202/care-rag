from __future__ import annotations

import hashlib
from typing import Any

from ..schemas import (
    QuestionInput,
    QueryPlan,
    RawHit,
    EvidenceItem,
    EvidenceBundle,
)
from .normalizer import EvidenceNormalizer


class EvidenceBuilder:
    def __init__(self, normalizer: EvidenceNormalizer | None = None):
        self.normalizer = normalizer or EvidenceNormalizer()

    def build(
        self,
        question: QuestionInput,
        query_plan: QueryPlan,
        raw_hits: list[RawHit],
    ) -> EvidenceBundle:
        items: list[EvidenceItem] = []

        for hit in raw_hits:
            item = self._raw_hit_to_evidence_item(hit)
            if item is not None:
                items.append(item)

        items = self._deduplicate(items)
        items = self._sort_items(items)

        coverage_report = self._build_coverage_report(
            query_plan=query_plan,
            evidence_items=items,
        )

        warnings = self._build_warnings(
            query_plan=query_plan,
            evidence_items=items,
            coverage_report=coverage_report,
        )

        return EvidenceBundle(
            items=items,
            coverage_report=coverage_report,
            warnings=warnings,
        )

    def _raw_hit_to_evidence_item(self, hit: RawHit) -> EvidenceItem | None:
        content = hit.content or {}

        material = self.normalizer.normalize_text(content.get("material"))
        metric = self.normalizer.normalize_text(content.get("metric"))
        value = self.normalizer.normalize_value(content.get("value"))
        unit = self.normalizer.normalize_unit(content.get("unit"))

        conditions = self.normalizer.normalize_conditions(
            content.get("record_conditions") or content.get("conditions")
        )

        publication = self.normalizer.normalize_publication(
            content.get("publication")
        )

        evidence_span = self.normalizer.normalize_evidence_span(
            content.get("evidence")
        )

        match_result = content.get("match_result", {})

        evidence_id = self._make_evidence_id(
            material=material,
            metric=metric,
            value=value,
            unit=unit,
            conditions=conditions,
            source=hit.retriever,
        )

        return EvidenceItem(
            evidence_id=evidence_id,
            material=material,
            metric=metric,
            value=value,
            unit=unit,
            conditions=conditions,
            publication=publication,
            evidence_span=evidence_span,
            source=hit.retriever,
            score=hit.score,
            metadata={
                "match_result": match_result,
                "is_comparable": bool(hit.metadata.get("is_comparable", False)),
                "raw_content_keys": list(content.keys()),
            },
        )

    def _make_evidence_id(
        self,
        material: str | None,
        metric: str | None,
        value: str | None,
        unit: str | None,
        conditions: dict[str, Any],
        source: str | None,
    ) -> str:
        key = {
            "material": material,
            "metric": metric,
            "value": value,
            "unit": unit,
            "conditions": conditions,
            "source": source,
        }

        text = repr(key).encode("utf-8")
        digest = hashlib.md5(text).hexdigest()[:12]
        return f"ev_{digest}"

    def _deduplicate(
        self,
        items: list[EvidenceItem],
    ) -> list[EvidenceItem]:
        seen = set()
        deduped: list[EvidenceItem] = []

        for item in items:
            if item.evidence_id in seen:
                continue

            seen.add(item.evidence_id)
            deduped.append(item)

        return deduped

    def _sort_items(
        self,
        items: list[EvidenceItem],
    ) -> list[EvidenceItem]:
        return sorted(
            items,
            key=lambda item: (
                bool(item.metadata.get("is_comparable", False)),
                item.score or 0.0,
                self._safe_float(item.value),
            ),
            reverse=True,
        )

    def _safe_float(
        self,
        value: str | None,
    ) -> float:
        if value is None:
            return float("-inf")

        try:
            return float(str(value).replace(",", ""))
        except Exception:
            return float("-inf")

    def _build_coverage_report(
        self,
        query_plan: QueryPlan,
        evidence_items: list[EvidenceItem],
    ) -> dict[str, Any]:
        required = query_plan.required_evidence or []

        comparable_items = [
            item
            for item in evidence_items
            if item.metadata.get("is_comparable")
        ]

        rejected_items = [
            item
            for item in evidence_items
            if not item.metadata.get("is_comparable")
        ]

        field_coverage = {
            field: self._has_field(evidence_items, field)
            for field in required
        }

        comparable_field_coverage = {
            field: self._has_field(comparable_items, field)
            for field in required
        }

        missing_fields = [
            field
            for field, covered in field_coverage.items()
            if not covered
        ]

        comparable_missing_fields = [
            field
            for field, covered in comparable_field_coverage.items()
            if not covered
        ]

        return {
            "n_items": len(evidence_items),
            "n_comparable_items": len(comparable_items),
            "n_rejected_items": len(rejected_items),
            "required_evidence": required,
            "field_coverage": field_coverage,
            "comparable_field_coverage": comparable_field_coverage,
            "missing_fields": missing_fields,
            "comparable_missing_fields": comparable_missing_fields,
            "has_evidence": len(evidence_items) > 0,
            "has_comparable_evidence": len(comparable_items) > 0,
        }

    def _has_field(
        self,
        evidence_items: list[EvidenceItem],
        field: str,
    ) -> bool:
        for item in evidence_items:
            value = self._get_field_value(item, field)
            if self._is_non_empty(value):
                return True

        return False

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

        if field == "source":
            return item.source

        if field in {"evidence", "evidence_span", "span"}:
            return item.evidence_span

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
            # publication={} 应该视为 False
            if not value:
                return False

            # publication={'title': None, 'doi': None, ...} 也应该视为 False
            return any(self._is_non_empty(v) for v in value.values())

        if isinstance(value, list):
            return any(self._is_non_empty(v) for v in value)

        return True

    def _build_warnings(
        self,
        query_plan: QueryPlan,
        evidence_items: list[EvidenceItem],
        coverage_report: dict[str, Any],
    ) -> list[str]:
        warnings: list[str] = []

        if not evidence_items:
            warnings.append("No evidence items were built from raw hits.")
            return warnings

        if not coverage_report.get("has_comparable_evidence"):
            warnings.append("No comparable evidence was found.")

        missing_fields = coverage_report.get("missing_fields", [])
        if missing_fields:
            warnings.append(
                f"All retrieved evidence is missing required fields: {missing_fields}"
            )

        comparable_missing_fields = coverage_report.get(
            "comparable_missing_fields", []
        )
        if comparable_missing_fields:
            warnings.append(
                "Comparable evidence is missing required fields: "
                f"{comparable_missing_fields}"
            )

        return warnings
