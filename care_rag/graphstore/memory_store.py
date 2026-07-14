from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from .base import GraphStore


class MemoryGraphStore(GraphStore):
    """JSON-backed graph-store adapter used by the local example."""

    def __init__(self, records: list[dict[str, Any]] | None = None):
        self.records = records or []
        self._records_by_id = {
            str(record.get("id")): record
            for record in self.records
            if record.get("id") is not None
        }

    @classmethod
    def from_json(cls, path: str | Path) -> "MemoryGraphStore":
        with Path(path).open("r", encoding="utf-8") as f:
            records = json.load(f)

        if not isinstance(records, list):
            raise ValueError("Record file must contain a JSON array.")

        return cls(records=records)

    def get_schema(self) -> dict[str, Any]:
        return {
            "labels": [
                "MOF_Material",
                "Performance_Record",
                "Metric",
                "Gas_System",
                "Temperature",
                "Pressure",
                "Feed_Composition",
                "Measurement_Method",
                "Publication",
            ],
            "relationship_types": [
                "HAS_PERFORMANCE_RECORD",
                "HAS_METRIC_TYPE",
                "UNDER_GAS_SYSTEM",
                "HAS_FEED_COMPOSITION",
                "UNDER_TEMPERATURE",
                "UNDER_PRESSURE",
                "MEASURED_BY",
                "REPORTED_IN",
            ],
            "property_keys": [
                "name",
                "value",
                "unit",
                "text",
                "title",
                "doi",
                "year",
                "journal",
            ],
            "backend": "memory",
            "record_count": len(self.records),
        }

    def run_cypher(
        self,
        query: str,
        params: dict[str, Any] | None = None,
        database: str | None = None,
    ) -> list[dict[str, Any]]:
        raise NotImplementedError(
            "MemoryGraphStore does not execute Cypher. Use "
            "find_fair_comparison_candidates for local JSON records."
        )

    def close(self) -> None:
        return None

    def find_fair_comparison_candidates(
        self,
        gas_system: str | None = None,
        metric: str | None = None,
        method: str | None = None,
        limit: int = 200,
        targeted: bool = False,
    ) -> list[dict[str, Any]]:
        rows = [self._record_to_row(record, gas_system, metric, method) for record in self.records]

        if metric:
            metric_norm = self._normalize_text(metric)
            rows = [
                row for row in rows
                if metric_norm in self._normalize_text(row["metric_node"].get("name"))
            ]

        rows.sort(
            key=lambda row: (
                row.get("gas_score", 0),
                row.get("method_score", 0),
                row.get("temperature_present_score", 0),
                row.get("pressure_present_score", 0),
                row.get("metric_score", 0),
                self._safe_float(row.get("metric_node", {}).get("value")),
            ),
            reverse=True,
        )

        return rows[:limit]

    def find_publication_for_performance_record(
        self,
        performance_record_id: str,
    ) -> dict[str, Any] | None:
        record = self._records_by_id.get(str(performance_record_id))
        if not record:
            return None
        publication = record.get("publication")
        return publication if isinstance(publication, dict) else None

    def _record_to_row(
        self,
        record: dict[str, Any],
        target_gas_system: str | None,
        target_metric: str | None,
        target_method: str | None,
    ) -> dict[str, Any]:
        conditions = record.get("conditions") or {}
        publication = record.get("publication") if isinstance(record.get("publication"), dict) else {}
        record_id = str(record.get("id") or "")
        metric = str(record.get("metric") or "")
        gas_system = conditions.get("gas_system")
        method = conditions.get("method")

        return {
            "performance_record_id": record_id,
            "material": self._node(record.get("material")),
            "performance_record": {
                "id": record_id,
                "text": record.get("evidence"),
            },
            "metric_node": {
                "name": metric,
                "value": record.get("value"),
                "numeric_value": record.get("value"),
                "unit": record.get("unit"),
            },
            "metric_labels": ["Metric", metric] if metric else ["Metric"],
            "gas_system": self._node(gas_system),
            "measured_gases": [
                self._node(gas)
                for gas in self._split_gases(gas_system)
            ],
            "temperature": self._node(conditions.get("temperature")),
            "pressure": self._node(conditions.get("pressure")),
            "feed_composition": self._node(conditions.get("feed_composition")),
            "method": self._node(method),
            "publication": publication,
            "publication_count": 1 if publication else 0,
            "metric_score": self._contains_score(metric, target_metric),
            "gas_score": self._gas_score(gas_system, target_gas_system),
            "method_score": self._contains_score(method, target_method),
            "temperature_present_score": 1 if conditions.get("temperature") else 0,
            "pressure_present_score": 1 if conditions.get("pressure") else 0,
        }

    def _node(self, value: Any) -> dict[str, Any] | None:
        if value is None or value == "":
            return None
        return {"name": str(value), "text": str(value)}

    def _split_gases(self, gas_system: Any) -> list[str]:
        if not gas_system:
            return []
        return [
            part.strip()
            for part in re.split(r"[/,;+]| and ", str(gas_system), flags=re.IGNORECASE)
            if part.strip()
        ]

    def _gas_score(self, record_value: Any, target_value: Any) -> int:
        if not target_value:
            return 0

        record_gases = {self._normalize_gas(gas) for gas in self._split_gases(record_value)}
        target_gases = {self._normalize_gas(gas) for gas in self._split_gases(target_value)}

        if record_gases and record_gases == target_gases:
            return 2

        if record_gases and target_gases and record_gases.intersection(target_gases):
            return 1

        return 0

    def _contains_score(self, record_value: Any, target_value: Any) -> int:
        if not target_value:
            return 0

        record_norm = self._normalize_text(record_value)
        target_norm = self._normalize_text(target_value)

        if not record_norm or not target_norm:
            return 0

        if record_norm == target_norm:
            return 2

        if target_norm in record_norm or record_norm in target_norm:
            return 1

        return 0

    def _normalize_text(self, value: Any) -> str:
        if value is None:
            return ""
        return re.sub(r"\s+", " ", str(value).strip().lower())

    def _normalize_gas(self, value: Any) -> str:
        return str(value or "").strip().upper().replace(" ", "")

    def _safe_float(self, value: Any) -> float:
        try:
            return float(str(value).replace(",", ""))
        except Exception:
            return float("-inf")
