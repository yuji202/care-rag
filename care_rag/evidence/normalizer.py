from __future__ import annotations

import re
from typing import Any


class EvidenceNormalizer:
    def normalize_text(self, value: Any) -> str | None:
        if value is None:
            return None

        text = str(value).strip()
        if not text:
            return None

        return re.sub(r"\s+", " ", text)

    def normalize_node_name(self, node: Any) -> str | None:
        if node is None:
            return None

        if isinstance(node, dict):
            value = (
                node.get("canonical_name")
                or node.get("name")
                or node.get("label")
                or node.get("title")
                or node.get("id")
            )
            return self.normalize_text(value)

        return self.normalize_text(node)

    def normalize_value(self, value: Any) -> str | None:
        if value is None:
            return None

        if isinstance(value, float):
            return f"{value:g}"

        if isinstance(value, int):
            return str(value)

        return self.normalize_text(value)

    def normalize_unit(self, unit: Any) -> str | None:
        if unit is None:
            return None

        text = self.normalize_text(unit)
        if not text:
            return None

        return (
            text.replace("m2/g", "m²/g")
            .replace("m^2/g", "m²/g")
            .replace("cm3/g", "cm³/g")
            .replace("cm^3/g", "cm³/g")
        )

    def normalize_conditions(self, conditions: dict[str, Any] | None) -> dict[str, Any]:
        conditions = conditions or {}

        return {
            "gas_system": self.normalize_text(conditions.get("gas_system")),
            "temperature": self.normalize_text(conditions.get("temperature")),
            "pressure": self.normalize_text(conditions.get("pressure")),
            "feed_composition": self.normalize_text(conditions.get("feed_composition")),
            "method": self.normalize_text(conditions.get("method")),
        }

    def normalize_publication(self, publication: Any) -> dict[str, Any]:
        if not publication:
            return {}

        if not isinstance(publication, dict):
            return {"raw": self.normalize_text(publication)}

        return {
            "title": self.normalize_text(publication.get("title")),
            "doi": self.normalize_text(publication.get("doi")),
            "year": self.normalize_value(publication.get("year")),
            "journal": self.normalize_text(publication.get("journal")),
            "document_type": self.normalize_text(publication.get("document_type")),
            "authors": self.normalize_text(publication.get("authors")),
        }
    
    def normalize_evidence_span(self, evidence: Any) -> str | None:
        if not evidence:
            return None

        if isinstance(evidence, dict):
            return (
                self.normalize_text(evidence.get("text"))
                or self.normalize_text(evidence.get("span"))
                or self.normalize_text(evidence.get("evidence_span"))
                or self.normalize_text(evidence.get("content"))
            )

        return self.normalize_text(evidence)
