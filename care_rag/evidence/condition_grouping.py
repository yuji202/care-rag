from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass, field
from typing import Any

from ..schemas import EvidenceItem


@dataclass
class ConditionGroup:
    group_id: str
    group_key: tuple[Any, ...]
    items: list[EvidenceItem]
    normalized_conditions: dict[str, Any]
    group_size: int
    completeness_score: float
    best_value: float
    score: float
    reason: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "group_id": self.group_id,
            "normalized_conditions": self.normalized_conditions,
            "group_size": self.group_size,
            "completeness_score": self.completeness_score,
            "best_value": self.best_value,
            "score": self.score,
            "reason": self.reason,
        }


class ConditionGroupBuilder:
    """
    Build condition-consistent comparison groups for underspecified fair-comparison queries.

    Records are grouped by gas system, feed composition, temperature bucket,
    pressure bucket, and method. The selected group is the most complete,
    largest, and strongest available comparison set.
    """

    def __init__(
        self,
        min_group_size: int = 2,
        require_known_feed_composition: bool = True,
        require_known_temperature: bool = True,
        require_known_pressure: bool = True,
        require_known_method: bool = True,
    ):
        self.min_group_size = min_group_size
        self.require_known_feed_composition = require_known_feed_composition
        self.require_known_temperature = require_known_temperature
        self.require_known_pressure = require_known_pressure
        self.require_known_method = require_known_method

    def build_and_select(
        self,
        evidence_items: list[EvidenceItem],
        target_conditions: dict[str, Any],
    ) -> tuple[list[ConditionGroup], ConditionGroup | None]:
        groups = self.build_groups(
            evidence_items=evidence_items,
            target_conditions=target_conditions,
        )

        if not groups:
            return [], None

        selected = sorted(
            groups,
            key=lambda g: (
                g.completeness_score,
                g.group_size,
                g.best_value,
            ),
            reverse=True,
        )[0]

        return groups, selected

    def build_groups(
        self,
        evidence_items: list[EvidenceItem],
        target_conditions: dict[str, Any],
    ) -> list[ConditionGroup]:
        grouped: dict[tuple[Any, ...], list[EvidenceItem]] = {}

        target_gas_system = target_conditions.get("gas_system")
        target_gases = self._extract_gas_set(target_gas_system)

        for item in evidence_items:
            if not self._has_basic_required_fields(item):
                continue

            conditions = item.conditions or {}

            record_gas_system = conditions.get("gas_system")
            record_gases = self._extract_gas_set(record_gas_system)

            if target_gases and record_gases != target_gases:
                continue

            gas_key = "/".join(sorted(record_gases)) if record_gases else None
            feed_key = self._canonical_feed_composition(
                conditions.get("feed_composition")
            )
            temperature_key = self._canonical_temperature(
                conditions.get("temperature")
            )
            pressure_key = self._canonical_pressure(
                conditions.get("pressure")
            )
            method_key = self._canonical_method(
                conditions.get("method")
            )

            if self.require_known_feed_composition and not feed_key:
                continue

            if self.require_known_temperature and not temperature_key:
                continue

            if self.require_known_pressure and not pressure_key:
                continue

            if self.require_known_method and not method_key:
                continue

            group_key = (
                gas_key,
                feed_key,
                temperature_key,
                pressure_key,
                method_key,
            )

            grouped.setdefault(group_key, []).append(item)

        groups: list[ConditionGroup] = []

        for group_key, items in grouped.items():
            if len(items) < self.min_group_size:
                continue

            group = self._make_group(
                group_key=group_key,
                items=items,
            )
            groups.append(group)

        return groups

    def _make_group(
        self,
        group_key: tuple[Any, ...],
        items: list[EvidenceItem],
    ) -> ConditionGroup:
        gas_key, feed_key, temperature_key, pressure_key, method_key = group_key

        normalized_conditions = {
            "gas_system": gas_key,
            "feed_composition": feed_key,
            "temperature": temperature_key,
            "pressure": pressure_key,
            "method": method_key,
        }

        completeness_fields = [
            gas_key,
            feed_key,
            temperature_key,
            pressure_key,
            method_key,
        ]

        completeness_score = sum(
            1 for value in completeness_fields if value
        ) / len(completeness_fields)

        best_value = max(
            self._safe_float(item.value)
            for item in items
        )

        # 综合考虑完整性、组大小和该组内最好性能。
        score = (
            completeness_score * 100.0
            + len(items) * 10.0
            + math.log10(max(best_value, 1.0))
        )

        group_id = self._make_group_id(group_key)

        reason = (
            f"Auto-comparison group with gas_system={gas_key}, "
            f"feed_composition={feed_key}, temperature={temperature_key}, "
            f"pressure={pressure_key}, method={method_key}, "
            f"group_size={len(items)}."
        )

        return ConditionGroup(
            group_id=group_id,
            group_key=group_key,
            items=items,
            normalized_conditions=normalized_conditions,
            group_size=len(items),
            completeness_score=completeness_score,
            best_value=best_value,
            score=score,
            reason=reason,
        )

    def _has_basic_required_fields(
        self,
        item: EvidenceItem,
    ) -> bool:
        if not item.material:
            return False

        if not item.metric:
            return False

        if item.value is None:
            return False

        if not item.publication:
            return False

        if not item.evidence_span:
            return False

        return True

    def _make_group_id(
        self,
        group_key: tuple[Any, ...],
    ) -> str:
        text = repr(group_key).encode("utf-8")
        digest = hashlib.md5(text).hexdigest()[:10]
        return f"cg_{digest}"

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

    def _extract_gas_set(
        self,
        text: str | None,
    ) -> set[str]:
        if not text:
            return set()

        normalized = self._normalize_gas_text(text)

        known_gases = [
            "C2H2",
            "C2H4",
            "C2H6",
            "C3H6",
            "C3H8",
            "CO2",
            "CH4",
            "H2S",
            "SO2",
            "SF6",
            "N2",
            "O2",
            "H2",
            "CO",
            "XE",
            "KR",
            "AR",
            "HE",
        ]

        gases: set[str] = set()

        for gas in sorted(known_gases, key=len, reverse=True):
            pattern = rf"(?<![A-Z0-9]){gas}(?![A-Z0-9])"
            if re.search(pattern, normalized):
                gases.add(gas)

        return gases

    def _normalize_gas_text(
        self,
        text: str,
    ) -> str:
        text = str(text)

        replacements = {
            "₂": "2",
            "₃": "3",
            "₄": "4",
            "₆": "6",
            "₈": "8",
            "–": "-",
            "—": "-",
            "−": "-",
            "／": "/",
            "\\": "/",
        }

        for old, new in replacements.items():
            text = text.replace(old, new)

        text = text.upper()
        text = re.sub(r"\s+", "", text)
        text = text.replace("-", "/")
        text = text.replace(":", "/")

        return text

    def _canonical_feed_composition(
        self,
        value: str | None,
    ) -> str | None:
        pair = self._parse_feed_composition(value)

        if pair is None:
            return None

        a, b = pair

        return f"{self._fmt_number(a)}/{self._fmt_number(b)}"

    def _parse_feed_composition(
        self,
        value: str | None,
    ) -> tuple[float, float] | None:
        if not value:
            return None

        text = str(value).strip().lower()

        replacements = {
            "equimolar": "50/50",
            "equalmolar": "50/50",
            "equal molar": "50/50",
            "v/v": "",
            "vol%": "",
            "vol.%": "",
            "volume": "",
            "mol/mol": "",
            "molar": "",
            "(": "",
            ")": "",
            "[": "",
            "]": "",
            "%": "",
        }

        for old, new in replacements.items():
            text = text.replace(old, new)

        text = text.replace(":", "/")
        text = text.replace("-", "/")
        text = re.sub(r"\s+", "", text)

        match = re.search(
            r"(\d+(?:\.\d+)?)\s*/\s*(\d+(?:\.\d+)?)",
            text,
        )

        if not match:
            return None

        a = float(match.group(1))
        b = float(match.group(2))

        total = a + b
        if total <= 0:
            return None

        a_pct = round(a / total * 100, 3)
        b_pct = round(b / total * 100, 3)

        return (a_pct, b_pct)

    def _canonical_temperature(
        self,
        value: str | int | float | None,
    ) -> str | None:
        temperature_k = self._parse_temperature_k(value)

        if temperature_k is None:
            return None

        # 常见室温组：293-303 K 都归为约 298 K。
        if 293.0 <= temperature_k <= 303.0:
            return "≈298 K"

        # 其他温度按 5 K 桶归一化。
        bucket = round(temperature_k / 5.0) * 5

        return f"≈{self._fmt_number(bucket)} K"

    def _parse_temperature_k(
        self,
        value: str | int | float | None,
    ) -> float | None:
        if value is None:
            return None

        text = str(value).strip()
        text = text.replace("℃", "°C")
        text = text.replace("Celsius", "°C")
        text = text.replace("celsius", "°C")

        match = re.search(
            r"(-?\d+(?:\.\d+)?)\s*(K|°C|C)\b",
            text,
            flags=re.IGNORECASE,
        )

        if not match:
            try:
                return float(text)
            except Exception:
                return None

        number = float(match.group(1))
        unit = match.group(2).lower()

        if unit == "k":
            return number

        if unit in {"°c", "c"}:
            return number + 273.15

        return None

    def _canonical_pressure(
        self,
        value: str | int | float | None,
    ) -> str | None:
        pressure_bar = self._parse_pressure_bar(value)

        if pressure_bar is None:
            return None

        # 0.85-1.15 bar 都视作约 1 bar。
        if 0.85 <= pressure_bar <= 1.15:
            return "≈1 bar"

        return f"≈{self._fmt_number(round(pressure_bar, 3))} bar"

    def _parse_pressure_bar(
        self,
        value: str | int | float | None,
    ) -> float | None:
        if value is None:
            return None

        text = str(value).strip()
        text = text.replace(" ", "")

        match = re.search(
            r"(-?\d+(?:\.\d+)?)(bar|kpa|mpa|pa|atm)\b",
            text,
            flags=re.IGNORECASE,
        )

        if not match:
            try:
                return float(text)
            except Exception:
                return None

        number = float(match.group(1))
        unit = match.group(2).lower()

        if unit == "bar":
            return number

        if unit == "kpa":
            return number / 100.0

        if unit == "mpa":
            return number * 10.0

        if unit == "pa":
            return number / 100000.0

        if unit == "atm":
            return number * 1.01325

        return None

    def _canonical_method(
        self,
        value: str | None,
    ) -> str | None:
        if not value:
            return None

        text = str(value).lower()

        if "iast" in text:
            return "IAST"

        if "breakthrough" in text:
            return "breakthrough"

        if "gcmc" in text:
            return "GCMC"

        if "simulation" in text:
            return "simulation"

        if "experiment" in text or "experimental" in text:
            return "experimental"

        return re.sub(r"\s+", " ", str(value).strip())

    def _fmt_number(
        self,
        value: float,
    ) -> str:
        if abs(value - round(value)) < 1e-6:
            return str(int(round(value)))

        return str(value)
