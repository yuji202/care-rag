from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass
class ConditionMatchResult:
    is_comparable: bool
    score: float
    missing: list[str]
    mismatched: list[str]
    matched: list[str]
    reason: str


class ConditionFilter:
    def __init__(
        self,
        temperature_tolerance_k: float = 5.0,
        pressure_tolerance_bar: float = 0.15,
        require_method_match: bool = True,
        require_pressure_match: bool = True,
        require_temperature_match: bool = True,
        require_feed_composition_match: bool = True,
        allow_multicomponent_gas_superset: bool = False,
    ):
        self.temperature_tolerance_k = temperature_tolerance_k
        self.pressure_tolerance_bar = pressure_tolerance_bar
        self.require_method_match = require_method_match
        self.require_pressure_match = require_pressure_match
        self.require_temperature_match = require_temperature_match
        self.require_feed_composition_match = require_feed_composition_match
        self.allow_multicomponent_gas_superset = allow_multicomponent_gas_superset

    def match(
        self,
        record_conditions: dict,
        target_conditions: dict,
    ) -> ConditionMatchResult:
        matched: list[str] = []
        missing: list[str] = []
        mismatched: list[str] = []

        target_gas_system = target_conditions.get("gas_system")
        record_gas_system = record_conditions.get("gas_system")

        if target_gas_system:
            gas_ok, gas_reason = self._match_gas_system(
                record_gas_system=record_gas_system,
                target_gas_system=target_gas_system,
            )

            if gas_ok:
                matched.append("gas_system")
            else:
                if not record_gas_system:
                    missing.append("gas_system")
                else:
                    mismatched.append("gas_system")
        else:
            gas_reason = "No target gas system specified."

        target_feed = target_conditions.get("feed_composition")
        record_feed = record_conditions.get("feed_composition")

        if target_feed:
            feed_ok, feed_reason = self._match_feed_composition(
                record_value=record_feed,
                target_value=target_feed,
            )

            if feed_ok:
                matched.append("feed_composition")
            else:
                if not record_feed:
                    missing.append("feed_composition")
                else:
                    mismatched.append("feed_composition")
        else:
            feed_reason = "No target feed composition specified."

        target_method = target_conditions.get("method")
        record_method = record_conditions.get("method")

        if target_method:
            method_ok = self._match_text_field(
                record_value=record_method,
                target_value=target_method,
            )

            if method_ok:
                matched.append("method")
            else:
                if not record_method:
                    missing.append("method")
                else:
                    mismatched.append("method")

        target_temperature = target_conditions.get("temperature")
        record_temperature = record_conditions.get("temperature")

        if target_temperature:
            temperature_ok = self._match_temperature(
                record_value=record_temperature,
                target_value=target_temperature,
            )

            if temperature_ok:
                matched.append("temperature")
            else:
                if not record_temperature:
                    missing.append("temperature")
                else:
                    mismatched.append("temperature")

        target_pressure = target_conditions.get("pressure")
        record_pressure = record_conditions.get("pressure")

        if target_pressure:
            pressure_ok = self._match_pressure(
                record_value=record_pressure,
                target_value=target_pressure,
            )

            if pressure_ok:
                matched.append("pressure")
            else:
                if not record_pressure:
                    missing.append("pressure")
                else:
                    mismatched.append("pressure")

        required_fields: list[str] = []

        if target_gas_system:
            required_fields.append("gas_system")

        if self.require_feed_composition_match and target_feed:
            required_fields.append("feed_composition")

        if self.require_method_match and target_method:
            required_fields.append("method")

        if self.require_temperature_match and target_temperature:
            required_fields.append("temperature")

        if self.require_pressure_match and target_pressure:
            required_fields.append("pressure")

        is_comparable = all(field in matched for field in required_fields)

        if required_fields:
            score = len([field for field in matched if field in required_fields]) / len(required_fields)
        else:
            score = 1.0

        reason = (
            f"Missing={missing}; "
            f"mismatched={mismatched}; "
            f"matched={matched}; "
            f"gas_reason={gas_reason}; "
            f"feed_reason={feed_reason}"
        )

        return ConditionMatchResult(
            is_comparable=is_comparable,
            score=score,
            missing=missing,
            mismatched=mismatched,
            matched=matched,
            reason=reason,
        )

    def _match_gas_system(
        self,
        record_gas_system: str | None,
        target_gas_system: str | None,
    ) -> tuple[bool, str]:
        if not target_gas_system:
            return True, "No target gas system specified."

        if not record_gas_system:
            return False, "Record gas system is missing."

        target_gases = self._extract_gas_set(target_gas_system)
        record_gases = self._extract_gas_set(record_gas_system)

        if not target_gases:
            return True, "Target gas system cannot be parsed, skip strict gas matching."

        if not record_gases:
            return False, f"Record gas system cannot be parsed: {record_gas_system}"

        if len(target_gases) == 1:
            if record_gases == target_gases:
                return True, "Single-gas system exactly matched."

            return (
                False,
                f"Single-gas mismatch: target={sorted(target_gases)}, "
                f"record={sorted(record_gases)}",
            )

        if not target_gases.issubset(record_gases):
            return (
                False,
                "Target gases are not fully contained in record gases: "
                f"target={sorted(target_gases)}, record={sorted(record_gases)}",
            )

        if not self.allow_multicomponent_gas_superset:
            if record_gases != target_gases:
                return (
                    False,
                    "Gas system is not exactly matched: "
                    f"target={sorted(target_gases)}, record={sorted(record_gases)}",
                )

        return True, "Gas system matched."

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

    def _match_feed_composition(
        self,
        record_value: str | None,
        target_value: str | None,
    ) -> tuple[bool, str]:
        if not target_value:
            return True, "No target feed composition specified."

        if not record_value:
            return False, "Record feed composition is missing."

        record_pair = self._parse_feed_composition(record_value)
        target_pair = self._parse_feed_composition(target_value)

        if record_pair is None or target_pair is None:
            text_ok = self._match_text_field(record_value, target_value)
            if text_ok:
                return True, "Feed composition matched by normalized text."

            return (
                False,
                f"Feed composition cannot be matched: target={target_value}, record={record_value}",
            )

        if record_pair == target_pair:
            return True, "Feed composition matched."

        return (
            False,
            f"Feed composition mismatch: target={target_pair}, record={record_pair}",
        )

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

    def _match_text_field(
        self,
        record_value: str | None,
        target_value: str | None,
    ) -> bool:
        if not target_value:
            return True

        if not record_value:
            return False

        record_norm = self._normalize_text(record_value)
        target_norm = self._normalize_text(target_value)

        if record_norm == target_norm:
            return True

        if target_norm in record_norm:
            return True

        if record_norm in target_norm:
            return True

        return False

    def _normalize_text(
        self,
        text: str | None,
    ) -> str:
        if text is None:
            return ""

        text = str(text).strip().lower()
        text = text.replace("_", " ")
        text = text.replace("-", " ")
        text = text.replace(":", "/")
        text = re.sub(r"\s+", " ", text)

        return text

    def _match_temperature(
        self,
        record_value: str | None,
        target_value: str | None,
    ) -> bool:
        if not target_value:
            return True

        if not record_value:
            return False

        record_k = self._parse_temperature_k(record_value)
        target_k = self._parse_temperature_k(target_value)

        if record_k is None or target_k is None:
            return self._match_text_field(record_value, target_value)

        return abs(record_k - target_k) <= self.temperature_tolerance_k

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

    def _match_pressure(
        self,
        record_value: str | None,
        target_value: str | None,
    ) -> bool:
        if not target_value:
            return True

        if not record_value:
            return False

        record_bar = self._parse_pressure_bar(record_value)
        target_bar = self._parse_pressure_bar(target_value)

        if record_bar is None or target_bar is None:
            return self._match_text_field(record_value, target_value)

        return abs(record_bar - target_bar) <= self.pressure_tolerance_bar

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
