from __future__ import annotations

import re
from typing import Any

from .base import QueryPlanner
from ..schemas import QuestionInput, QueryPlan


class RuleBasedQueryPlanner(QueryPlanner):
    def plan(
        self,
        question: QuestionInput,
        schema: dict[str, Any],
        previous_evidence=None,
        judge_feedback=None,
    ) -> QueryPlan:
        text = question.question

        task_type = question.task_type or self._infer_task_type(text)

        if task_type == "fair_comparison":
            return self._plan_fair_comparison(text, task_type)

        if task_type == "fact_qa":
            return self._plan_fact_qa(text, task_type)

        if task_type == "strategy_recommendation":
            return self._plan_strategy(text, task_type)

        return QueryPlan(
            task_type=task_type,
            entities={},
            conditions={},
            query_paths=[],
            required_evidence=[],
            answer_constraints=[],
        )

    def _infer_task_type(self, text: str) -> str:
        lower = text.lower()

        if any(word in lower for word in ["best", "highest", "compare", "selectivity"]):
            return "fair_comparison"

        if any(word in lower for word in ["strategy", "improve", "recommend", "stability"]):
            return "strategy_recommendation"

        return "fact_qa"

    def _plan_fair_comparison(
        self,
        text: str,
        task_type: str,
    ) -> QueryPlan:
        gas_system = self._extract_gas_system(text)
        temperature = self._extract_temperature(text)
        pressure = self._extract_pressure(text)
        method = self._extract_method(text)
        metric = self._extract_metric(text)
        feed_composition = self._extract_feed_composition(text)

        conditions = {
            "gas_system": gas_system,
            "metric": metric,
            "temperature": temperature,
            "pressure": pressure,
            "method": method,
            "feed_composition": feed_composition,
        }

        entities = {
            "gases": gas_system.split("/") if gas_system else [],
            "metrics": [metric] if metric else [],
            "methods": [method] if method else [],
        }

        return QueryPlan(
            task_type="fair_comparison",
            entities=entities,
            conditions=conditions,
            query_paths=[
                {
                    "path_id": "task2_performance_record_path",
                    "start_type": "MOF_Material",
                    "relations": [
                        "HAS_PERFORMANCE_RECORD",
                        "HAS_METRIC_TYPE",
                        "UNDER_GAS_SYSTEM",
                        "UNDER_TEMPERATURE",
                        "UNDER_PRESSURE",
                        "MEASURED_BY",
                        "REPORTED_IN",
                    ],
                    "target_type": "Performance_Record",
                    "purpose": "retrieve condition-matched performance records for fair comparison",
                }
            ],
            required_evidence=[
                "material",
                "metric",
                "value",
                "gas_system",
                "feed_composition",
                "temperature",
                "pressure",
                "method",
                "publication",
                "evidence_span",
            ],
            answer_constraints=[
                "Only compare records under matched gas system, temperature, pressure, and method.",
                "Do not use rejected evidence for final ranking.",
                "If no comparable evidence is available, state that evidence is insufficient.",
                "If operating conditions are underspecified, automatically form condition-consistent evidence groups and rank only within the selected group.",
            ],
        )

    def _plan_fact_qa(
        self,
        text: str,
        task_type: str,
    ) -> QueryPlan:
        return QueryPlan(
            task_type="fact_qa",
            entities={},
            conditions={},
            query_paths=[],
            required_evidence=[
                "material",
                "metric",
                "value",
                "publication",
                "evidence_span",
            ],
            answer_constraints=[
                "Answer only using approved evidence.",
            ],
        )

    def _plan_strategy(
        self,
        text: str,
        task_type: str,
    ) -> QueryPlan:
        return QueryPlan(
            task_type="strategy_recommendation",
            entities={},
            conditions={},
            query_paths=[],
            required_evidence=[
                "material",
                "evidence_span",
                "publication",
            ],
            answer_constraints=[
                "Only use approved analogy or strategy evidence.",
            ],
        )

    def _extract_gas_system(self, text: str) -> str | None:
        gases = [
            "CO2", "CH4", "N2", "O2", "H2", "CO",
            "C2H2", "C2H4", "C2H6",
            "Xe", "Kr", "SF6", "H2S", "SO2",
        ]

        escaped = "|".join(sorted(gases, key=len, reverse=True))

        pair_pattern = rf"({escaped})\s*/\s*({escaped})"
        match = re.search(pair_pattern, text, flags=re.IGNORECASE)

        if match:
            return f"{match.group(1).upper()}/{match.group(2).upper()}"

        found = []
        for gas in gases:
            if re.search(rf"\b{re.escape(gas)}\b", text, flags=re.IGNORECASE):
                found.append(gas.upper())

        if len(found) >= 2:
            return "/".join(found[:2])

        if len(found) == 1:
            return found[0]

        return None

    def _extract_temperature(self, text: str) -> str | None:
        match = re.search(
            r"(\d+(?:\.\d+)?)\s*(K|°C|℃|Celsius|C)\b",
            text,
            flags=re.IGNORECASE,
        )

        if not match:
            return None

        value = match.group(1)
        unit = match.group(2)

        if unit.lower() in {"c", "celsius", "℃"}:
            unit = "°C"

        return f"{value} {unit}"

    def _extract_pressure(self, text: str) -> str | None:
        match = re.search(
            r"(\d+(?:\.\d+)?)\s*(bar|kPa|MPa|Pa|atm)\b",
            text,
            flags=re.IGNORECASE,
        )

        if not match:
            return None

        return f"{match.group(1)} {match.group(2)}"

    def _extract_method(self, text: str) -> str | None:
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

        return None

    def _extract_metric(self, text: str) -> str | None:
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

        return None
    
    def _extract_feed_composition(self, text: str) -> str | None:
        lower = text.lower()

        if "equimolar" in lower:
            return "50/50"

        match = re.search(
            r"(\d+(?:\.\d+)?)\s*[:/]\s*(\d+(?:\.\d+)?)(?:\s*(?:vol%|v/v|mol/mol|molar))?",
            text,
            flags=re.IGNORECASE,
        )

        if match:
            return f"{match.group(1)}/{match.group(2)}"

        return None
