from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal


TaskType = Literal[
    "fact_qa",
    "fair_comparison",
    "strategy_recommendation",
]


@dataclass
class QuestionInput:
    question_id: str
    question: str
    task_type: TaskType | None = None
    options: dict[str, str] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class QueryPlan:
    task_type: TaskType
    entities: dict[str, list[str]] = field(default_factory=dict)
    conditions: dict[str, Any] = field(default_factory=dict)
    query_paths: list[dict[str, Any]] = field(default_factory=list)
    required_evidence: list[str] = field(default_factory=list)
    answer_constraints: list[str] = field(default_factory=list)


@dataclass
class RawHit:
    retriever: str
    content: dict[str, Any]
    score: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class EvidenceItem:
    evidence_id: str
    material: str | None = None
    metric: str | None = None
    value: str | None = None
    unit: str | None = None
    conditions: dict[str, Any] = field(default_factory=dict)
    publication: dict[str, Any] = field(default_factory=dict)
    evidence_span: str | None = None
    source: str | None = None
    score: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class EvidenceBundle:
    items: list[EvidenceItem]
    coverage_report: dict[str, Any]
    warnings: list[str] = field(default_factory=list)


@dataclass
class JudgeDecision:
    answerable: bool
    approved_evidence: list[EvidenceItem]
    missing_evidence: list[str] = field(default_factory=list)
    rejected_evidence: list[EvidenceItem] = field(default_factory=list)
    next_query_plan: QueryPlan | None = None
    reason: str = ""


@dataclass
class CAREOutput:
    question_id: str
    answer: str
    query_plan: QueryPlan
    evidence_bundle: EvidenceBundle
    judge_decision: JudgeDecision
    trace: dict[str, Any] = field(default_factory=dict)
