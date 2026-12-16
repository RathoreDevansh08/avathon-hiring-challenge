"""Demo targets from SPEC-evaluation, evaluated on the target retrieval variant.

Lighter scope (user decision 2026-12-15): the ablation is `hybrid` vs `hybrid+graph`, so targets
that the spec states for `hybrid+graph+rerank` are checked on `hybrid+graph`. Ingestion and graph
targets (extraction recall, entity resolution, link recall) are not measured by this module.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from knowledge_assistant.evaluation.models import RetrievalVariant

TARGET_VARIANT: RetrievalVariant = "hybrid+graph"


@dataclass(frozen=True)
class Target:
    metric: str
    op: Literal[">=", "<="]
    threshold: float

    def met(self, value: float | None) -> bool:
        """A missing (unmeasured) metric never counts as met."""
        if value is None:
            return False
        return value >= self.threshold if self.op == ">=" else value <= self.threshold

    def describe(self) -> str:
        return f"{self.op} {self.threshold:g}"


TARGETS: tuple[Target, ...] = (
    Target("precision@5", ">=", 0.60),
    Target("recall@10", ">=", 0.80),
    Target("mrr", ">=", 0.70),
    Target("faithfulness", ">=", 0.90),
    Target("key_fact_recall", ">=", 0.80),
    Target("refusal_accuracy", ">=", 0.90),
    Target("false_refusal_rate", "<=", 0.05),
    Target("acl_violations", "<=", 0.0),
    Target("filter_extraction_f1", ">=", 0.80),
)

NOT_MEASURED_HERE: tuple[str, ...] = (
    "extraction recall (decisions + action items) >= 0.75",
    "entity resolution accuracy >= 0.90",
    "link recall (system / mention-derived) >= 0.95 / >= 0.80",
)


def target_variant(variants: Sequence[str]) -> str:
    """`hybrid+graph` when evaluated, otherwise the last variant in the run."""
    if TARGET_VARIANT in variants:
        return TARGET_VARIANT
    if not variants:
        raise ValueError("no variants")
    return variants[-1]


def evaluate_targets(metrics_by_variant: Mapping[str, Mapping[str, float]]) -> dict[str, bool]:
    """Pass/fail per target metric on the target variant."""
    if not metrics_by_variant:
        return {target.metric: False for target in TARGETS}
    variant_metrics = metrics_by_variant[target_variant(list(metrics_by_variant))]
    return {target.metric: target.met(variant_metrics.get(target.metric)) for target in TARGETS}
