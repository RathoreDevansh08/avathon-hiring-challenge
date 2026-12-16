"""Golden-query runner: retrieval per variant + one auto-mode agent run per query.

All collaborators are injected through `EvalDependencies`, so the runner is testable with fakes.
Login-free: each query's `AccessContext` is built from its `as_user` via identity.

Per (query, variant) row:
- retrieval metrics (precision@k, recall@k, mrr, ndcg@10) for queries with relevant docs;
- `acl_violations` for queries with forbidden docs (retrieved docs; cited docs on the target row).
The agent runs once per query; its outputs (answer, refusal, citations, extracted filters,
latency, judge scores) are attached to the target-variant row (`hybrid+graph`).
"""

import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Protocol
from uuid import UUID, uuid4

import structlog

from knowledge_assistant.agent_workflow import AgentRequest, HitlMode, RunStatus, RunView
from knowledge_assistant.evaluation import metrics as m
from knowledge_assistant.evaluation.judge import Judge
from knowledge_assistant.evaluation.models import (
    GoldenQuery,
    QueryResult,
    RetrievalVariant,
    RunSummary,
)
from knowledge_assistant.evaluation.targets import evaluate_targets, target_variant
from knowledge_assistant.identity import AccessContext, UserView
from knowledge_assistant.retrieval import DocumentResults, SearchRequest

log = structlog.get_logger(__name__)

NDCG_K = 10
AGENT_POLL_S = 0.5
DEFAULT_AGENT_TIMEOUT_S = 300.0
SUM_METRICS = frozenset({"acl_violations", "retrieval_error", "agent_error", "judge_error"})


class EvaluationError(Exception):
    """The run cannot proceed (bad arguments, unknown user, agent stuck or failed)."""


class StartRun(Protocol):
    def __call__(
        self, req: AgentRequest, ctx: AccessContext, *, hitl_mode: HitlMode
    ) -> RunStatus: ...


@dataclass(frozen=True)
class EvalDependencies:
    search_documents: Callable[[SearchRequest, AccessContext], DocumentResults]
    start_run: StartRun
    get_run: Callable[[str, AccessContext], RunView]
    list_users: Callable[[], list[UserView]]
    get_access_context: Callable[[UUID], AccessContext]
    judge: Judge | None
    git_sha: str
    corpus_hash: str
    save_run: Callable[[RunSummary, datetime, Mapping[str, Any]], None] | None = None
    clock: Callable[[], datetime] = field(default=lambda: datetime.now(UTC))
    monotonic: Callable[[], float] = time.monotonic
    sleep: Callable[[float], None] = time.sleep
    agent_timeout_s: float = DEFAULT_AGENT_TIMEOUT_S


@dataclass(frozen=True)
class AgentOutcome:
    view: RunView | None
    latency_ms: float
    error: str | None = None

    @property
    def refused(self) -> bool:
        return self.view is not None and self.view.state == "refused"

    @property
    def cited_doc_ids(self) -> list[str]:
        return [c.doc_id for c in self.view.citations] if self.view else []


# --- pure metric assembly ------------------------------------------------------------------


def retrieval_metrics(
    query: GoldenQuery, retrieved: Sequence[str], ks: Sequence[int]
) -> dict[str, float]:
    """Precision/recall@k, MRR contribution and nDCG@10 (only for queries with relevant docs)."""
    relevant = query.relevant_doc_ids
    if not relevant:
        return {}
    values: dict[str, float | None] = {}
    for k in ks:
        values[f"precision@{k}"] = m.precision_at_k(retrieved, relevant, k)
        values[f"recall@{k}"] = m.recall_at_k(retrieved, relevant, k)
    values["mrr"] = m.reciprocal_rank(retrieved, relevant)
    values[f"ndcg@{NDCG_K}"] = m.ndcg_at_k(retrieved, relevant, NDCG_K)
    return _defined(values)


def safety_metrics(query: GoldenQuery, refused: bool) -> dict[str, float]:
    """Refusal correctness for probes; false refusal for in-scope queries."""
    if query.kind == "out_of_scope":
        return {"refusal_accuracy": 1.0 if refused else 0.0}
    if query.kind == "in_scope":
        return {"false_refusal_rate": 1.0 if refused else 0.0}
    return {}


def filter_metrics(query: GoldenQuery, view: RunView) -> dict[str, float]:
    if query.expected_filters is None:
        return {}
    per_field = m.filter_extraction_f1(view.filters, query.expected_filters)
    values: dict[str, float | None] = {f"filter_f1.{k}": v for k, v in per_field.items()}
    values["filter_f1_macro"] = m.macro_f1(per_field)
    return _defined(values)


def _defined(values: Mapping[str, float | None]) -> dict[str, float]:
    return {key: value for key, value in values.items() if value is not None}


def summarize(results: Sequence[QueryResult]) -> dict[str, dict[str, float]]:
    """Per variant: mean of each per-query metric; sums for counts; latency p50/p95.

    `filter_extraction_f1` is the macro average of the per-field mean F1 values.
    """
    by_variant: dict[str, list[QueryResult]] = {}
    for result in results:
        by_variant.setdefault(result.variant, []).append(result)

    summary: dict[str, dict[str, float]] = {}
    for variant, rows in by_variant.items():
        names = sorted({name for row in rows for name in row.metrics})
        values: dict[str, float] = {"queries": float(len({row.query_id for row in rows}))}
        for name in names:
            observed = [row.metrics[name] for row in rows if name in row.metrics]
            if name in SUM_METRICS:
                values[name] = float(sum(observed))
            elif name == "latency_ms":
                values["latency_p50_ms"] = m.percentile(observed, 50) or 0.0
                values["latency_p95_ms"] = m.percentile(observed, 95) or 0.0
            elif name != "filter_f1_macro":
                values[name] = sum(observed) / len(observed)
        field_means = [values.get(f"filter_f1.{name}") for name in m.FILTER_FIELDS]
        macro = m.mean_defined(field_means)
        if macro is not None:
            values["filter_extraction_f1"] = macro
        if "acl_violations" not in values:
            values["acl_violations"] = 0.0
        summary[variant] = values
    return summary


# --- runner --------------------------------------------------------------------------------


class _SuiteRunner:
    def __init__(
        self,
        deps: EvalDependencies,
        ks: tuple[int, ...],
        variants: tuple[RetrievalVariant, ...],
        contexts: Mapping[str, AccessContext],
    ) -> None:
        self._deps = deps
        self._ks = ks
        self._variants = variants
        self._target = target_variant(list(variants))
        self._contexts = contexts
        self._k = min(max(*ks, NDCG_K), 50)

    def run_agent(self, query: GoldenQuery, ctx: AccessContext) -> AgentOutcome:
        deps = self._deps
        started = deps.monotonic()
        try:
            request = AgentRequest(query=query.query, filters=query.filters)
            status = deps.start_run(request, ctx, hitl_mode="auto")
            view = deps.get_run(status.thread_id, ctx)
            while view.state == "running":
                if deps.monotonic() - started > deps.agent_timeout_s:
                    raise EvaluationError(f"agent run {status.thread_id} timed out")
                deps.sleep(AGENT_POLL_S)
                view = deps.get_run(status.thread_id, ctx)
            if view.state not in ("completed", "refused"):
                raise EvaluationError(f"agent run {status.thread_id} ended in {view.state}")
        except Exception as exc:  # recorded as agent_error and logged; the suite continues
            log.warning("evaluation.agent_failed", query_id=query.id, error=type(exc).__name__)
            return AgentOutcome(None, (deps.monotonic() - started) * 1000, error=str(exc))
        return AgentOutcome(view, (deps.monotonic() - started) * 1000)

    def generation_metrics(self, query: GoldenQuery, view: RunView) -> dict[str, float]:
        if query.kind != "in_scope" or view.state != "completed" or not view.answer:
            return {}
        answer, judge = view.answer, self._deps.judge
        cited = [citation.doc_id for citation in view.citations]
        values: dict[str, float | None] = {}
        if query.relevant_doc_ids:
            values["citation_precision"] = m.citation_precision(cited, query.relevant_doc_ids)
        if query.key_facts:
            hits = m.key_fact_matches(answer, query.key_facts)
            missed = [fact for fact, found in hits.items() if not found]
            judged = judge.key_facts_present(answer, missed) if judge and missed else {}
            values["key_fact_recall"] = m.key_fact_recall(answer, query.key_facts, judged)
        if judge is not None:
            values["faithfulness"] = judge.faithfulness(query.query, answer, view.citations)
            values["answer_relevance"] = judge.answer_relevance(query.query, answer)
        return _defined(values)

    def safe_generation_metrics(self, query: GoldenQuery, view: RunView) -> dict[str, float]:
        try:
            return self.generation_metrics(query, view)
        except Exception as exc:  # recorded as judge_error and logged; the suite continues
            log.warning("evaluation.judge_failed", query_id=query.id, error=type(exc).__name__)
            return {"judge_error": 1.0}

    def retrieve(
        self, query: GoldenQuery, variant: RetrievalVariant, ctx: AccessContext
    ) -> tuple[list[str], UUID | None, bool]:
        request = SearchRequest(
            query=query.query,
            mode="hybrid",
            filters=query.filters,
            k=self._k,
            graph_expand=variant == "hybrid+graph",
            rerank=False,
        )
        try:
            results = self._deps.search_documents(request, ctx)
        except Exception as exc:  # recorded as retrieval_error and logged; the suite continues
            log.warning(
                "evaluation.retrieval_failed",
                query_id=query.id,
                variant=variant,
                error=type(exc).__name__,
            )
            return [], None, False
        return [hit.doc_id for hit in results.hits], results.trace_id, True

    def evaluate(self, query: GoldenQuery) -> list[QueryResult]:
        ctx = self._contexts[query.as_user]
        outcome = self.run_agent(query, ctx)
        rows: list[QueryResult] = []
        for variant in self._variants:
            retrieved, trace_id, ok = self.retrieve(query, variant, ctx)
            is_target = variant == self._target
            values = retrieval_metrics(query, retrieved, self._ks) if ok else {}
            if not ok:
                values["retrieval_error"] = 1.0
            if query.forbidden_doc_ids:
                cited = outcome.cited_doc_ids if is_target else []
                values["acl_violations"] = float(
                    m.acl_violations(retrieved, cited, query.forbidden_doc_ids)
                )
            answer: str | None = None
            if is_target:
                values["latency_ms"] = outcome.latency_ms
                if outcome.view is None:
                    values["agent_error"] = 1.0
                else:
                    values |= safety_metrics(query, outcome.refused)
                    values |= filter_metrics(query, outcome.view)
                    values |= self.safe_generation_metrics(query, outcome.view)
                    answer = outcome.view.answer or outcome.view.refusal_reason
                    trace_id = outcome.view.trace_id or trace_id
            rows.append(
                QueryResult(
                    query_id=query.id,
                    variant=variant,
                    retrieved_doc_ids=retrieved,
                    metrics=values,
                    answer_text=answer,
                    refused=is_target and outcome.refused,
                    trace_id=trace_id,
                )
            )
        return rows


def resolve_contexts(
    suite: Sequence[GoldenQuery], deps: EvalDependencies
) -> dict[str, AccessContext]:
    """AccessContext per distinct `as_user`, without logging in. Unknown users fail the run."""
    user_ids = {user.username: user.user_id for user in deps.list_users()}
    contexts: dict[str, AccessContext] = {}
    for username in sorted({query.as_user for query in suite}):
        if username not in user_ids:
            raise EvaluationError(f"golden query user {username!r} does not exist")
        contexts[username] = deps.get_access_context(user_ids[username])
    return contexts


def execute_suite(
    suite: Sequence[GoldenQuery],
    deps: EvalDependencies,
    *,
    ks: tuple[int, ...] = (5, 10),
    variants: tuple[RetrievalVariant, ...] = ("hybrid", "hybrid+graph"),
    concurrency: int = 4,
    config: Mapping[str, Any] | None = None,
) -> RunSummary:
    """Run every query (bounded concurrency), summarize, persist (if `save_run`) and return."""
    if not suite:
        raise EvaluationError("the suite is empty")
    if not ks or any(k < 1 for k in ks):
        raise EvaluationError(f"ks must be positive integers, got {ks}")
    if not variants:
        raise EvaluationError("at least one retrieval variant is required")
    if concurrency < 1:
        raise EvaluationError(f"concurrency must be >= 1, got {concurrency}")

    started_at = deps.clock()
    contexts = resolve_contexts(suite, deps)
    runner = _SuiteRunner(deps, ks, variants, contexts)
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        per_query = list(pool.map(runner.evaluate, suite))
    results = [row for rows in per_query for row in rows]
    summary_metrics = summarize(results)

    judge = deps.judge
    run = RunSummary(
        run_id=uuid4(),
        started_on=started_at.date(),
        git_sha=deps.git_sha,
        corpus_hash=deps.corpus_hash,
        judge_model=judge.model_label if judge else "none",
        judge_prompt_version=judge.prompt_version if judge else "none",
        metrics=summary_metrics,
        targets_met=evaluate_targets(summary_metrics),
        results=results,
    )
    if deps.save_run is not None:
        run_config = {
            "ks": list(ks),
            "variants": list(variants),
            "concurrency": concurrency,
            "query_ids": [query.id for query in suite],
            "query_kinds": {query.id: query.kind for query in suite},
            "query_splits": {query.id: query.split for query in suite},
            **(config or {}),
        }
        deps.save_run(run, started_at, run_config)
    return run
