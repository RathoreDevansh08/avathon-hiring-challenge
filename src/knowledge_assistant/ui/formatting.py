"""Pure text helpers for result cards and the agent timeline. No streamlit import."""

import html
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from knowledge_assistant.agent_workflow import NodeName, RunView
from knowledge_assistant.retrieval import Category, MatchInfo, Role

_PLURAL: dict[Role, str] = {Role.ATTENDEE: "attendees", Role.RECIPIENT: "recipients"}


def people_summary(people: Mapping[Role, Sequence[str]], *, max_names: int = 2) -> str:
    """ "organizer Priya · 4 attendees": names for small roles, a count for big ones."""
    parts: list[str] = []
    for role, names in people.items():
        if not names:
            continue
        if len(names) <= max_names:
            parts.append(f"{role.value.replace('_', ' ')} {', '.join(names)}")
        else:
            plural = _PLURAL.get(role, f"{role.value.replace('_', ' ')}s")
            parts.append(f"{len(names)} {plural}")
    return " · ".join(parts)


def match_explainer(match: MatchInfo) -> str:
    """Why a document matched: "matched: text 0.42 + semantic 0.81 + graph via … · rerank 0.90"."""
    signals: list[str] = []
    if match.fts_rank is not None:
        signals.append(f"text {match.fts_rank:.2f}")
    if match.vector_sim is not None:
        signals.append(f"semantic {match.vector_sim:.2f}")
    if match.graph_path:
        signals.append(f"graph via {match.graph_path}")
    elif match.graph_anchor:
        signals.append(f"graph anchored on {match.graph_anchor}")
    text = "matched: " + " + ".join(signals) if signals else "matched: filters only"
    if match.rerank is not None:
        text += f" · rerank {match.rerank:.2f}"
    return text


_MD_SPECIAL = re.compile(r"([\\`*_{}\[\]<>()#+\-.!|~$])")
_HIGHLIGHT = re.compile(r"<(b|mark|strong)>(.*?)</\1>", re.IGNORECASE | re.DOTALL)
_TAG = re.compile(r"<[^>]+>")


def escape_markdown(text: str) -> str:
    return _MD_SPECIAL.sub(r"\\\1", text)


def snippet_markdown(snippet: str) -> str:
    """Render a search snippet safely: highlight markers become bold, other markup is dropped."""
    out: list[str] = []
    pos = 0
    for m in _HIGHLIGHT.finditer(snippet):
        out.append(escape_markdown(html.unescape(_TAG.sub("", snippet[pos : m.start()]))))
        inner = escape_markdown(html.unescape(_TAG.sub("", m.group(2)))).strip()
        if inner:
            out.append(f"**{inner}**")
        pos = m.end()
    out.append(escape_markdown(html.unescape(_TAG.sub("", snippet[pos:]))))
    return "".join(out).replace("\n", " ")


def format_ms(ms: float) -> str:
    return f"{ms:.0f} ms" if ms < 1000 else f"{ms / 1000:.1f} s"


# --- agent timeline ----------------------------------------------------------------------------

StepStatus = Literal["done", "review", "running", "pending", "skipped", "failed"]

PIPELINE: tuple[NodeName, ...] = (
    "guardrail",
    "understand_query",
    "select_configs",
    "collaboration_agent",
    "enterprise_agent",
    "knowledge_agent",
    "merge_rerank",
    "synthesize",
    "verify",
)
CATEGORY_NODE: dict[NodeName, Category] = {
    "collaboration_agent": Category.COLLABORATION,
    "enterprise_agent": Category.ENTERPRISE,
    "knowledge_agent": Category.KNOWLEDGE,
}
# The node after which each HITL interrupt fires.
INTERRUPT_NODE: dict[str, NodeName] = {
    "plan": "understand_query",
    "sources": "merge_rerank",
    "answer": "verify",
}
NODE_LABELS: dict[NodeName, str] = {
    "guardrail": "Scope guardrail",
    "refuse": "Refused",
    "understand_query": "Understand query",
    "select_configs": "Configure category agents",
    "collaboration_agent": "Collaboration agent",
    "enterprise_agent": "Enterprise agent",
    "knowledge_agent": "Knowledge agent",
    "merge_rerank": "Merge + rerank sources",
    "synthesize": "Synthesize answer",
    "verify": "Verify citations",
}
STATUS_ICONS: dict[StepStatus, str] = {
    "done": "✅",
    "review": "⏸️",
    "running": "⏳",
    "pending": "⚪",
    "skipped": "➖",
    "failed": "❌",
}


@dataclass(frozen=True)
class TimelineRow:
    node: NodeName
    status: StepStatus
    latency_ms: float | None
    summary: str
    step_index: int | None  # index into run.steps, when the node has run


def timeline(run: RunView) -> list[TimelineRow]:
    """The fixed pipeline with each node's status, using the latest step recorded per node."""
    latest: dict[str, int] = {}
    for i, step in enumerate(run.steps):
        latest[step.node] = i
    nodes: list[NodeName] = list(PIPELINE)
    if "refuse" in latest:
        nodes = ["guardrail", "refuse"]
    review_node = INTERRUPT_NODE.get(run.pending.point) if run.pending else None
    rows: list[TimelineRow] = []
    first_open = True
    for node in nodes:
        idx = latest.get(node)
        if idx is not None:
            step = run.steps[idx]
            status: StepStatus = "review" if node == review_node else "done"
            rows.append(TimelineRow(node, status, step.latency_ms, step.summary, idx))
            continue
        category = CATEGORY_NODE.get(node)
        if category is not None and run.categories and category not in run.categories:
            rows.append(TimelineRow(node, "skipped", None, "not selected", None))
            continue
        if first_open and run.state == "running":
            status = "running"
        elif first_open and run.state == "failed":
            status = "failed"
        else:
            status = "pending"
        first_open = False
        rows.append(TimelineRow(node, status, None, "", None))
    return rows


_CITATION = re.compile(r"\[(\d+)\]")


def cited_numbers(answer: str) -> list[int]:
    """Citation numbers in the order they first appear in the answer."""
    return list(dict.fromkeys(int(n) for n in _CITATION.findall(answer)))
