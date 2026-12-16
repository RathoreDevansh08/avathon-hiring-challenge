"""Pure ranking functions: fusion, aggregation, decay, demotion (spec/SPEC-retrieval.md).

No I/O here, so every rule is unit-testable without services.
"""

import math
from collections.abc import Iterable, Mapping, Sequence

from knowledge_assistant.ingestion import LinkType

RRF_K = 60
HOP_DECAY = 0.5
SUPERSEDED_FACTOR = 0.5
SUPERNODE_DEGREE = 50
EXPANSION_SEEDS = 5
EXPANSION_MAX_HOPS = 2
SEMANTIC_OVERFETCH = 4
RERANK_POOL_MIN = 30

# Edge weights for graph expansion (SPEC-retrieval "Graph expansion").
SHARED_ENTITY = "SHARED_ENTITY"
SHARED_TOPIC = "SHARED_TOPIC"
EDGE_WEIGHTS: dict[str, float] = {
    LinkType.REFERENCES: 1.0,
    LinkType.ATTACHED: 1.0,
    LinkType.CLOSES: 1.0,
    LinkType.IMPLEMENTS: 1.0,
    LinkType.DISCUSSES: 0.9,
    LinkType.FOLLOWS_UP: 0.9,
    LinkType.IN_THREAD: 0.9,
    LinkType.NEXT_IN_SERIES: 0.9,
    SHARED_ENTITY: 0.8,
    LinkType.SIMILAR_TO: 0.7,
    SHARED_TOPIC: 0.6,
}
# Link types without an explicit weight in the spec (REPLY_TO, SUPERSEDES) are thread/version
# structure; they count like IN_THREAD.
DEFAULT_EDGE_WEIGHT = 0.9


def reciprocal_rank_fusion[K](
    rankings: Sequence[Sequence[K]], *, k: int = RRF_K
) -> list[tuple[K, float]]:
    """Fuse ranked id lists; higher score = better. Ties break on the id. Pure, deterministic."""
    scores: dict[K, float] = {}
    for ranking in rankings:
        seen: set[K] = set()
        for item in ranking:
            if item in seen:
                continue
            seen.add(item)
            rank = len(seen)  # duplicates do not push later items down
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda pair: (-pair[1], str(pair[0])))


def max_by_key[K](pairs: Iterable[tuple[K, float]]) -> dict[K, float]:
    """Aggregate scores per key with max (chunk -> doc: doc score = best chunk score)."""
    best: dict[K, float] = {}
    for key, score in pairs:
        if key not in best or score > best[key]:
            best[key] = score
    return best


def ranked[K](scores: Mapping[K, float]) -> list[K]:
    """Keys by descending score, ties broken on the key."""
    return [key for key, _ in sorted(scores.items(), key=lambda kv: (-kv[1], str(kv[0])))]


def cosine_similarity_from_distance(distance: float) -> float:
    """pgvector `<=>` returns cosine distance in [0, 2]."""
    return 1.0 - distance


def idf_topic_weight(degree: int) -> float:
    """`1 / log(1 + degree)`, capped at 1 so rare topics never outweigh a direct link."""
    if degree <= 1:
        return 1.0
    return min(1.0, 1.0 / math.log(1.0 + degree))


def edge_weight(rel_type: str, *, topic_degree: int | None = None) -> float:
    base = EDGE_WEIGHTS.get(rel_type, DEFAULT_EDGE_WEIGHT)
    if rel_type == SHARED_TOPIC:
        return base * idf_topic_weight(topic_degree or 0)
    return base


def path_weight(weights: Sequence[float]) -> float:
    """A multi-hop path is as strong as the product of its edges."""
    product = 1.0
    for weight in weights:
        product *= weight
    return product


def expansion_score(seed_score: float, hops: int, weight: float) -> float:
    """Neighbor score = seed score x 0.5^hops x edge weight."""
    return seed_score * (HOP_DECAY**hops) * weight


def is_supernode(degree: int | None) -> bool:
    return degree is not None and degree > SUPERNODE_DEGREE


def demote(score: float, factor: float = SUPERSEDED_FACTOR) -> float:
    """Lower a score by `factor`, also for negative scores (cross-encoder logits can be < 0)."""
    return score * factor if score >= 0 else score / factor


def demote_superseded(
    scores: Mapping[str, float], supersedes: Iterable[tuple[str, str]]
) -> dict[str, float]:
    """Demote `old` (x0.5) for each `(new, old)` SUPERSEDES pair where both docs are candidates."""
    result = dict(scores)
    demoted: set[str] = set()
    for new, old in supersedes:
        if new in scores and old in scores and old not in demoted:
            result[old] = demote(result[old])
            demoted.add(old)
    return result


def rerank_pool_size(k: int) -> int:
    """Cross-encoder pool: the top max(3k, 30) chunks."""
    return max(3 * k, RERANK_POOL_MIN)


def overfetch(k: int) -> int:
    return k * SEMANTIC_OVERFETCH


def format_path(nodes: Sequence[str], rels: Sequence[tuple[str, bool]]) -> str:
    """Render a path for explainability.

    `nodes[i]` and `nodes[i+1]` are joined by `rels[i] = (type, forward)`, where `forward` means
    the relationship points from `nodes[i]` to `nodes[i+1]`:
    `format_path(["Voltix", "ENT-CON-003"], [("PARTY", False)])`
    -> "Voltix <- PARTY <- ENT-CON-003".
    """
    if len(rels) != max(len(nodes) - 1, 0):
        raise ValueError("a path with n nodes has n-1 relationships")
    parts = [nodes[0]] if nodes else []
    for (rel, forward), node in zip(rels, nodes[1:], strict=True):
        arrow = f" -> {rel} -> " if forward else f" <- {rel} <- "
        parts.append(arrow + node)
    return "".join(parts)
