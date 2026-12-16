"""Resolve free-text names to canonical ids (DATA-MODEL §4 "Resolution").

Order: (1) exact id / email / username, (2) exact alias (case-insensitive), (3) full-text search
on names + aliases within the same type, (4) embedding similarity >= 0.85 within the same type,
(5) otherwise a new provisional entity (people and topics are never invented: unresolved names
are reported instead).

Registries: people = seed users + external contacts; entities = seed `entities.yaml`; topics =
`ingestion/vocabulary.yaml`. The full-text step is injected (`FullTextSearch`), so this module has
no I/O of its own.
"""

import math
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Protocol

import yaml

from knowledge_assistant.ingestion.models import EntityRow, PersonRow, TopicRow
from knowledge_assistant.platform import Embedder
from knowledge_assistant.sample_data import EntityType, SeedData

EMBEDDING_THRESHOLD = 0.85
SIMILAR_MIN_SCORE = 0.6  # suggestions only; resolution itself uses EMBEDDING_THRESHOLD
FULLTEXT_MIN_SCORE = 1.0
FULLTEXT_MARGIN = 1.2  # the best hit must beat the runner-up by this factor
VOCABULARY_PATH = Path(__file__).with_name("vocabulary.yaml")

ENTITY_PREFIX: dict[EntityType, str] = {
    EntityType.PROJECT: "proj",
    EntityType.ORG: "org",
    EntityType.SYSTEM: "sys",
    EntityType.COMPONENT: "comp",
    EntityType.PRODUCT: "prod",
    EntityType.LOCATION: "loc",
}

RegistryKind = Literal["person", "entity", "topic"]
Method = Literal["exact", "alias", "fulltext", "embedding", "provisional"]


class FullTextSearch(Protocol):
    def search(
        self, name: str, *, kind: RegistryKind, type: str | None, limit: int
    ) -> list[tuple[str, float]]:
        """(id, score) hits from the full-text index on names + aliases, best first."""
        ...


@dataclass(frozen=True)
class Resolution:
    id: str
    method: Method
    score: float = 1.0


def key(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().strip(".,;:'\"").lower()


def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-") or "unnamed"


# --- registry rows from seed + vocabulary -----------------------------------------------------


def people_from_seed(seed: SeedData) -> list[PersonRow]:
    rows = [
        PersonRow(
            person_id=f"person:{user.username}",
            display_name=user.display_name,
            username=user.username,
            email=user.email,
            aliases=tuple(dict.fromkeys([*user.aliases, user.display_name.split()[0]])),
            team_id=user.team,
        )
        for user in seed.users
    ]
    rows += [
        PersonRow(
            person_id=contact.id,
            display_name=contact.name,
            email=contact.email,
            aliases=tuple(dict.fromkeys([*contact.aliases, contact.name.split()[0]])),
            is_external=True,
            org_id=contact.org,
        )
        for contact in seed.external_contacts
    ]
    return rows


def entities_from_seed(seed: SeedData) -> list[EntityRow]:
    return [
        EntityRow(entity.id, entity.type.value, entity.name, tuple(entity.aliases))
        for entity in seed.entities
    ]


def load_vocabulary(path: Path = VOCABULARY_PATH) -> list[TopicRow]:
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return [
        TopicRow(str(t["id"]), str(t["label"]), tuple(str(a) for a in t.get("aliases", [])))
        for t in data.get("topics", [])
    ]


# --- registry --------------------------------------------------------------------------------


@dataclass
class _Index:
    """Exact keys and aliases for one kind (or one entity type)."""

    exact: dict[str, str] = field(default_factory=dict)
    alias: dict[str, set[str]] = field(default_factory=dict)
    names: dict[str, list[str]] = field(default_factory=dict)  # id -> all names (for embeddings)

    def add(self, id_: str, exact_keys: Iterable[str], names: Iterable[str]) -> None:
        for exact_key in exact_keys:
            if exact_key:
                self.exact[key(exact_key)] = id_
        all_names = [n for n in names if n and n.strip()]
        self.names[id_] = all_names
        for name in all_names:
            self.alias.setdefault(key(name), set()).add(id_)

    def lookup(self, text: str) -> Resolution | None:
        k = key(text)
        if k in self.exact:
            return Resolution(self.exact[k], "exact")
        ids = self.alias.get(k, set())
        if len(ids) == 1:
            return Resolution(next(iter(ids)), "alias")
        return None


class Registry:
    def __init__(
        self,
        people: Sequence[PersonRow],
        entities: Sequence[EntityRow],
        topics: Sequence[TopicRow],
    ) -> None:
        self.people: dict[str, PersonRow] = {}
        self.entities: dict[str, EntityRow] = {}
        self.topics: dict[str, TopicRow] = {}
        self._people = _Index()
        self._entities: dict[str, _Index] = {}
        self._all_entities = _Index()
        self._topics = _Index()
        for person in people:
            self.add_person(person)
        for entity in entities:
            self.add_entity(entity)
        for topic in topics:
            self.add_topic(topic)

    def add_person(self, person: PersonRow) -> None:
        self.people[person.person_id] = person
        exact = [person.person_id, person.username or "", person.email or ""]
        if person.email:
            exact.append(f"ext:{person.email}")
        if person.person_id.startswith("person:"):
            exact.append(person.person_id.removeprefix("person:"))
        self._people.add(person.person_id, exact, [person.display_name, *person.aliases])

    def add_entity(self, entity: EntityRow) -> None:
        self.entities[entity.entity_id] = entity
        names = [entity.name, *entity.aliases]
        self._entities.setdefault(entity.type, _Index()).add(
            entity.entity_id, [entity.entity_id], names
        )
        self._all_entities.add(entity.entity_id, [entity.entity_id], names)

    def add_topic(self, topic: TopicRow) -> None:
        self.topics[topic.topic_id] = topic
        self._topics.add(topic.topic_id, [topic.topic_id], [topic.label, *topic.aliases])

    def entities_in_text(self, text: str) -> set[str]:
        """Entity ids whose name or alias occurs in `text` as whole words (case-insensitive)."""
        haystack = f" {key(text)} "
        found: set[str] = set()
        for alias, ids in self._all_entities.alias.items():
            if len(alias) >= 3 and re.search(rf"(?<!\w){re.escape(alias)}(?!\w)", haystack):
                found |= ids
        return found

    def index(self, kind: RegistryKind, type_: str | None = None) -> _Index:
        if kind == "person":
            return self._people
        if kind == "topic":
            return self._topics
        if type_ is None:
            return self._all_entities
        return self._entities.setdefault(type_, _Index())


# --- resolver --------------------------------------------------------------------------------


class Resolver:
    def __init__(
        self,
        registry: Registry,
        *,
        fulltext: FullTextSearch | None = None,
        embedder: Embedder | None = None,
        embedding_threshold: float = EMBEDDING_THRESHOLD,
        fulltext_min_score: float = FULLTEXT_MIN_SCORE,
    ) -> None:
        self.registry = registry
        self._fulltext = fulltext
        self._embedder = embedder
        self._embedding_threshold = embedding_threshold
        self._fulltext_min_score = fulltext_min_score
        self._vectors: dict[tuple[str, str | None], list[tuple[str, list[float]]]] = {}
        self.provisional: list[EntityRow] = []

    # people ------------------------------------------------------------------------------

    def resolve_person(self, name: str) -> Resolution | None:
        return self._resolve(name, "person", None)

    def system_person(self, raw: str) -> tuple[str, PersonRow | None]:
        """Canonical id for a sidecar `person` (username, email or `ext:<email>`).

        Sidecars are trusted, so an unknown value still yields an id (plus a new registry row).
        """
        found = self.registry.index("person").lookup(raw)
        if found is not None:
            return found.id, None
        value = raw.strip()
        if value.startswith("ext:") or "@" in value:
            email = value.removeprefix("ext:")
            row = PersonRow(f"ext:{email}", email.split("@")[0], email=email, is_external=True)
        else:
            row = PersonRow(f"person:{value}", value, username=value)
        self.registry.add_person(row)
        return row.person_id, row

    # entities ----------------------------------------------------------------------------

    def resolve_entity(
        self, name: str, type_: EntityType | None, *, create: bool = True
    ) -> tuple[Resolution | None, EntityRow | None]:
        """Returns the resolution and, if one had to be created, the new provisional row."""
        found = self._resolve(name, "entity", type_.value if type_ else None)
        if found is not None or not create or type_ is None or not name.strip():
            return found, None
        row = self._new_provisional(name.strip(), type_)
        return Resolution(row.entity_id, "provisional", 0.0), row

    def _new_provisional(self, name: str, type_: EntityType) -> EntityRow:
        base = f"{ENTITY_PREFIX[type_]}:{slugify(name)}"
        entity_id, n = base, 2
        while entity_id in self.registry.entities:
            entity_id, n = f"{base}-{n}", n + 1
        row = EntityRow(entity_id, type_.value, name, (), provisional=True)
        self.registry.add_entity(row)
        self.provisional.append(row)
        return row

    # topics ------------------------------------------------------------------------------

    def resolve_topic(self, label: str) -> Resolution | None:
        return self._resolve(label, "topic", None)

    def nearest_topic(self, text: str) -> Resolution | None:
        """Best topic by embedding, with no threshold: guarantees every doc gets ≥ 1 topic."""
        hits = self._embedding_hits(text, "topic", None)
        return Resolution(hits[0][0], "embedding", hits[0][1]) if hits else None

    def similar(
        self,
        name: str,
        kind: RegistryKind,
        type_: str | None = None,
        *,
        min_score: float = SIMILAR_MIN_SCORE,
        limit: int = 5,
    ) -> list[tuple[str, float]]:
        """Embedding neighbours of `name` in the registry (for `search_registry` suggestions)."""
        hits = self._embedding_hits(name, kind, type_)
        return [(id_, score) for id_, score in hits if score >= min_score][:limit]

    # shared ------------------------------------------------------------------------------

    def _resolve(self, name: str, kind: RegistryKind, type_: str | None) -> Resolution | None:
        if not name.strip():
            return None
        found = self.registry.index(kind, type_).lookup(name)
        if found is not None:
            return found
        if kind == "entity" and type_ is not None:
            # an exact id/alias of another type is still the same thing (e.g. product vs system)
            other = self.registry.index("entity").lookup(name)
            if other is not None:
                return other
        found = self._fulltext_hit(name, kind, type_)
        if found is not None:
            return found
        hits = self._embedding_hits(name, kind, type_)
        if hits and hits[0][1] >= self._embedding_threshold:
            return Resolution(hits[0][0], "embedding", hits[0][1])
        return None

    def _fulltext_hit(self, name: str, kind: RegistryKind, type_: str | None) -> Resolution | None:
        if self._fulltext is None or len(name.strip()) < 3:
            return None
        known = self.registry.index(kind, type_).names
        # the graph may hold nodes Postgres doesn't (stale projection): only registry ids count
        hits = [
            hit
            for hit in self._fulltext.search(name, kind=kind, type=type_, limit=5)
            if hit[0] in known
        ][:2]
        if not hits or hits[0][1] < self._fulltext_min_score:
            return None
        if len(hits) > 1 and hits[0][1] < hits[1][1] * FULLTEXT_MARGIN:
            return None
        return Resolution(hits[0][0], "fulltext", hits[0][1])

    def _embedding_hits(
        self, name: str, kind: RegistryKind, type_: str | None
    ) -> list[tuple[str, float]]:
        if self._embedder is None:
            return []
        candidates = self._candidate_vectors(kind, type_)
        if not candidates:
            return []
        query = self._embedder.embed([name], kind="passage")[0]
        best: dict[str, float] = {}
        for id_, vector in candidates:
            score = cosine(query, vector)
            if score > best.get(id_, -1.0):
                best[id_] = score
        return sorted(best.items(), key=lambda item: (-item[1], item[0]))

    def _candidate_vectors(
        self, kind: RegistryKind, type_: str | None
    ) -> list[tuple[str, list[float]]]:
        if self._embedder is None:
            return []
        index = self.registry.index(kind, type_)
        cache_key = (kind, type_)
        cached = self._vectors.get(cache_key)
        size = sum(len(names) for names in index.names.values())
        if cached is not None and len(cached) == size:
            return cached
        pairs = [(id_, name) for id_, names in index.names.items() for name in names]
        vectors = self._embedder.embed([name for _, name in pairs], kind="passage") if pairs else []
        result = [(id_, vector) for (id_, _), vector in zip(pairs, vectors, strict=True)]
        self._vectors[cache_key] = result
        return result


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=False))
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return dot / norm if norm else 0.0
