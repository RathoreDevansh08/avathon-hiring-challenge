from collections.abc import Sequence

from knowledge_assistant.ingestion.models import EntityRow, PersonRow, TopicRow
from knowledge_assistant.ingestion.resolve import (
    Registry,
    RegistryKind,
    Resolver,
    entities_from_seed,
    load_vocabulary,
    people_from_seed,
)
from knowledge_assistant.platform.models.embedder import EmbedKind
from knowledge_assistant.sample_data import EntityType, SeedData

PEOPLE = [
    PersonRow(
        "person:priya.nair",
        "Priya Nair",
        username="priya.nair",
        email="priya.nair@avathon.example",
        aliases=("Priya", "P. Nair"),
        team_id="legal-procurement",
    ),
    PersonRow("person:rahul.mehta", "Rahul Mehta", username="rahul.mehta", aliases=("Rahul",)),
    PersonRow("person:rahul.singh", "Rahul Singh", username="rahul.singh", aliases=("Rahul",)),
    PersonRow(
        "ext:j.okafor@voltix.example",
        "James Okafor",
        email="j.okafor@voltix.example",
        is_external=True,
        org_id="org:voltix",
    ),
]
ENTITIES = [
    EntityRow("org:voltix", "org", "Voltix Ltd", ("Voltix", "VLX")),
    EntityRow("proj:atlas", "project", "Project Atlas", ("Atlas",)),
    EntityRow("sys:inverter-firmware", "system", "Inverter firmware", ("firmware",)),
]
TOPICS = [TopicRow("contract-renewal", "Contract renewal", ("renewal", "notice period"))]


def _registry() -> Registry:
    return Registry(PEOPLE, ENTITIES, TOPICS)


class StubFullText:
    def __init__(self, hits: dict[str, list[tuple[str, float]]]) -> None:
        self.hits = hits
        self.queries: list[tuple[str, RegistryKind, str | None]] = []

    def search(
        self, name: str, *, kind: RegistryKind, type: str | None, limit: int
    ) -> list[tuple[str, float]]:
        self.queries.append((name, kind, type))
        return self.hits.get(name, [])[:limit]


class StubEmbedder:
    """Vectors chosen per text; unknown texts are orthogonal to everything."""

    name = "stub"
    dim = 3

    def __init__(self, vectors: dict[str, list[float]]) -> None:
        self.vectors = vectors

    def embed(self, texts: Sequence[str], *, kind: EmbedKind) -> list[list[float]]:
        return [self.vectors.get(t, [0.0, 0.0, 1.0]) for t in texts]


def test_exact_id_email_and_username() -> None:
    resolver = Resolver(_registry())
    for value in ("person:priya.nair", "priya.nair", "PRIYA.NAIR@avathon.example"):
        found = resolver.resolve_person(value)
        assert found is not None
        assert (found.id, found.method) == ("person:priya.nair", "exact")


def test_alias_is_case_insensitive_and_ambiguous_aliases_do_not_resolve() -> None:
    resolver = Resolver(_registry())
    found = resolver.resolve_person("p. nair")
    assert found is not None
    assert (found.id, found.method) == ("person:priya.nair", "alias")
    assert resolver.resolve_person("Rahul") is None  # two Rahuls


def test_fulltext_step_respects_threshold_and_margin() -> None:
    fulltext = StubFullText(
        {
            "Voltix Limited": [("org:voltix", 3.0)],
            "Volt": [("org:voltix", 0.4)],
            "Rahul M.": [("person:rahul.mehta", 2.0), ("person:rahul.singh", 1.9)],
        }
    )
    resolver = Resolver(_registry(), fulltext=fulltext)
    found, created = resolver.resolve_entity("Voltix Limited", EntityType.ORG)
    assert found is not None
    assert (found.id, found.method, created) == ("org:voltix", "fulltext", None)
    assert fulltext.queries[0] == ("Voltix Limited", "entity", "org")
    assert resolver.resolve_person("Rahul M.") is None  # not a clear winner
    found, created = resolver.resolve_entity("Volt", EntityType.ORG, create=False)
    assert found is None and created is None


def test_embedding_step_needs_085() -> None:
    embedder = StubEmbedder(
        {
            "Project Atlas": [1.0, 0.0, 0.0],
            "Atlas": [1.0, 0.0, 0.0],
            "the Atlas programme": [0.95, 0.31, 0.0],  # cosine ~0.95
            "Atlantic grid": [0.6, 0.8, 0.0],  # cosine 0.6
        }
    )
    resolver = Resolver(_registry(), embedder=embedder)
    found, _ = resolver.resolve_entity("the Atlas programme", EntityType.PROJECT, create=False)
    assert found is not None
    assert (found.id, found.method) == ("proj:atlas", "embedding")
    found, _ = resolver.resolve_entity("Atlantic grid", EntityType.PROJECT, create=False)
    assert found is None


def test_unresolved_entity_becomes_provisional_once() -> None:
    resolver = Resolver(_registry())
    found, created = resolver.resolve_entity("Helios Storage", EntityType.PRODUCT)
    assert found is not None and created is not None
    assert (found.id, found.method) == ("prod:helios-storage", "provisional")
    assert created.provisional
    again, created_again = resolver.resolve_entity("helios storage", EntityType.PRODUCT)
    assert again is not None
    assert (again.id, created_again) == ("prod:helios-storage", None)
    assert [e.entity_id for e in resolver.provisional] == ["prod:helios-storage"]


def test_alias_of_other_type_still_resolves() -> None:
    resolver = Resolver(_registry())
    found, created = resolver.resolve_entity("VLX", EntityType.PRODUCT)
    assert found is not None
    assert (found.id, created) == ("org:voltix", None)


def test_unknown_system_person_gets_a_registry_row() -> None:
    resolver = Resolver(_registry())
    person_id, row = resolver.system_person("ext:new.person@vendor.example")
    assert person_id == "ext:new.person@vendor.example"
    assert row is not None and row.is_external
    assert resolver.system_person("priya.nair@avathon.example") == ("person:priya.nair", None)


def test_topics_and_entities_in_text() -> None:
    registry = _registry()
    resolver = Resolver(registry)
    found = resolver.resolve_topic("Notice Period")
    assert found is not None and found.id == "contract-renewal"
    assert registry.entities_in_text("VLX firmware rollout for Atlas") == {
        "org:voltix",
        "sys:inverter-firmware",
        "proj:atlas",
    }
    assert registry.entities_in_text("Atlassian") == set()


def test_seed_and_vocabulary_rows() -> None:
    seed = SeedData.model_validate(
        {
            "teams": [{"id": "legal-procurement", "name": "Legal"}],
            "users": [
                {
                    "username": "priya.nair",
                    "display_name": "Priya Nair",
                    "email": "priya.nair@avathon.example",
                    "team": "legal-procurement",
                    "aliases": ["P. Nair"],
                }
            ],
            "external_contacts": [
                {
                    "id": "ext:j.okafor@voltix.example",
                    "name": "James Okafor",
                    "email": "j.okafor@voltix.example",
                    "org": "org:voltix",
                }
            ],
            "entities": [{"id": "org:voltix", "type": "org", "name": "Voltix Ltd"}],
            "access_items": [],
            "user_access": {},
        }
    )
    people = people_from_seed(seed)
    assert people[0].person_id == "person:priya.nair"
    assert people[0].aliases == ("P. Nair", "Priya")
    assert (people[1].person_id, people[1].is_external, people[1].org_id) == (
        "ext:j.okafor@voltix.example",
        True,
        "org:voltix",
    )
    assert entities_from_seed(seed)[0].entity_id == "org:voltix"
    vocabulary = load_vocabulary()
    ids = [t.topic_id for t in vocabulary]
    assert "outage-handling" in ids
    assert len(ids) == len(set(ids))
