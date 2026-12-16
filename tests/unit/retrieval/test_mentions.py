"""resolve_mentions: span detection (pure) + registry resolution + ACL on document refs."""

from uuid import UUID

from knowledge_assistant.identity import AccessContext
from knowledge_assistant.ingestion import RegistryMatch
from knowledge_assistant.retrieval.mentions import (
    MAX_LOOKUPS,
    MentionResolver,
    candidate_spans,
    self_spans,
)

CTX = AccessContext(
    user_id=UUID(int=1),
    username="priya.nair",
    person_id="person:priya.nair",
    display_name="Priya Nair",
    team_ids=frozenset(),
    access_item_ids=frozenset({"mtg-voltix-renewal"}),
)

REGISTRY: dict[str, list[RegistryMatch]] = {
    "Rahul": [
        RegistryMatch(id="person:rahul.mehta", kind="person", label="Rahul Mehta", score=0.95)
    ],
    "Voltix": [
        RegistryMatch(id="org:voltix", kind="entity", type="org", label="Voltix Ltd", score=1.0)
    ],
    "grid-ops": [
        RegistryMatch(
            id="chan-grid-ops", kind="container", type="channel", label="#grid-ops", score=1.0
        )
    ],
    "Project Atlas": [
        RegistryMatch(id="proj:atlas", kind="entity", type="project", label="Atlas", score=0.9)
    ],
    "ENT-CON-003": [
        RegistryMatch(id="ENT-CON-003", kind="document", label="Voltix MSA", score=1.0)
    ],
    "ENT-CON-999": [
        RegistryMatch(id="ENT-CON-999", kind="document", label="Secret deal", score=1.0)
    ],
    "Weak": [RegistryMatch(id="org:weak", kind="entity", label="Weak", score=0.3)],
}


class FakeSearch:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str | None]] = []

    def __call__(
        self, name: str, *, kind: str | None = None, limit: int = 5
    ) -> list[RegistryMatch]:
        self.calls.append((name, kind))
        return REGISTRY.get(name, [])[:limit]


def _visible(ids: list[str], ctx: AccessContext) -> set[str]:
    return {i for i in ids if i != "ENT-CON-999"}


def test_candidate_spans_find_ids_hashtags_emails_quotes_and_names() -> None:
    text = (
        'What did Anna say in #grid-ops about "inverter firmware" and ENT-CON-003, ask j@v.example'
    )
    found = {(s.name, s.kind) for s in candidate_spans(text)}
    assert ("ENT-CON-003", "document") in found
    assert ("grid-ops", "container") in found
    assert ("j@v.example", "person") in found
    assert ("inverter firmware", None) in found
    assert ("Anna", None) in found
    assert not any(s.name == "What" for s in candidate_spans(text))


def test_capitalised_phrases_drop_leading_stopwords_and_add_single_words() -> None:
    names = [s.name for s in candidate_spans("Show The Project Atlas design")]
    assert names.index("Project Atlas") < names.index("Atlas")
    assert "The" not in names
    assert "Show" not in names


def test_self_spans() -> None:
    assert [s.text for s in self_spans("my open items, assigned to me")] == ["my", "me"]


def test_resolves_people_entities_containers_and_me() -> None:
    resolver = MentionResolver(FakeSearch(), _visible)
    refs = resolver.resolve("meetings Rahul attended about Voltix in #grid-ops for my team", CTX)
    by_id = {r.id: r for r in refs}
    assert by_id["person:rahul.mehta"].kind == "person"
    assert by_id["org:voltix"].label == "Voltix Ltd"
    assert by_id["chan-grid-ops"].kind == "container"
    assert by_id["person:priya.nair"].confidence == 1.0
    assert [r.text for r in refs] == ["Rahul", "Voltix", "#grid-ops", "my"]  # query order


def test_longest_span_wins_over_its_words() -> None:
    search = FakeSearch()
    refs = MentionResolver(search, _visible).resolve("what was decided about Project Atlas", CTX)
    assert [r.id for r in refs] == ["proj:atlas"]
    assert ("Atlas", None) not in search.calls


def test_invisible_documents_are_never_returned() -> None:
    refs = MentionResolver(FakeSearch(), _visible).resolve(
        "compare ENT-CON-003 and ENT-CON-999", CTX
    )
    assert [r.id for r in refs] == ["ENT-CON-003"]


def test_low_confidence_matches_are_dropped() -> None:
    assert MentionResolver(FakeSearch(), _visible).resolve("Weak signal", CTX) == []


def test_lookups_are_bounded() -> None:
    search = FakeSearch()
    text = " ".join(f"Name{i} x" for i in range(40))
    MentionResolver(search, _visible).resolve(text, CTX)
    assert len(search.calls) <= MAX_LOOKUPS
