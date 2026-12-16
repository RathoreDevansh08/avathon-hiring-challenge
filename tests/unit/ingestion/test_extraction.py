from datetime import date

from knowledge_assistant.ingestion.extraction import (
    ActionItemEntry,
    BaseExtraction,
    DecisionItem,
    DocMention,
    EntityMention,
    EvidenceLocator,
    Extractor,
    KeyDate,
    OutcomeExtraction,
    PersonMention,
    TopicChoice,
    contains_date,
    merge_extractions,
    schema_for,
    segment_text,
    verify_extraction,
)
from knowledge_assistant.ingestion.models import Block
from knowledge_assistant.ingestion.parsers import assemble
from knowledge_assistant.platform import FakeLLM
from knowledge_assistant.sample_data import DateKind, EntityType, SubType

TEXT = (
    "Priya: The Voltix  contract renewal notice period is 90 days.\n"
    "Rahul: As discussed in the Voltix renewal sync #2, we will renew by 1 March 2026.\n"
    "Decision: we keep auto-renewal on.\n"
    "Anna will draft the notice letter by 2026-02-20."
)


def test_schema_per_sub_type() -> None:
    assert schema_for(SubType.MEETING) is OutcomeExtraction
    assert schema_for(SubType.DESIGN_DOC) is OutcomeExtraction
    assert schema_for(SubType.CONTRACT) is BaseExtraction
    assert schema_for(SubType.GITHUB_PR) is BaseExtraction


def test_locator_finds_quotes_ignoring_case_whitespace_and_quotes() -> None:
    locator = EvidenceLocator(TEXT)
    span = locator.locate("the voltix contract renewal notice period")
    assert span is not None
    assert TEXT[span[0] : span[1]] == "The Voltix  contract renewal notice period"
    assert locator.locate("this sentence is not in the text") is None
    assert locator.locate("“The Voltix contract”") is not None


def test_dates_match_common_written_forms() -> None:
    assert contains_date("we will renew by 1 March 2026", date(2026, 3, 1))
    assert contains_date("due March 1st, 2026", date(2026, 3, 1))
    assert contains_date("by 2026-02-20.", date(2026, 2, 20))
    assert not contains_date("by 11 March 2026", date(2026, 3, 1))
    assert not contains_date("sometime next spring", date(2026, 3, 1))


def test_items_without_matching_evidence_are_dropped() -> None:
    extraction = OutcomeExtraction(
        summary_1line="Voltix renewal",
        topics=["contract-renewal"],
        entities_mentioned=[
            EntityMention(name="Voltix", type="org", span="The Voltix contract renewal"),
            EntityMention(name="Atlas", type="project", span="The Voltix contract renewal"),
            EntityMention(name="Voltix", type="planet", span="The Voltix contract renewal"),
        ],
        people_mentioned=[
            PersonMention(name="Anna", span="Anna will draft the notice letter"),
            PersonMention(name="Lena", span="Lena approved it"),
        ],
        doc_mentions=[
            DocMention(
                text="Voltix renewal sync #2", span="As discussed in the Voltix renewal sync #2"
            )
        ],
        key_dates=[
            KeyDate(kind="renewal", date="2026-03-01", span="we will renew by 1 March 2026"),
            KeyDate(kind="renewal", date="2026-04-01", span="we will renew by 1 March 2026"),
        ],
        decisions=[DecisionItem(text="Keep auto-renewal on", span="we keep auto-renewal on")],
        action_items=[
            ActionItemEntry(
                text="Draft the notice letter",
                owner="Anna",
                due="2026-02-20",
                span="Anna will draft the notice letter by 2026-02-20",
            ),
            ActionItemEntry(text="Book flights to Oslo", span="Anna will draft the notice letter"),
        ],
    )
    verified = verify_extraction(extraction, TEXT)
    assert [(e.name, e.type) for e in verified.entities] == [("Voltix", EntityType.ORG)]
    assert [p.name for p in verified.people] == ["Anna"]
    assert verified.doc_mentions[0].follow_up is True
    assert [(d.kind, d.at) for d in verified.key_dates] == [(DateKind.RENEWAL, date(2026, 3, 1))]
    assert len(verified.decisions) == 1
    assert len(verified.action_items) == 1
    item = verified.action_items[0]
    assert (item.owner, item.due, item.status) == ("Anna", date(2026, 2, 20), "open")
    assert TEXT[item.span[0] : item.span[1]].startswith("Anna will draft")
    # Atlas, planet type, Lena, wrong date, unrelated action item
    assert verified.dropped == 5


def test_owner_not_in_evidence_is_cleared_not_dropped() -> None:
    extraction = OutcomeExtraction(
        action_items=[
            ActionItemEntry(
                text="draft the notice letter",
                owner="Rahul",
                span="Anna will draft the notice letter",
            )
        ]
    )
    verified = verify_extraction(extraction, TEXT)
    assert verified.action_items[0].owner is None
    assert verified.dropped == 0


def test_segments_split_on_block_boundaries() -> None:
    doc = assemble([Block("a" * 60, "A"), Block("b" * 60, "B"), Block("c" * 60, "C")])
    segments = segment_text(doc, max_chars=130)
    assert segments == [doc.text[:122], "c" * 60]


def test_merge_unions_items_and_keeps_first_summary() -> None:
    one = BaseExtraction(
        summary_1line="first",
        topics=["a"],
        people_mentioned=[PersonMention(name="Anna", span="Anna")],
    )
    two = BaseExtraction(
        summary_1line="second",
        topics=["a", "b"],
        people_mentioned=[
            PersonMention(name="Anna", span="Anna"),
            PersonMention(name="Rahul", span="Rahul"),
        ],
    )
    merged = merge_extractions(BaseExtraction, [one, two])
    assert merged.summary_1line == "first"
    assert merged.topics == ["a", "b"]
    assert [p.name for p in merged.people_mentioned] == ["Anna", "Rahul"]


def test_extractor_makes_one_fast_temperature_zero_call() -> None:
    reply = OutcomeExtraction(summary_1line="Renewal sync", topics=["contract-renewal"])
    llm = FakeLLM({"COL-MTG-012": reply})
    extraction, model = Extractor(llm).extract(
        doc_id="COL-MTG-012",
        title="Voltix renewal sync #3",
        sub_type=SubType.MEETING,
        doc=assemble([Block(TEXT)]),
        vocabulary=[TopicChoice("contract-renewal", "Contract renewal")],
    )
    assert isinstance(extraction, OutcomeExtraction)
    assert extraction.summary_1line == "Renewal sync"
    assert model == "fake-model:fast"
    assert len(llm.calls) == 1
    call = llm.calls[0]
    assert (call.tier, call.temperature) == ("fast", 0.0)
    assert call.json_schema is not None
    assert "contract-renewal: Contract renewal" in call.messages[-1].content
