"""Generator pieces that need no files or LLM: blueprint consistency, link rules, prose."""

from pathlib import Path

from knowledge_assistant.platform import FakeLLM
from knowledge_assistant.sample_data.generation.build import (
    _links,
    all_plans,
    mention_link_type,
)
from knowledge_assistant.sample_data.generation.facts import FACTS
from knowledge_assistant.sample_data.generation.prose import (
    ProseSanitizer,
    ProseSource,
    fallback_paragraphs,
)
from knowledge_assistant.sample_data.vocab import LinkType, SubType


def test_blueprint_ids_are_unique_and_well_formed() -> None:
    plans = all_plans()
    ids = [p.doc_id for p in plans]

    assert len(ids) == len(set(ids))
    assert 180 <= len(plans) <= 220
    assert {p.sub_type for p in plans} == set(SubType)


def test_every_fact_is_planted_somewhere() -> None:
    planted = {f for p in all_plans() for f in p.facts}

    assert planted == set(FACTS)


def test_mention_link_rule_by_category_pair() -> None:
    assert mention_link_type(SubType.TEAMS_THREAD, SubType.CONTRACT) is LinkType.DISCUSSES
    assert mention_link_type(SubType.GITHUB_README, SubType.DESIGN_DOC) is LinkType.IMPLEMENTS
    assert mention_link_type(SubType.TEAMS_THREAD, SubType.GITHUB_ISSUE) is LinkType.REFERENCES
    assert mention_link_type(SubType.REPORT, SubType.SOP) is LinkType.REFERENCES


def test_derived_links_cover_every_type_with_minimums() -> None:
    links = _links(all_plans())
    by_type: dict[str, int] = {}
    for link in links:
        by_type[link["type"]] = by_type.get(link["type"], 0) + 1

    assert len(links) >= 60
    assert set(by_type) == {t.value for t in LinkType}
    assert by_type["DISCUSSES"] >= 6 and by_type["IMPLEMENTS"] >= 6
    assert by_type["FOLLOWS_UP"] >= 4 and by_type["ATTACHED"] >= 5
    assert all(link["via"] == "mention" for link in links if link["type"] == "DISCUSSES")


def test_sanitizer_drops_sentences_with_digits_names_or_ids() -> None:
    sanitizer = ProseSanitizer(["Voltix", "Priya"])
    paragraph = (
        "The team reviewed the terms. Voltix asked for more. It costs 5 euros. "
        "See ENT-CON-001 for details. Everyone agreed to continue — carefully."
    )

    assert sanitizer.clean(paragraph) == (
        "The team reviewed the terms. Everyone agreed to continue - carefully."
    )


def test_prose_source_falls_back_without_llm(tmp_path: Path) -> None:
    source = ProseSource(tmp_path / "cache.json", ProseSanitizer([]), None)

    paragraphs = source.paragraphs("COL-EML-001", "email", "a renewal")

    assert paragraphs == fallback_paragraphs("email", "a renewal")


def test_prose_source_uses_llm_once_then_cache(tmp_path: Path) -> None:
    reply = (
        '{"paragraphs": ["The renewal discussion continues with a constructive tone overall.", '
        '"Both sides want a predictable service arrangement for the coming period."]}'
    )
    llm = FakeLLM(default=reply)
    cache = tmp_path / "cache.json"

    first = ProseSource(cache, ProseSanitizer([]), lambda: llm).paragraphs("D1", "email", "b")
    second = ProseSource(cache, ProseSanitizer([]), None).paragraphs("D1", "email", "b")

    assert first == second
    assert first[0].startswith("The renewal discussion")
    assert len(llm.calls) == 1


def test_prose_source_paces_llm_calls_and_does_not_cache_failures(tmp_path: Path) -> None:
    sleeps: list[float] = []
    llm = FakeLLM(default="not json at all")  # every call fails structured parsing
    source = ProseSource(
        tmp_path / "cache.json",
        ProseSanitizer([]),
        lambda: llm,
        min_interval_s=2.5,
        sleep=sleeps.append,
    )

    source.paragraphs("D1", "email", "a")
    source.paragraphs("D2", "email", "b")

    assert sleeps == [2.5]  # no wait before the first call
    assert not (tmp_path / "cache.json").exists()  # failures are retried on the next run
