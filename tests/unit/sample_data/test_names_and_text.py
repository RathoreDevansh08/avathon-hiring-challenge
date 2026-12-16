import json
from pathlib import Path

import pytest

from knowledge_assistant.sample_data import load_seed
from knowledge_assistant.sample_data.names import NameRegistry, PlaceholderRenderer
from knowledge_assistant.sample_data.text import extract_text, normalize


@pytest.fixture
def names(data_root: Path) -> NameRegistry:
    return NameRegistry.from_seed(load_seed(data_root / "seed"))


def test_resolve_ids_and_aliases_case_insensitively(names: NameRegistry) -> None:
    assert names.resolve("priya.nair") == "priya.nair"
    assert names.resolve("p. nair") == "priya.nair"
    assert names.resolve("vlx") == "org:voltix"
    assert names.resolve("nobody") is None


def test_placeholders_rotate_through_surface_forms(names: NameRegistry) -> None:
    renderer = PlaceholderRenderer(names)

    rendered = [renderer.render("[[priya.nair]]") for _ in range(4)]

    assert rendered == ["Priya Nair", "Priya", "P. Nair", "Priya Nair"]


def test_literal_alias_placeholder_is_kept(names: NameRegistry) -> None:
    assert PlaceholderRenderer(names).render("ask [[VLX]]") == "ask VLX"


def test_unknown_placeholder_raises(names: NameRegistry) -> None:
    with pytest.raises(ValueError, match="unknown"):
        PlaceholderRenderer(names).render("[[ghost]]")


def test_mentioned_ids_ignore_email_addresses(names: NameRegistry) -> None:
    text = "Mail priya.nair@avathon.example and Joy about VLX."

    assert names.mentioned_ids(text, "person") == ["ext:j.okafor@voltix.example"]
    assert names.mentioned_ids(text, "entity") == ["org:voltix"]


def test_forms_used_reports_each_spelling(names: NameRegistry) -> None:
    assert names.forms_used("priya.nair", "Priya said P. Nair agrees") == {"Priya", "P. Nair"}


def test_normalize_collapses_whitespace() -> None:
    assert normalize("  a\n b\t\tc  ") == "a b c"


def test_extract_text_json_walks_all_strings(tmp_path: Path) -> None:
    path = tmp_path / "x.json"
    path.write_text(json.dumps({"a": "one", "b": [{"c": "two"}, 3], "d": None}))

    assert extract_text(path).split("\n") == ["one", "two"]


def test_extract_text_html_drops_markup(tmp_path: Path) -> None:
    path = tmp_path / "x.html"
    path.write_text("<html><body><h1>Title</h1><p>Body &amp; more</p></body></html>")

    assert normalize(extract_text(path)) == "Title Body & more"


def test_extract_text_unsupported_format(tmp_path: Path) -> None:
    path = tmp_path / "x.xlsx"
    path.write_bytes(b"")

    with pytest.raises(ValueError, match="unsupported"):
        extract_text(path)
