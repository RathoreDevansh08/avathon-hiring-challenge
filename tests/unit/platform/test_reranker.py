import pytest

from knowledge_assistant.platform import FakeReranker, get_reranker, get_settings
from knowledge_assistant.platform.models import CrossEncoderReranker, UnknownRerankerError


def test_fake_reranker_ranks_overlapping_passages_above_disjoint_ones() -> None:
    scores = FakeReranker().score(
        "contract notice period",
        ["the contract notice period is 90 days", "team lunch on friday"],
    )

    assert scores[0] > scores[1]
    assert scores == FakeReranker().score(
        "contract notice period",
        ["the contract notice period is 90 days", "team lunch on friday"],
    )


def test_fake_reranker_handles_empty_query_and_no_passages() -> None:
    assert FakeReranker().score("", ["anything"]) == [0.0]
    assert FakeReranker().score("query", []) == []


class _RecordingScorer:
    def __init__(self) -> None:
        self.pairs: list[tuple[str, str]] = []

    def predict(self, pairs: list[tuple[str, str]], /, *, batch_size: int) -> list[float]:
        self.pairs.extend(pairs)
        return [float(len(passage)) for _, passage in pairs]


def test_cross_encoder_scores_query_passage_pairs_and_loads_lazily_once() -> None:
    loads: list[str] = []
    scorer = _RecordingScorer()

    def load(name: str) -> _RecordingScorer:
        loads.append(name)
        return scorer

    reranker = CrossEncoderReranker("ms-marco", load_model=load)
    assert loads == []

    assert reranker.score("q", ["ab", "abcd"]) == [2.0, 4.0]
    reranker.score("q", ["x"])

    assert loads == ["ms-marco"]
    assert scorer.pairs == [("q", "ab"), ("q", "abcd"), ("q", "x")]


def test_cross_encoder_returns_empty_for_no_passages_without_loading() -> None:
    reranker = CrossEncoderReranker("ms-marco", load_model=lambda _name: _RecordingScorer())

    assert reranker.score("q", []) == []


def test_get_reranker_selects_by_reranker_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NEO4J_PASSWORD", "unused")
    monkeypatch.setenv("RERANKER_PROVIDER", "fake")
    get_settings.cache_clear()
    get_reranker.cache_clear()
    try:
        assert isinstance(get_reranker(), FakeReranker)
        assert get_reranker() is get_reranker()
    finally:
        get_reranker.cache_clear()
        get_settings.cache_clear()


def test_unknown_reranker_provider_lists_the_valid_ones(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NEO4J_PASSWORD", "unused")
    monkeypatch.setenv("RERANKER_PROVIDER", "nope")
    get_settings.cache_clear()
    get_reranker.cache_clear()
    try:
        with pytest.raises(UnknownRerankerError, match=r"'nope'.*cross-encoder.*fake"):
            get_reranker()
    finally:
        get_reranker.cache_clear()
        get_settings.cache_clear()
