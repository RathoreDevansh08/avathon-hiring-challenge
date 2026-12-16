from pathlib import Path

import pytest

from knowledge_assistant.identity import __main__ as cli
from knowledge_assistant.identity.seed_files import SeedError

DEMO_VALUE = "a-demo-value-long-enough"


def test_seed_requires_the_password_env_var(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["seed", "--from", "data/seed"], environ={}) == 2
    assert "SEED_USER_PASSWORD" in capsys.readouterr().err


def test_seed_passes_root_and_password_through(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[Path, str]] = []

    def fake_seed(seed_root: Path, *, password: str) -> None:
        calls.append((seed_root, password))

    monkeypatch.setattr(cli, "seed", fake_seed)

    code = cli.main(["seed", "--from", "some/dir"], environ={"SEED_USER_PASSWORD": DEMO_VALUE})

    assert code == 0
    assert calls == [(Path("some/dir"), DEMO_VALUE)]


def test_seed_errors_exit_non_zero_without_echoing_the_password(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def failing_seed(seed_root: Path, *, password: str) -> None:
        raise SeedError("missing seed file: users.yaml")

    monkeypatch.setattr(cli, "seed", failing_seed)

    code = cli.main(["seed"], environ={"SEED_USER_PASSWORD": DEMO_VALUE})

    captured = capsys.readouterr()
    assert code == 1
    assert "missing seed file" in captured.err
    assert DEMO_VALUE not in captured.out + captured.err
