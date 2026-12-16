"""The controlled topic vocabulary must offer every topic the sample corpus is written about."""

from pathlib import Path

import yaml

from knowledge_assistant.ingestion.resolve import VOCABULARY_PATH

REPO_ROOT = Path(__file__).resolve().parents[3]


def test_every_scenario_topic_is_in_the_vocabulary() -> None:
    scenario = yaml.safe_load((REPO_ROOT / "data" / "scenario.yaml").read_text(encoding="utf-8"))
    vocabulary = yaml.safe_load(VOCABULARY_PATH.read_text(encoding="utf-8"))
    offered = [t["id"] for t in vocabulary["topics"]]

    assert len(offered) == len(set(offered))
    assert {t["id"] for t in scenario["topics"]} <= set(offered)
