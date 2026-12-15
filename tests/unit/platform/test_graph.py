import pytest

from knowledge_assistant.platform import create_neo4j_driver, get_neo4j_driver, get_settings


def test_create_neo4j_driver_does_not_connect_eagerly() -> None:
    # Nothing listens on this port; creating the driver must still succeed.
    driver = create_neo4j_driver("bolt://localhost:1", "neo4j", "unused-password")
    try:
        assert driver is not None
    finally:
        driver.close()


def test_get_neo4j_driver_is_cached(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NEO4J_PASSWORD", "test-neo4j-password")
    get_settings.cache_clear()
    get_neo4j_driver.cache_clear()
    try:
        assert get_neo4j_driver() is get_neo4j_driver()
    finally:
        get_neo4j_driver().close()
        get_neo4j_driver.cache_clear()
        get_settings.cache_clear()
