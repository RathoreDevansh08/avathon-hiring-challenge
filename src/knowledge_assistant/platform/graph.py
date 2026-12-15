"""Neo4j driver factory."""

from functools import lru_cache

from neo4j import Driver, GraphDatabase

from knowledge_assistant.platform.settings import get_settings

CONNECTION_TIMEOUT_S = 5.0
MAX_POOL_SIZE = 50


def create_neo4j_driver(uri: str, user: str, password: str) -> Driver:
    """Build a pooled driver. No connection is opened until first use."""
    return GraphDatabase.driver(
        uri,
        auth=(user, password),
        connection_timeout=CONNECTION_TIMEOUT_S,
        max_connection_pool_size=MAX_POOL_SIZE,
    )


@lru_cache(maxsize=1)
def get_neo4j_driver() -> Driver:
    """Process-wide driver for `NEO4J_URI`."""
    settings = get_settings()
    return create_neo4j_driver(
        settings.neo4j_uri, settings.neo4j_user, settings.neo4j_password.get_secret_value()
    )
