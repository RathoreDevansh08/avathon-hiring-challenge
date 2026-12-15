"""Shared foundation: settings, connections, and provider interfaces. See spec/SPEC-platform.md."""

from knowledge_assistant.platform.api import (
    Settings,
    create_db_engine,
    get_engine,
    get_settings,
    session_scope,
)

__all__ = ["Settings", "create_db_engine", "get_engine", "get_settings", "session_scope"]
