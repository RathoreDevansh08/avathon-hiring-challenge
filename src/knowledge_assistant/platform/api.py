"""Public API of the platform module. Other modules import only from here (via the package)."""

from knowledge_assistant.platform.db import create_db_engine, get_engine, session_scope
from knowledge_assistant.platform.settings import Settings, get_settings

__all__ = ["Settings", "create_db_engine", "get_engine", "get_settings", "session_scope"]
