"""Public API of the platform module. Other modules import only from here (via the package)."""

from knowledge_assistant.platform.settings import Settings, get_settings

__all__ = ["Settings", "get_settings"]
