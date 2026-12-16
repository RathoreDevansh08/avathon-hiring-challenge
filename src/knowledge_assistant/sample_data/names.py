"""Name registry built from the seed: canonical ids, their surface forms and alias lookup.

Used by the generator (placeholder rendering with rotating aliases), by the validator (alias
coverage, extraction ground truth) and to compute which people/entities a text mentions.
"""

import re
from collections.abc import Iterable
from dataclasses import dataclass, field

from knowledge_assistant.sample_data.contracts import SeedData

_PLACEHOLDER = re.compile(r"\[\[([^\[\]]+)\]\]")


@dataclass
class NameRegistry:
    """Surface forms per canonical id (`username`, `ext:<email>` or entity id)."""

    forms: dict[str, list[str]]
    kinds: dict[str, str]  # id -> "person" | "entity"
    _alias_to_id: dict[str, str] = field(default_factory=dict)
    _patterns: dict[str, re.Pattern[str]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for canonical, forms in self.forms.items():
            for form in forms:
                self._alias_to_id.setdefault(form.casefold(), canonical)
            self._patterns[canonical] = _pattern_for(forms)

    @classmethod
    def from_seed(cls, seed: SeedData) -> "NameRegistry":
        forms: dict[str, list[str]] = {}
        kinds: dict[str, str] = {}
        for user in seed.users:
            forms[user.username] = _dedupe([user.display_name, *user.aliases])
            kinds[user.username] = "person"
        for contact in seed.external_contacts:
            forms[contact.id] = _dedupe([contact.name, *contact.aliases])
            kinds[contact.id] = "person"
        for entity in seed.entities:
            forms[entity.id] = _dedupe([entity.name, *entity.aliases])
            kinds[entity.id] = "entity"
        return cls(forms=forms, kinds=kinds)

    def resolve(self, name_or_id: str) -> str | None:
        """Canonical id for an id or any surface form (case-insensitive)."""
        if name_or_id in self.forms:
            return name_or_id
        return self._alias_to_id.get(name_or_id.casefold())

    def display(self, canonical: str) -> str:
        return self.forms[canonical][0]

    def all_surface_forms(self) -> Iterable[str]:
        for forms in self.forms.values():
            yield from forms

    def forms_used(self, canonical: str, text: str) -> set[str]:
        """Which surface forms of `canonical` occur in `text`."""
        used: set[str] = set()
        for form in self.forms[canonical]:
            if _pattern_for([form]).search(text):
                used.add(form)
        return used

    def mentioned_ids(self, text: str, kind: str) -> list[str]:
        """Canonical ids of `kind` whose surface forms occur in `text`, sorted."""
        return sorted(
            canonical
            for canonical, pattern in self._patterns.items()
            if self.kinds[canonical] == kind and pattern.search(text)
        )


class PlaceholderRenderer:
    """Replaces `[[id]]` with a rotating surface form and `[[Alias]]` with the alias itself."""

    def __init__(self, registry: NameRegistry) -> None:
        self._registry = registry
        self._counters: dict[str, int] = {}

    def render(self, text: str) -> str:
        return _PLACEHOLDER.sub(self._replace, text)

    def _replace(self, match: re.Match[str]) -> str:
        token = match.group(1)
        if token in self._registry.forms:
            forms = self._registry.forms[token]
            index = self._counters.get(token, 0)
            self._counters[token] = index + 1
            return forms[index % len(forms)]
        if self._registry.resolve(token) is None:
            raise ValueError(f"unknown name placeholder: [[{token}]]")
        return token


def placeholder_tokens(text: str) -> list[str]:
    return _PLACEHOLDER.findall(text)


def _dedupe(values: list[str]) -> list[str]:
    seen: list[str] = []
    for value in values:
        if value not in seen:
            seen.append(value)
    return seen


def _pattern_for(forms: list[str]) -> re.Pattern[str]:
    """Word-bounded match. Capitalised forms match case-sensitively (so `avathon.example` in an
    email address is not the organization); all-lowercase forms also match capitalised."""
    parts = []
    for form in sorted(forms, key=len, reverse=True):
        escaped = re.escape(form)
        if form == form.lower():
            escaped = f"(?i:{escaped})"
        parts.append(escaped)
    return re.compile(r"(?<![\w@.])(?:" + "|".join(parts) + r")(?![\w@]|\.example)")
