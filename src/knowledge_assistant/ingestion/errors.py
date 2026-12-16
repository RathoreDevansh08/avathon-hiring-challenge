"""Ingestion-specific exceptions."""


class IngestionError(Exception):
    """Base class for ingestion failures (reported per document, never silently swallowed)."""


class ParseError(IngestionError):
    """The content file could not be read or yielded no text."""


class MetadataError(IngestionError):
    """The sidecar is missing or does not validate against `SourceMeta`."""


class ExtractionError(IngestionError):
    """The LLM extraction call failed for a document."""
