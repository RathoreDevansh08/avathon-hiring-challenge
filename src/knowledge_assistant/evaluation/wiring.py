"""Production wiring: real retrieval / agent / identity functions, instrumented judge, Postgres."""

from pathlib import Path

from sqlalchemy import Engine

from knowledge_assistant import agent_workflow, identity, retrieval, telemetry
from knowledge_assistant.evaluation.judge import DEFAULT_PROMPT_DIR, Judge, load_prompts
from knowledge_assistant.evaluation.provenance import corpus_hash, git_sha
from knowledge_assistant.evaluation.repository import EvalRepository
from knowledge_assistant.evaluation.runner import EvalDependencies
from knowledge_assistant.platform import LLMClient, Settings, get_engine, get_llm, get_settings

DEFAULT_CORPUS_ROOT = Path("data/raw")


def smart_model_label(settings: Settings) -> str:
    """`<provider>:<smart-tier model>` for the configured LLM provider (recorded per run)."""
    model = {
        "openai_compatible": settings.llm_model_smart,
        "ollama": settings.ollama_model_smart,
    }.get(settings.llm_provider, "default")
    return f"{settings.llm_provider}:{model}"


def build_judge(
    llm: LLMClient | None = None,
    *,
    model_label: str | None = None,
    prompt_dir: Path = DEFAULT_PROMPT_DIR,
) -> Judge:
    """Judge over the given (or configured) LLM, instrumented for telemetry."""
    client = telemetry.instrument(llm or get_llm(), module="evaluation")
    label = model_label or smart_model_label(get_settings())
    return Judge(client, load_prompts(prompt_dir), model_label=label)


def default_dependencies(
    *,
    judge: Judge | None,
    engine: Engine | None = None,
    repo_root: Path = Path(),
    corpus_root: Path = DEFAULT_CORPUS_ROOT,
) -> EvalDependencies:
    repository = EvalRepository(engine or get_engine())
    return EvalDependencies(
        search_documents=retrieval.search_documents,
        start_run=agent_workflow.start_run,
        get_run=agent_workflow.get_run,
        list_users=identity.list_users,
        get_access_context=identity.get_access_context,
        judge=judge,
        git_sha=git_sha(repo_root),
        corpus_hash=corpus_hash(corpus_root),
        save_run=lambda run, started_at, config: repository.save_run(
            run, started_at=started_at, config=config
        ),
    )
