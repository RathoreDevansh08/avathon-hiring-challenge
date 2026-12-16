"""Git sha and corpus hash stamps."""

from pathlib import Path

from knowledge_assistant.evaluation.provenance import corpus_hash, git_sha

SHA = "a" * 40


def test_git_sha_from_loose_ref(tmp_path: Path) -> None:
    (tmp_path / ".git" / "refs" / "heads").mkdir(parents=True)
    (tmp_path / ".git" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
    (tmp_path / ".git" / "refs" / "heads" / "main").write_text(SHA + "\n", encoding="utf-8")

    assert git_sha(tmp_path) == SHA


def test_git_sha_from_worktree_pointer_and_packed_refs(tmp_path: Path) -> None:
    common = tmp_path / "repo.git"
    worktree_git = common / "worktrees" / "wt"
    worktree_git.mkdir(parents=True)
    (worktree_git / "HEAD").write_text("ref: refs/heads/feature\n", encoding="utf-8")
    (worktree_git / "commondir").write_text("../..\n", encoding="utf-8")
    (common / "packed-refs").write_text(
        f"# pack-refs with: peeled\n{SHA} refs/heads/feature\n", encoding="utf-8"
    )
    checkout = tmp_path / "wt"
    checkout.mkdir()
    (checkout / ".git").write_text(f"gitdir: {worktree_git}\n", encoding="utf-8")

    assert git_sha(checkout) == SHA


def test_git_sha_detached_head_and_missing_repo(tmp_path: Path) -> None:
    assert git_sha(tmp_path) == "unknown"
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "HEAD").write_text(SHA, encoding="utf-8")

    assert git_sha(tmp_path) == SHA


def test_corpus_hash_is_stable_across_line_endings_and_sensitive_to_content(
    tmp_path: Path,
) -> None:
    lf, crlf = tmp_path / "lf", tmp_path / "crlf"
    for root, body in ((lf, b"a\nb\n"), (crlf, b"a\r\nb\r\n")):
        (root / "sub").mkdir(parents=True)
        (root / "sub" / "doc.md").write_bytes(body)

    assert corpus_hash(lf) == corpus_hash(crlf)
    (lf / "sub" / "doc.md").write_bytes(b"changed\n")
    assert corpus_hash(lf) != corpus_hash(crlf)
    assert corpus_hash(tmp_path / "missing") == "missing"
