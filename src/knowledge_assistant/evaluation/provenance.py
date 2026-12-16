"""Reproducibility stamps for a run: git commit sha and corpus content hash.

The git sha is read from the `.git` files directly (works in worktrees, no subprocess).
"""

import hashlib
from pathlib import Path

UNKNOWN = "unknown"


def _git_dir(repo_root: Path) -> Path:
    marker = repo_root / ".git"
    if marker.is_file():  # worktree / submodule: "gitdir: <path>"
        pointer = marker.read_text(encoding="utf-8").strip().removeprefix("gitdir:").strip()
        return (repo_root / pointer).resolve()
    return marker


def _packed_ref(common_dir: Path, ref: str) -> str | None:
    packed = common_dir / "packed-refs"
    if not packed.is_file():
        return None
    for line in packed.read_text(encoding="utf-8").splitlines():
        sha, _, name = line.partition(" ")
        if name == ref and not sha.startswith(("#", "^")):
            return sha
    return None


def git_sha(repo_root: Path) -> str:
    """Commit sha checked out at `repo_root`, or "unknown" if it can't be determined."""
    try:
        git_dir = _git_dir(repo_root)
        head = (git_dir / "HEAD").read_text(encoding="utf-8").strip()
        if not head.startswith("ref:"):
            return head or UNKNOWN
        ref = head.removeprefix("ref:").strip()
        common_file = git_dir / "commondir"
        common_dir = (
            (git_dir / common_file.read_text(encoding="utf-8").strip()).resolve()
            if common_file.is_file()
            else git_dir
        )
        for base in (git_dir, common_dir):
            ref_file = base / ref
            if ref_file.is_file():
                return ref_file.read_text(encoding="utf-8").strip()
        return _packed_ref(common_dir, ref) or UNKNOWN
    except OSError:
        return UNKNOWN


def corpus_hash(root: Path) -> str:
    """SHA-256 over every file under `root` (sorted relative path + bytes); "missing" if absent.

    Line endings are normalized to LF so Windows and Linux checkouts hash the same.
    """
    if not root.is_dir():
        return "missing"
    digest = hashlib.sha256()
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        digest.update(path.relative_to(root).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes().replace(b"\r\n", b"\n"))
        digest.update(b"\0")
    return digest.hexdigest()[:16]
