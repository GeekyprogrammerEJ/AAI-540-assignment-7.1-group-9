"""Paths and constants for the eval harness.

The harness needs the index artifacts produced by the project notebook:
``bg_index.faiss``, ``sb_index.faiss``, ``bg_index_map.pkl``, ``sb_index_map.pkl``.
Only the ``*_index_map.pkl`` files are required for the lexical baseline; the
``*.faiss`` files are needed for the semantic (FAISS) retriever.

Resolution order for the directory that holds those files:
  1. ``--repo`` CLI flag (see run_eval.py)
  2. ``RAG_REPO`` environment variable
  3. the first existing candidate in ``_DEFAULT_CANDIDATES``
"""

from __future__ import annotations

import os
from pathlib import Path

BG_INDEX = "bg_index.faiss"
SB_INDEX = "sb_index.faiss"
BG_MAP = "bg_index_map.pkl"
SB_MAP = "sb_index_map.pkl"

EMBED_MODEL = "BAAI/bge-base-en-v1.5"  # 768-dim, must match how the index was built
DEFAULT_KS = (1, 3, 5, 10)

# Candidate locations for a checked-out copy of the project repo. Each relative
# path is tried against both the current working directory and this file's own
# directory, so discovery works whether `eval/` lives *inside* the repo or
# beside it. The env var / CLI flag override these for CI or a teammate's machine.
_DEFAULT_CANDIDATES = (
    "FinalMLProject",                                       # repo root is the cwd
    "../FinalMLProject",                                    # eval/ lives inside the repo
    "AAI-540-Machine-Learning-Operations/FinalMLProject",  # eval/ sits beside the repo
    "../AAI-540-Machine-Learning-Operations/FinalMLProject",
    "~/AAI-540-Machine-Learning-Operations/FinalMLProject",
)

_HERE = Path(__file__).resolve().parent


def _has_maps(p: Path) -> bool:
    return (p / BG_MAP).exists() and (p / SB_MAP).exists()


def resolve_repo_dir(override: str | None = None) -> Path:
    """Return the directory holding the index artifacts, or raise."""
    raw: list[str] = []
    if override:
        raw.append(override)
    if os.environ.get("RAG_REPO"):
        raw.append(os.environ["RAG_REPO"])
    raw.extend(_DEFAULT_CANDIDATES)

    bases = [Path.cwd(), _HERE]
    tried: list[Path] = []
    for cand in raw:
        cp = Path(cand).expanduser()
        options = [cp] if cp.is_absolute() else [base / cp for base in bases]
        for opt in options:
            opt = opt.resolve()
            if opt not in tried:
                tried.append(opt)
            if _has_maps(opt):
                return opt

    searched = "\n  ".join(str(t) for t in tried)
    raise FileNotFoundError(
        "Could not locate the index artifacts ("
        f"{BG_MAP} / {SB_MAP}).\nSearched:\n  {searched}\n"
        "Pass --repo /path/to/FinalMLProject or set RAG_REPO."
    )


def require_faiss_files(repo_dir: Path) -> None:
    missing = [f for f in (BG_INDEX, SB_INDEX) if not (repo_dir / f).exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing FAISS index files in {repo_dir}: {missing}. "
            "The lexical retriever does not need them; the faiss retriever does."
        )
