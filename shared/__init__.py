"""Shared PoC prototype harness for Numenomics/harlequin (FROZEN).

This package is frozen as the proof-of-concept evaluation harness for the
108-idea Harlequin showroom catalog. Serious real-posterior, Frontier, and
GPU evaluation lives in Numenomics/apin (https://github.com/Numenomics/apin).
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)


def get_cache_dir(create: bool = False) -> Path:
    """Resolve the shared cache directory across git worktrees.

    Uses ``git rev-parse --git-common-dir`` so all linked worktrees share the
    exact same ``shared/cache`` directory in the main repository without
    duplicating or committing large ``.npz`` artifacts.
    """
    here = Path(__file__).resolve().parent
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--git-common-dir"],
            cwd=str(here),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        common_git_dir = (here / out).resolve()
        cache_dir = common_git_dir.parent / "shared" / "cache"
    except (subprocess.CalledProcessError, FileNotFoundError):
        cache_dir = here / "cache"

    if create:
        cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir


__all__ = ["get_cache_dir"]
