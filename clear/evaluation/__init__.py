"""Offline and live evaluation entry points."""

import subprocess
from pathlib import Path


def project_commit(root: Path) -> str:
    """Record the source revision when available, including in Git worktrees."""
    # An extracted ZIP may sit inside another repository. Avoid recording its commit.
    if not (root / ".git").exists():
        return "unknown"
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--verify", "HEAD"],
            cwd=root,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        # A missing Git executable or an unreadable HEAD only affects report metadata.
        return "unknown"
