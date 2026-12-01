"""Shared helpers: file listing, hashing, seeding, git info."""
from __future__ import annotations

import hashlib
import os
import random
import subprocess
from datetime import datetime
from pathlib import Path

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def read_classes(path: str | Path) -> list[str]:
    """Class names, one per line; the line index is the YOLO class id."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [ln.strip() for ln in lines if ln.strip()]


def list_images(directory: str | Path) -> list[Path]:
    return sorted(
        p for p in Path(directory).iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS
    )


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def files_under(root: str | Path) -> list[str]:
    """Sorted POSIX-style relative paths of all files under root (ignoring .gitkeep)."""
    root = Path(root)
    return sorted(
        p.relative_to(root).as_posix()
        for p in root.rglob("*")
        if p.is_file() and p.name != ".gitkeep"
    )


def dataset_fingerprint(root: str | Path) -> str:
    """One sha256 over relative paths + file contents: identifies an exact dataset state."""
    root = Path(root)
    h = hashlib.sha256()
    for rel in files_under(root):
        h.update(rel.encode("utf-8"))
        h.update(sha256_file(root / rel).encode("ascii"))
    return h.hexdigest()


def set_seed(seed: int) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:
        pass


def git_info(cwd: str | Path | None = None) -> dict:
    """Current commit and dirty flag; 'unknown' outside a git repository."""

    def run(*args: str) -> str:
        return subprocess.check_output(
            ["git", *args], cwd=cwd, stderr=subprocess.DEVNULL, text=True
        ).strip()

    try:
        commit = run("rev-parse", "HEAD")
        dirty = bool(run("status", "--porcelain"))
        return {"commit": commit, "short": commit[:7], "dirty": dirty}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": "unknown", "short": "nogit", "dirty": None}


def timestamp() -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S")
