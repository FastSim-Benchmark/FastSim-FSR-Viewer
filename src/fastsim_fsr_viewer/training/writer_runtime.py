"""Small, optional control hooks for long-running training serializers."""

from __future__ import annotations

from pathlib import Path

from .registry import TrainingExportRuntime


def checkpoint(runtime: TrainingExportRuntime | None) -> None:
    if runtime is not None:
        runtime.checkpoint()


def report(runtime: TrainingExportRuntime | None, value: float, detail: str) -> None:
    if runtime is not None:
        runtime.report(value, detail)


def enforce_tree_limit(runtime: TrainingExportRuntime | None, root: Path) -> int:
    """Bound regular output files without following links outside ``root``."""

    checkpoint(runtime)
    total = 0
    for path in root.rglob("*"):
        if path.is_symlink():
            raise ValueError("training serializers may not create symbolic links")
        if path.is_file():
            total += path.stat().st_size
            if runtime is not None:
                runtime.enforce_bytes(total)
    return total


__all__ = ("checkpoint", "enforce_tree_limit", "report")
