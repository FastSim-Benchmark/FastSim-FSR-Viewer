"""Shared provenance values written by every first-party training serializer."""

from __future__ import annotations

from .model import TrainingDataset


def exporter_identity() -> dict[str, str]:
    """Return the installed exporter identity without importing optional frameworks."""

    from .. import __version__

    return {"name": "fastsim-fsr-viewer", "version": __version__}


def selection_metadata(dataset: TrainingDataset) -> dict[str, object]:
    """Describe the exact projected episode bounds represented by an artifact."""

    episodes: list[dict[str, object]] = []
    for episode in dataset.episodes:
        first = episode.steps[0] if episode.steps else None
        last = episode.steps[-1] if episode.steps else None
        episodes.append(
            {
                "episode_index": episode.episode_index,
                "episode_id": episode.episode_id,
                "generation": episode.generation,
                "steps": len(episode.steps),
                "first_tick": None if first is None else first.tick,
                "last_tick": None if last is None else last.tick,
                "first_sim_time_s": None if first is None else first.sim_time_s,
                "last_sim_time_s": None if last is None else last.sim_time_s,
                "terminal": episode.terminal,
                "truncated": episode.truncated,
            }
        )
    return {"truncated": dataset.truncated, "episodes": episodes}


__all__ = ("exporter_identity", "selection_metadata")
