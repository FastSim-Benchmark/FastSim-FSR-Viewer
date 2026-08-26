"""Small immutable values shared by the reader, server and CLI."""

from __future__ import annotations

import math
from dataclasses import dataclass

from fastsim_recording_format import FSRLimits


@dataclass(frozen=True, slots=True)
class ViewerLimits:
    """Deployment bounds enforced in addition to the FSR container limits."""

    max_file_bytes: int = 1 << 40
    max_page_records: int = 2_000
    max_timeline_points: int = 20_000
    max_decode_records: int = 100_000
    max_export_records: int = 100_000
    max_training_scalar_values: int = 6_000_000
    max_training_input_bytes: int = 256 << 20
    max_export_bytes: int = 512 << 20
    max_http_response_bytes: int = 128 << 20
    max_image_pixels: int = 64_000_000
    max_request_bytes: int = 1 << 20

    def __post_init__(self) -> None:
        for name in self.__dataclass_fields__:
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive exact integer")

    def fsr_limits(self) -> FSRLimits:
        return FSRLimits(max_file_bytes=self.max_file_bytes)


@dataclass(frozen=True, slots=True)
class RangeQuery:
    """One unambiguous simulation-clock range.

    Tick and simulation-time ranges are mutually exclusive. Either clock requires a
    generation because both clocks restart after reset.
    """

    generation: int | None = None
    start_tick: int | None = None
    end_tick: int | None = None
    start_sim_time_s: float | None = None
    end_sim_time_s: float | None = None
    start_record_sequence: int | None = None
    end_record_sequence: int | None = None
    after_record_sequence: int | None = None

    def __post_init__(self) -> None:
        tick_used = self.start_tick is not None or self.end_tick is not None
        time_used = self.start_sim_time_s is not None or self.end_sim_time_s is not None
        if tick_used and time_used:
            raise ValueError("tick and simulation-time ranges are mutually exclusive")
        if (tick_used or time_used) and self.generation is None:
            raise ValueError("generation is required for tick or simulation-time ranges")
        for name in (
            "generation",
            "start_tick",
            "end_tick",
            "start_record_sequence",
            "end_record_sequence",
            "after_record_sequence",
        ):
            value = getattr(self, name)
            if value is not None and (type(value) is not int or value < 0):
                raise ValueError(f"{name} must be a non-negative exact integer or None")
        for name in ("start_sim_time_s", "end_sim_time_s"):
            value = getattr(self, name)
            if value is not None and (type(value) not in {int, float} or not math.isfinite(float(value)) or value < 0):
                raise ValueError(f"{name} must be a finite non-negative number or None")
        if self.start_tick is not None and self.end_tick is not None and self.start_tick > self.end_tick:
            raise ValueError("start_tick must not exceed end_tick")
        if (
            self.start_record_sequence is not None
            and self.end_record_sequence is not None
            and self.start_record_sequence > self.end_record_sequence
        ):
            raise ValueError("start_record_sequence must not exceed end_record_sequence")
        if (
            self.start_sim_time_s is not None
            and self.end_sim_time_s is not None
            and self.start_sim_time_s > self.end_sim_time_s
        ):
            raise ValueError("start_sim_time_s must not exceed end_sim_time_s")

    def contains(self, generation: int, tick: int, sim_time_s: float | None, record_sequence: int) -> bool:
        if self.start_record_sequence is not None and record_sequence < self.start_record_sequence:
            return False
        if self.end_record_sequence is not None and record_sequence > self.end_record_sequence:
            return False
        if self.after_record_sequence is not None and record_sequence <= self.after_record_sequence:
            return False
        if self.generation is not None and generation != self.generation:
            return False
        if self.start_tick is not None and tick < self.start_tick:
            return False
        if self.end_tick is not None and tick > self.end_tick:
            return False
        if self.start_sim_time_s is not None and (sim_time_s is None or sim_time_s < self.start_sim_time_s):
            return False
        return not (self.end_sim_time_s is not None and (sim_time_s is None or sim_time_s > self.end_sim_time_s))


__all__ = ("RangeQuery", "ViewerLimits")
