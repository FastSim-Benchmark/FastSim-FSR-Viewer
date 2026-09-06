"""The current-value endpoint selects the last matching immutable reference."""

import random
import struct
from pathlib import Path

import pytest
from fastsim_recording_format import FSRWriter

from fastsim_fsr_viewer import FSRDocument, RangeQuery


def write_values(path: Path) -> Path:
    with path.open("w+b") as port:
        writer = FSRWriter(port)
        writer.write_manifest({"run_id": "current-value-audit"})
        writer.define_schema("number/1", {"schema": "number/1"})
        writer.define_stream("values", "number/1", required=False,
                             media_type="application/octet-stream", payload_codec="float64-le",
                             attributes={"shape": [1], "dtype": "float64"})
        for index in range(60):
            writer.write_record("values", record_sequence=index + 1, source_sequence=index + 1,
                                generation=1 + index // 20, tick=(index % 20) // 2,
                                sim_time_s=((index % 20) // 2) / 10,
                                payload=struct.pack("<d", index + 1))
        writer.finalize(completion={"status": "succeeded"}, last_record_sequence=60,
                        primary_integrity="complete", command_replayable=False)
    return path


@pytest.mark.parametrize("query", [
    RangeQuery(), RangeQuery(generation=1), RangeQuery(generation=2, end_tick=3),
    RangeQuery(generation=2, start_tick=3, end_tick=3),
    RangeQuery(generation=2, end_sim_time_s=.3),
    RangeQuery(start_record_sequence=12, end_record_sequence=22),
    RangeQuery(after_record_sequence=59), RangeQuery(after_record_sequence=60),
    RangeQuery(generation=4), RangeQuery(generation=2, end_tick=3, end_record_sequence=26),
])
def test_current_value_is_last_in_range(tmp_path: Path, query: RangeQuery, monkeypatch) -> None:
    with FSRDocument.open(write_values(tmp_path / "values.fsr")) as document:
        refs = document.record_refs("values", query=query)
        expected = None if not refs else [float(refs[-1].record_sequence)]
        result = document.current_values(["values"], query=query)
        assert result["values"]["values"] == expected


def test_seeded_ranges_match_last_reference_and_decode_at_most_once(tmp_path: Path, monkeypatch) -> None:
    rng = random.Random(20260907)
    with FSRDocument.open(write_values(tmp_path / "values.fsr")) as document:
        decoded = []
        original = document._decode_ref

        def decode(ref):
            decoded.append(ref.record_sequence)
            return original(ref)

        monkeypatch.setattr(document, "_decode_ref", decode)
        for _ in range(500):
            start, end = sorted((rng.randrange(12), rng.randrange(12)))
            query = RangeQuery(generation=rng.randrange(1, 5), start_tick=start, end_tick=end,
                               after_record_sequence=rng.randrange(61))
            refs = document.record_refs("values", query=query)
            decoded.clear()
            result = document.current_values(["values", "values"], query=query)
            assert result["values"]["values"] == (None if not refs else [float(refs[-1].record_sequence)])
            assert decoded == ([] if not refs else [refs[-1].record_sequence])
