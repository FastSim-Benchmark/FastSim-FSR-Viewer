from __future__ import annotations

import json
import os
import stat
from pathlib import Path

import pytest

from fastsim_fsr_viewer.cache import (
    PreparedFrameCache,
    PreparedFrameCacheError,
    default_cache_root,
)
from fastsim_fsr_viewer.png import encode_rgb24_png

DIGEST_A = "a" * 64
DIGEST_B = "b" * 64


def _png(value: int = 20) -> bytes:
    return encode_rgb24_png(2, 1, bytes([value, 10, 30, 40, 50, 60]), max_pixels=2, compression_level=1)


def _namespace_for(root: Path, digest: str) -> Path:
    for manifest_path in (root / "namespaces").glob("*/namespace.json"):
        if json.loads(manifest_path.read_text())["file_sha256"] == digest:
            return manifest_path.parent
    raise AssertionError(f"namespace not found for {digest}")


def test_default_root_uses_absolute_xdg_and_falls_back_for_relative_value(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    xdg = tmp_path / "xdg"
    monkeypatch.setenv("XDG_CACHE_HOME", str(xdg))
    assert default_cache_root() == (xdg / "fastsim-fsr-viewer" / "prepared-frames").resolve()

    monkeypatch.setenv("XDG_CACHE_HOME", "relative-cache")
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    assert default_cache_root() == (tmp_path / "home/.cache/fastsim-fsr-viewer/prepared-frames").resolve()


def test_put_get_completion_and_exact_metadata_round_trip(tmp_path: Path) -> None:
    cache = PreparedFrameCache(tmp_path / "cache")
    metadata = {
        "record_sequence": 17,
        "generation": 2,
        "tick": 41,
        "sim_time_s": 1.25,
        "dimensions": [2, 1],
    }
    settings = {"compression_level": 1}

    assert cache.get(DIGEST_A, "overview", 17, codec_settings=settings) is None
    cache.put(DIGEST_A, "overview", 17, _png(), metadata, codec_settings=settings)
    assert not cache.is_complete(DIGEST_A, 1, 1234)
    with pytest.raises(PreparedFrameCacheError, match="expected 2"):
        cache.mark_complete(DIGEST_A, 2, 1234)

    cache.mark_complete(DIGEST_A, 1, 1234, {"prepared_at": "test"})
    assert cache.is_complete(DIGEST_A, 1, 1234)
    assert not cache.is_complete(DIGEST_A, 1, 1235)
    access_marker = _namespace_for(cache.root, DIGEST_A) / ".access"
    os.utime(access_marker, ns=(3_000_000_000, 3_000_000_000))
    frame = cache.get(DIGEST_A, "overview", 17, codec_settings=settings)
    assert frame is not None
    assert frame.png_bytes == _png()
    assert frame.metadata == metadata
    assert access_marker.stat().st_mtime_ns == 3_000_000_000  # A runtime hit performs no cache-side write.
    assert cache.get(DIGEST_A, "overview", 17, codec_settings={"compression_level": 6}) is None

    stats = cache.stats()
    assert stats.namespace_count == 1
    assert stats.complete_namespace_count == 1
    assert stats.entry_count == 1
    assert stats.hits == 1 and stats.misses == 2 and stats.puts == 1


def test_camera_and_version_namespaces_are_path_safe_and_isolated(tmp_path: Path) -> None:
    root = tmp_path / "cache"
    dangerous_camera = "../../outside/camera\\name/摄像头"
    first = PreparedFrameCache(root, cache_schema_version="1", png_codec_version="png/one")
    first.put(DIGEST_A, dangerous_camera, 5, _png(), {"tick": 5})
    first.mark_complete(DIGEST_A, 1, 999)

    assert not (tmp_path / "outside").exists()
    for path in root.rglob("*"):
        assert dangerous_camera not in path.name
        assert "outside" not in path.name
    second = PreparedFrameCache(root, cache_schema_version="1", png_codec_version="png/two")
    assert second.get(DIGEST_A, dangerous_camera, 5) is None
    assert not second.is_complete(DIGEST_A, 1, 999)
    second.put(DIGEST_A, dangerous_camera, 5, _png(21), {"tick": 5})
    assert first.get(DIGEST_A, dangerous_camera, 5).png_bytes == _png()  # type: ignore[union-attr]
    assert second.get(DIGEST_A, dangerous_camera, 5).png_bytes == _png(21)  # type: ignore[union-attr]
    assert first.stats().namespace_count == 2


def test_corrupt_or_symlinked_entry_is_a_miss_even_when_namespace_is_complete(tmp_path: Path) -> None:
    cache = PreparedFrameCache(tmp_path / "cache")
    cache.put(DIGEST_A, "overview", 1, _png(), {"tick": 1})
    cache.mark_complete(DIGEST_A, 1, 100)
    namespace = _namespace_for(cache.root, DIGEST_A)
    png_path = next((namespace / "entries").rglob("*.png"))
    png_path.write_bytes(b"corrupt")

    assert cache.is_complete(DIGEST_A, 1, 100)  # constant-time completion check
    assert cache.get(DIGEST_A, "overview", 1) is None

    external = tmp_path / "external.png"
    external.write_bytes(_png())
    png_path.unlink()
    png_path.symlink_to(external)
    assert cache.get(DIGEST_A, "overview", 1) is None
    assert external.read_bytes() == _png()


def test_put_invalidates_completion_and_explicit_invalidation_is_scoped(tmp_path: Path) -> None:
    cache = PreparedFrameCache(tmp_path / "cache")
    cache.put(DIGEST_A, "cam", 1, _png(), {"tick": 1})
    cache.mark_complete(DIGEST_A, 1, 100)
    cache.put(DIGEST_A, "cam", 2, _png(21), {"tick": 2})
    assert not cache.is_complete(DIGEST_A, 2, 100)
    cache.mark_complete(DIGEST_A, 2, 100)

    cache.put(DIGEST_B, "cam", 1, _png(), {"tick": 1})
    assert cache.invalidate_namespace(DIGEST_A)
    assert not cache.invalidate_namespace(DIGEST_A)
    assert cache.get(DIGEST_A, "cam", 1) is None
    assert cache.get(DIGEST_B, "cam", 1) is not None


def test_cleanup_removes_oldest_namespaces_without_following_symlinks(tmp_path: Path) -> None:
    cache = PreparedFrameCache(tmp_path / "cache")
    for digest, value in ((DIGEST_A, 20), (DIGEST_B, 21)):
        cache.put(digest, "cam", 1, _png(value), {"tick": 1})
        cache.mark_complete(digest, 1, 100)
    namespace_a = _namespace_for(cache.root, DIGEST_A)
    namespace_b = _namespace_for(cache.root, DIGEST_B)
    os.utime(namespace_a / ".access", ns=(1_000_000_000, 1_000_000_000))
    os.utime(namespace_b / ".access", ns=(2_000_000_000, 2_000_000_000))

    external = tmp_path / "must-survive"
    external.mkdir()
    (external / "large.bin").write_bytes(b"x" * 10_000)
    (namespace_a / "external-link").symlink_to(external, target_is_directory=True)
    size_a = _size_without_following_links(namespace_a)
    before = cache.stats().total_bytes
    result = cache.cleanup(before - size_a)

    assert result.bytes_before == before
    assert result.bytes_after <= before - size_a
    assert result.namespaces_removed == 1
    assert not os.path.lexists(namespace_a)
    assert namespace_b.exists()
    assert (external / "large.bin").read_bytes() == b"x" * 10_000


def test_cleanup_never_evicts_the_protected_current_namespace(tmp_path: Path) -> None:
    cache = PreparedFrameCache(tmp_path / "cache")
    for digest in (DIGEST_A, DIGEST_B):
        cache.put(digest, "cam", 1, _png(), {"tick": 1})
        cache.mark_complete(digest, 1, 100)

    result = cache.cleanup(0, protected_file_sha256=DIGEST_A)

    assert result.namespaces_removed == 1
    assert result.bytes_after > 0  # The protection takes precedence over the byte target.
    assert cache.get(DIGEST_A, "cam", 1) is not None
    assert cache.get(DIGEST_B, "cam", 1) is None


def test_namespace_budget_rejects_an_impossible_inventory_before_writing(tmp_path: Path) -> None:
    cache = PreparedFrameCache(tmp_path / "cache")

    with pytest.raises(PreparedFrameCacheError, match="inventory cannot fit"):
        cache.bind_namespace_budget(DIGEST_A, 127, expected_entries=2)

    assert cache.stats().namespace_count == 0


def test_namespace_budget_is_enforced_by_each_put_and_completion_write(tmp_path: Path) -> None:
    probe = PreparedFrameCache(tmp_path / "probe")
    probe.put(DIGEST_A, "cam", 1, _png(), {"tick": 1})
    one_entry_bytes = probe.stats().total_bytes

    rejected = PreparedFrameCache(tmp_path / "rejected")
    rejected.bind_namespace_budget(DIGEST_A, one_entry_bytes - 1, expected_entries=1)
    with pytest.raises(PreparedFrameCacheError, match="namespace budget"):
        rejected.put(DIGEST_A, "cam", 1, _png(), {"tick": 1})
    assert rejected.stats().total_bytes <= one_entry_bytes - 1

    bounded = PreparedFrameCache(tmp_path / "bounded")
    bounded.bind_namespace_budget(DIGEST_A, one_entry_bytes, expected_entries=1)
    bounded.put(DIGEST_A, "cam", 1, _png(), {"tick": 1})
    with pytest.raises(PreparedFrameCacheError, match="completion manifest"):
        bounded.mark_complete(DIGEST_A, 1, 100)
    assert bounded.stats().total_bytes <= one_entry_bytes
    assert not bounded.is_complete(DIGEST_A, 1, 100)


def test_empty_namespace_budget_failure_leaves_no_over_budget_namespace(tmp_path: Path) -> None:
    cache = PreparedFrameCache(tmp_path / "cache")
    cache.bind_namespace_budget(DIGEST_A, 0, expected_entries=0)

    with pytest.raises(PreparedFrameCacheError, match="completion manifest"):
        cache.mark_complete(DIGEST_A, 0, 100)

    stats = cache.stats()
    assert stats.namespace_count == 0
    assert stats.total_bytes == 0


def test_invalid_inputs_fail_before_writing(tmp_path: Path) -> None:
    cache = PreparedFrameCache(tmp_path / "cache", max_entry_bytes=32)
    with pytest.raises(PreparedFrameCacheError, match="lowercase"):
        cache.get("A" * 64, "cam", 1)
    with pytest.raises(PreparedFrameCacheError, match="complete PNG"):
        cache.put(DIGEST_A, "cam", 1, b"not png", {})
    with pytest.raises(PreparedFrameCacheError, match="entry limit"):
        cache.put(DIGEST_A, "cam", 1, _png(), {})
    with pytest.raises(PreparedFrameCacheError, match="non-negative"):
        cache.is_complete(DIGEST_A, -1, 10)
    assert cache.stats().namespace_count == 0


def _size_without_following_links(root: Path) -> int:
    total = root.lstat().st_size
    pending = [root]
    while pending:
        directory = pending.pop()
        for entry in os.scandir(directory):
            info = entry.stat(follow_symlinks=False)
            total += info.st_size
            if stat.S_ISDIR(info.st_mode):
                pending.append(Path(entry.path))
    return total
