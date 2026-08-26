"""Persistent, rebuildable cache for prepared FSR camera frames.

The cache contains derived data only.  Callers must retain the validated FSR as the
source of truth and may discard or rebuild this directory at any time.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import stat
import tempfile
import threading
from collections.abc import Iterator, Mapping
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

try:  # pragma: no cover - FastSim Viewer currently targets Linux.
    import fcntl
except ImportError:  # pragma: no cover
    fcntl = None  # type: ignore[assignment]


CACHE_SCHEMA_VERSION: Final = "1"
PNG_CODEC_VERSION: Final = "fastsim-viewer-rgb24-png-v1"
_PNG_SIGNATURE: Final = b"\x89PNG\r\n\x1a\n"
_PNG_END: Final = b"\x00\x00\x00\x00IEND\xaeB`\x82"
_SHA256_RE: Final = re.compile(r"[0-9a-f]{64}\Z")
_ENTRY_MANIFEST_SCHEMA: Final = "fastsim-fsr-viewer-prepared-frame/1"
_NAMESPACE_MANIFEST_SCHEMA: Final = "fastsim-fsr-viewer-prepared-namespace/1"
_COMPLETION_MANIFEST_SCHEMA: Final = "fastsim-fsr-viewer-prepared-completion/1"
_MAX_JSON_BYTES: Final = 64 << 10
_MIN_RETAINED_ENTRY_BYTES: Final = 64


class PreparedFrameCacheError(ValueError):
    """A caller attempted an invalid or inconsistent cache operation."""


@dataclass(frozen=True, slots=True)
class PreparedFrame:
    """One verified prepared PNG and its detached JSON metadata."""

    png_bytes: bytes
    metadata: Mapping[str, Any]


@dataclass(frozen=True, slots=True)
class CacheStats:
    """Current persistent and process-local cache counters."""

    root: Path
    total_bytes: int
    namespace_count: int
    complete_namespace_count: int
    entry_count: int
    hits: int
    misses: int
    puts: int


@dataclass(frozen=True, slots=True)
class CleanupResult:
    """Result of enforcing a cache byte bound."""

    bytes_before: int
    bytes_after: int
    namespaces_removed: int


@dataclass(frozen=True, slots=True)
class _TreeInfo:
    path: Path
    size: int
    access_ns: int
    is_directory: bool


def default_cache_root() -> Path:
    """Resolve the Viewer cache root using the XDG base-directory convention."""

    configured = os.environ.get("XDG_CACHE_HOME")
    base = (
        Path(configured).expanduser()
        if configured and Path(configured).expanduser().is_absolute()
        else Path.home() / ".cache"
    )
    return (base / "fastsim-fsr-viewer" / "prepared-frames").resolve(strict=False)


class PreparedFrameCache:
    """Store immutable PNG frames below digest/version-isolated namespaces.

    A completion manifest is deliberately separate from entry manifests.  Startup
    can check :meth:`is_complete` in constant time; :meth:`get` still validates the
    requested entry and degrades missing or corrupt data to a cache miss.
    """

    def __init__(
        self,
        root: Path | str | None = None,
        *,
        cache_schema_version: str = CACHE_SCHEMA_VERSION,
        png_codec_version: str = PNG_CODEC_VERSION,
        max_entry_bytes: int = 256 << 20,
    ) -> None:
        self.root = (Path(root).expanduser() if root is not None else default_cache_root()).resolve(strict=False)
        self.cache_schema_version = _version(cache_schema_version, "cache_schema_version")
        self.png_codec_version = _version(png_codec_version, "png_codec_version")
        if type(max_entry_bytes) is not int or max_entry_bytes < 1:
            raise PreparedFrameCacheError("max_entry_bytes must be a positive exact integer")
        self.max_entry_bytes = max_entry_bytes
        self._thread_lock = threading.RLock()
        self._hits = 0
        self._misses = 0
        self._puts = 0
        self._namespace_budgets: dict[str, int] = {}

    def bind_namespace_budget(self, file_sha256: str, max_bytes: int, expected_entries: int) -> None:
        """Bind a hard retained-byte limit before materializing a frame inventory.

        The small per-entry lower bound keeps an adversarial inventory itself bounded
        by the configured byte budget. Exact encoded sizes remain enforced by every
        subsequent :meth:`put` and by :meth:`mark_complete`.
        """

        digest = _digest(file_sha256)
        budget = _non_negative_int(max_bytes, "max_bytes")
        expected = _non_negative_int(expected_entries, "expected_entries")
        if expected > budget // _MIN_RETAINED_ENTRY_BYTES:
            raise PreparedFrameCacheError(
                f"prepared-frame inventory cannot fit {expected} entries in the {budget}-byte namespace budget"
            )
        with self._locked():
            namespace_size = _tree_size(self._namespace_path(digest))
            if namespace_size > budget:
                raise PreparedFrameCacheError(
                    f"prepared-frame namespace already uses {namespace_size} bytes; budget is {budget}"
                )
            self._namespace_budgets[digest] = budget

    def get(
        self,
        file_sha256: str,
        camera_id: str,
        record_sequence: int,
        *,
        codec_settings: Mapping[str, object] | None = None,
    ) -> PreparedFrame | None:
        """Return a verified frame, or ``None`` for any absent/corrupt entry."""

        digest = _digest(file_sha256)
        key, settings = self._entry_key(camera_id, record_sequence, codec_settings)
        # Entries are immutable and independently verified.  A different process
        # may remove one during cleanup, but that safely becomes a miss; avoiding
        # the writer lock keeps playback reads free of cache-side writes.
        with self._thread_lock:
            namespace = self._namespace_path(digest)
            manifest_path, png_path = self._entry_paths(namespace, key)
            manifest = _read_json_object(manifest_path, _MAX_JSON_BYTES)
            if manifest is None or not self._entry_manifest_matches(
                manifest, digest, camera_id, record_sequence, settings
            ):
                self._misses += 1
                return None
            size = manifest.get("png_size_bytes")
            png_sha256 = manifest.get("png_sha256")
            if type(size) is not int or not 0 < size <= self.max_entry_bytes or not _is_sha256(png_sha256):
                self._misses += 1
                return None
            payload = _read_regular_file(png_path, size)
            if (
                payload is None
                or len(payload) != size
                or not _is_png(payload)
                or hashlib.sha256(payload).hexdigest() != png_sha256
            ):
                self._misses += 1
                return None
            metadata = manifest.get("metadata")
            if type(metadata) is not dict:
                self._misses += 1
                return None
            try:
                detached_metadata = _json_mapping(metadata, "metadata")
            except PreparedFrameCacheError:
                self._misses += 1
                return None
            self._hits += 1
            return PreparedFrame(png_bytes=payload, metadata=detached_metadata)

    def put(
        self,
        file_sha256: str,
        camera_id: str,
        record_sequence: int,
        png_bytes: bytes,
        metadata: Mapping[str, object],
        *,
        codec_settings: Mapping[str, object] | None = None,
    ) -> None:
        """Atomically install one frame and invalidate prior namespace completion."""

        digest = _digest(file_sha256)
        if type(png_bytes) is not bytes or not _is_png(png_bytes):
            raise PreparedFrameCacheError("png_bytes must be an exact bytes object containing a complete PNG")
        if len(png_bytes) > self.max_entry_bytes:
            raise PreparedFrameCacheError(f"PNG exceeds the {self.max_entry_bytes}-byte cache entry limit")
        key, settings = self._entry_key(camera_id, record_sequence, codec_settings)
        detached_metadata = _json_mapping(metadata, "metadata")
        manifest = {
            "schema": _ENTRY_MANIFEST_SCHEMA,
            "file_sha256": digest,
            "cache_schema_version": self.cache_schema_version,
            "png_codec_version": self.png_codec_version,
            "camera_id": camera_id,
            "record_sequence": record_sequence,
            "codec_settings": settings,
            "png_size_bytes": len(png_bytes),
            "png_sha256": hashlib.sha256(png_bytes).hexdigest(),
            "metadata": detached_metadata,
        }
        manifest_payload = _canonical_json(manifest, "entry manifest")
        with self._locked():
            budget = self._namespace_budgets.get(digest)
            namespace = self._namespace_path(digest)
            if budget is not None:
                current_size = _tree_size(namespace)
                manifest_path, png_path = self._entry_paths(namespace, key)
                replaced_size = _replaceable_size(manifest_path) + _replaceable_size(png_path)
                completion_size = _replaceable_size(namespace / "complete.json")
                namespace_manifest_size = 0
                if not os.path.lexists(namespace):
                    namespace_manifest_size = len(
                        _canonical_json(self._namespace_manifest(digest), "namespace manifest")
                    )
                predicted_size = (
                    current_size
                    - replaced_size
                    - completion_size
                    + namespace_manifest_size
                    + len(png_bytes)
                    + len(manifest_payload)
                )
                if predicted_size > budget:
                    raise PreparedFrameCacheError(
                        f"prepared frame would exceed the {budget}-byte namespace budget"
                    )
            namespace = self._ensure_namespace(digest)
            _unlink_regular_or_symlink(namespace / "complete.json")
            manifest_path, png_path = self._entry_paths(namespace, key)
            self._ensure_directory(manifest_path.parent)
            _atomic_write(png_path, png_bytes)
            _atomic_write(manifest_path, manifest_payload)
            self._touch(namespace)
            if budget is not None and _tree_size(namespace) > budget:
                _remove_tree_without_following_links(namespace)
                raise PreparedFrameCacheError(
                    f"prepared frame would exceed the {budget}-byte namespace budget"
                )
            self._puts += 1

    def is_complete(self, file_sha256: str, expected_entries: int, source_size_bytes: int) -> bool:
        """Check the atomic namespace manifest without walking frame entries."""

        digest = _digest(file_sha256)
        expected_entries = _non_negative_int(expected_entries, "expected_entries")
        source_size_bytes = _non_negative_int(source_size_bytes, "source_size_bytes")
        with self._locked():
            namespace = self._namespace_path(digest)
            if not self._namespace_matches(namespace, digest):
                return False
            manifest = _read_json_object(namespace / "complete.json", _MAX_JSON_BYTES)
            complete = False
            if manifest is not None and type(manifest.get("metadata")) is dict:
                complete = manifest == {
                    "schema": _COMPLETION_MANIFEST_SCHEMA,
                    "file_sha256": digest,
                    "cache_schema_version": self.cache_schema_version,
                    "png_codec_version": self.png_codec_version,
                    "expected_entries": expected_entries,
                    "source_size_bytes": source_size_bytes,
                    "metadata": manifest["metadata"],
                }
            if complete:
                self._touch(namespace)
            return complete

    def mark_complete(
        self,
        file_sha256: str,
        expected_entries: int,
        source_size_bytes: int,
        metadata: Mapping[str, object] | None = None,
    ) -> None:
        """Atomically publish completion after all expected frame pairs exist."""

        digest = _digest(file_sha256)
        expected_entries = _non_negative_int(expected_entries, "expected_entries")
        source_size_bytes = _non_negative_int(source_size_bytes, "source_size_bytes")
        detached_metadata = _json_mapping({} if metadata is None else metadata, "completion metadata")
        manifest = {
            "schema": _COMPLETION_MANIFEST_SCHEMA,
            "file_sha256": digest,
            "cache_schema_version": self.cache_schema_version,
            "png_codec_version": self.png_codec_version,
            "expected_entries": expected_entries,
            "source_size_bytes": source_size_bytes,
            "metadata": detached_metadata,
        }
        manifest_payload = _canonical_json(manifest, "completion manifest")
        with self._locked():
            namespace_existed = os.path.lexists(self._namespace_path(digest))
            namespace = self._ensure_namespace(digest)
            actual_entries = self._count_entry_pairs(namespace / "entries")
            if actual_entries != expected_entries:
                raise PreparedFrameCacheError(
                    f"cannot complete namespace with {actual_entries} entries; expected {expected_entries}"
                )
            budget = self._namespace_budgets.get(digest)
            completion_path = namespace / "complete.json"
            if budget is not None:
                predicted_size = _tree_size(namespace) - _replaceable_size(completion_path) + len(manifest_payload)
                if predicted_size > budget:
                    if not namespace_existed:
                        _remove_tree_without_following_links(namespace)
                    raise PreparedFrameCacheError(
                        f"completion manifest would exceed the {budget}-byte namespace budget"
                    )
            _atomic_write(completion_path, manifest_payload)
            self._touch(namespace)
            if budget is not None and _tree_size(namespace) > budget:
                _unlink_regular_or_symlink(completion_path)
                if _tree_size(namespace) > budget:
                    _remove_tree_without_following_links(namespace)
                raise PreparedFrameCacheError(
                    f"completion manifest would exceed the {budget}-byte namespace budget"
                )

    def invalidate_namespace(self, file_sha256: str) -> bool:
        """Remove one digest/version namespace for an explicit rebuild."""

        digest = _digest(file_sha256)
        with self._locked():
            namespace = self._namespace_path(digest)
            if not os.path.lexists(namespace):
                return False
            _remove_tree_without_following_links(namespace)
            return True

    def stats(self) -> CacheStats:
        """Return bounded-tree disk totals plus this instance's hit counters."""

        with self._locked():
            trees = self._namespace_trees()
            complete = 0
            entries = 0
            for tree in trees:
                if not tree.is_directory:
                    continue
                if _read_json_object(tree.path / "complete.json", _MAX_JSON_BYTES) is not None:
                    complete += 1
                entries += self._count_entry_pairs(tree.path / "entries")
            return CacheStats(
                root=self.root,
                total_bytes=sum(tree.size for tree in trees),
                namespace_count=sum(tree.is_directory for tree in trees),
                complete_namespace_count=complete,
                entry_count=entries,
                hits=self._hits,
                misses=self._misses,
                puts=self._puts,
            )

    def cleanup(
        self,
        max_total_bytes: int,
        *,
        protected_file_sha256: str | None = None,
    ) -> CleanupResult:
        """Delete oldest namespaces while preserving an optional attached FSR."""

        max_total_bytes = _non_negative_int(max_total_bytes, "max_total_bytes")
        protected_path = (
            self._namespace_path(_digest(protected_file_sha256)) if protected_file_sha256 is not None else None
        )
        with self._locked():
            trees = self._namespace_trees()
            before = sum(tree.size for tree in trees)
            after = before
            removed = 0
            for tree in sorted(trees, key=lambda item: (item.access_ns, item.path.name)):
                if after <= max_total_bytes:
                    break
                if tree.path == protected_path:
                    continue
                _remove_tree_without_following_links(tree.path)
                after -= tree.size
                removed += 1
            return CleanupResult(bytes_before=before, bytes_after=max(after, 0), namespaces_removed=removed)

    def _entry_key(
        self,
        camera_id: str,
        record_sequence: int,
        codec_settings: Mapping[str, object] | None,
    ) -> tuple[str, dict[str, Any]]:
        if type(camera_id) is not str or not camera_id or len(camera_id.encode("utf-8")) > 4096:
            raise PreparedFrameCacheError("camera_id must be a non-empty string of at most 4096 UTF-8 bytes")
        sequence = _non_negative_int(record_sequence, "record_sequence")
        settings = _json_mapping({} if codec_settings is None else codec_settings, "codec_settings")
        key_bytes = _canonical_json(
            {"camera_id": camera_id, "record_sequence": sequence, "codec_settings": settings}, "entry key"
        )
        return hashlib.sha256(key_bytes).hexdigest(), settings

    def _namespace_path(self, digest: str) -> Path:
        identity = f"{self.cache_schema_version}\0{self.png_codec_version}\0{digest}".encode()
        return self.root / "namespaces" / hashlib.sha256(identity).hexdigest()

    def _ensure_namespace(self, digest: str) -> Path:
        namespace = self._namespace_path(digest)
        self._ensure_directory(namespace)
        manifest_path = namespace / "namespace.json"
        if os.path.lexists(manifest_path):
            if not self._namespace_matches(namespace, digest):
                raise PreparedFrameCacheError("cache namespace identity manifest is corrupt or inconsistent")
        else:
            _atomic_write(manifest_path, _canonical_json(self._namespace_manifest(digest), "namespace manifest"))
        return namespace

    def _namespace_manifest(self, digest: str) -> dict[str, str]:
        return {
            "schema": _NAMESPACE_MANIFEST_SCHEMA,
            "file_sha256": digest,
            "cache_schema_version": self.cache_schema_version,
            "png_codec_version": self.png_codec_version,
        }

    def _namespace_matches(self, namespace: Path, digest: str) -> bool:
        return _read_json_object(namespace / "namespace.json", _MAX_JSON_BYTES) == {
            "schema": _NAMESPACE_MANIFEST_SCHEMA,
            "file_sha256": digest,
            "cache_schema_version": self.cache_schema_version,
            "png_codec_version": self.png_codec_version,
        }

    def _entry_paths(self, namespace: Path, key: str) -> tuple[Path, Path]:
        base = namespace / "entries" / key[:2] / key
        return base.with_suffix(".json"), base.with_suffix(".png")

    def _entry_manifest_matches(
        self,
        manifest: dict[str, Any] | None,
        digest: str,
        camera_id: str,
        record_sequence: int,
        settings: dict[str, Any],
    ) -> bool:
        return bool(
            manifest
            and manifest.get("schema") == _ENTRY_MANIFEST_SCHEMA
            and manifest.get("file_sha256") == digest
            and manifest.get("cache_schema_version") == self.cache_schema_version
            and manifest.get("png_codec_version") == self.png_codec_version
            and manifest.get("camera_id") == camera_id
            and manifest.get("record_sequence") == record_sequence
            and manifest.get("codec_settings") == settings
        )

    def _touch(self, namespace: Path) -> None:
        marker = namespace / ".access"
        try:
            info = marker.lstat()
            if stat.S_ISREG(info.st_mode):
                os.utime(marker, None, follow_symlinks=False)
                return
        except OSError:
            pass
        _atomic_write(marker, b"")

    def _ensure_directory(self, directory: Path) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        relative = directory.relative_to(self.root)
        current = self.root
        for part in relative.parts:
            current /= part
            with suppress(FileExistsError):
                current.mkdir()
            info = current.lstat()
            if not stat.S_ISDIR(info.st_mode):
                raise PreparedFrameCacheError(f"cache path component is not a directory: {current}")

    def _count_entry_pairs(self, entries: Path) -> int:
        pairs: dict[tuple[Path, str], int] = {}
        for path, info in _walk_without_following_links(entries):
            if not stat.S_ISREG(info.st_mode) or path.suffix not in {".json", ".png"}:
                continue
            token = (path.parent, path.stem)
            pairs[token] = pairs.get(token, 0) | (1 if path.suffix == ".json" else 2)
        return sum(flags == 3 for flags in pairs.values())

    def _namespace_trees(self) -> list[_TreeInfo]:
        parent = self.root / "namespaces"
        try:
            children = list(os.scandir(parent))
        except OSError:
            return []
        result: list[_TreeInfo] = []
        for child in children:
            path = Path(child.path)
            try:
                child_info = child.stat(follow_symlinks=False)
            except OSError:
                continue
            is_directory = stat.S_ISDIR(child_info.st_mode)
            size = _tree_size(path) if is_directory else child_info.st_size
            access_ns = child_info.st_mtime_ns
            if is_directory:
                try:
                    marker = (path / ".access").lstat()
                    if stat.S_ISREG(marker.st_mode):
                        access_ns = marker.st_mtime_ns
                except OSError:
                    pass
            result.append(_TreeInfo(path=path, size=size, access_ns=access_ns, is_directory=is_directory))
        return result

    @contextmanager
    def _locked(self) -> Iterator[None]:
        with self._thread_lock:
            self._ensure_directory(self.root)
            flags = os.O_CREAT | os.O_RDWR
            if hasattr(os, "O_NOFOLLOW"):
                flags |= os.O_NOFOLLOW
            try:
                descriptor = os.open(self.root / ".cache.lock", flags, 0o600)
            except OSError as exc:
                raise PreparedFrameCacheError("cannot acquire prepared-cache lock") from exc
            try:
                if fcntl is not None:
                    fcntl.flock(descriptor, fcntl.LOCK_EX)
                yield
            finally:
                if fcntl is not None:
                    fcntl.flock(descriptor, fcntl.LOCK_UN)
                os.close(descriptor)


def _version(value: str, name: str) -> str:
    if type(value) is not str or not value or len(value.encode("utf-8")) > 256 or "\x00" in value:
        raise PreparedFrameCacheError(f"{name} must be a non-empty string of at most 256 UTF-8 bytes")
    return value


def _digest(value: str) -> str:
    if type(value) is not str or _SHA256_RE.fullmatch(value) is None:
        raise PreparedFrameCacheError("file_sha256 must be a validated lowercase SHA-256 hex digest")
    return value


def _is_sha256(value: object) -> bool:
    return type(value) is str and _SHA256_RE.fullmatch(value) is not None


def _non_negative_int(value: int, name: str) -> int:
    if type(value) is not int or value < 0:
        raise PreparedFrameCacheError(f"{name} must be a non-negative exact integer")
    return value


def _json_mapping(value: Mapping[str, object], name: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise PreparedFrameCacheError(f"{name} must be a mapping")
    payload = _canonical_json(dict(value), name)
    detached = json.loads(payload)
    if type(detached) is not dict:
        raise PreparedFrameCacheError(f"{name} must be a JSON object")
    return detached


def _canonical_json(value: object, name: str) -> bytes:
    _validate_json(value, name=name, depth=0)
    try:
        payload = json.dumps(value, allow_nan=False, ensure_ascii=False, separators=(",", ":"), sort_keys=True).encode()
    except (TypeError, ValueError) as exc:
        raise PreparedFrameCacheError(f"{name} must contain only finite JSON values") from exc
    if len(payload) > _MAX_JSON_BYTES:
        raise PreparedFrameCacheError(f"{name} exceeds the {_MAX_JSON_BYTES}-byte limit")
    return payload


def _validate_json(value: object, *, name: str, depth: int) -> None:
    if depth > 16:
        raise PreparedFrameCacheError(f"{name} exceeds the maximum nesting depth")
    if value is None or type(value) in {bool, str}:
        return
    if type(value) is int:
        return
    if type(value) is float:
        if not math.isfinite(value):
            raise PreparedFrameCacheError(f"{name} contains a non-finite number")
        return
    if type(value) is list:
        for item in value:
            _validate_json(item, name=name, depth=depth + 1)
        return
    if type(value) is dict:
        for key, item in value.items():
            if type(key) is not str:
                raise PreparedFrameCacheError(f"{name} contains a non-string key")
            _validate_json(item, name=name, depth=depth + 1)
        return
    raise PreparedFrameCacheError(f"{name} contains unsupported type {type(value).__name__}")


def _is_png(payload: bytes) -> bool:
    return (
        len(payload) >= len(_PNG_SIGNATURE) + len(_PNG_END)
        and payload.startswith(_PNG_SIGNATURE)
        and payload.endswith(_PNG_END)
    )


def _atomic_write(path: Path, payload: bytes) -> None:
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        os.fchmod(descriptor, 0o600)
        view = memoryview(payload)
        while view:
            written = os.write(descriptor, view)
            if written == 0:
                raise OSError("short cache write")
            view = view[written:]
        os.fsync(descriptor)
        os.close(descriptor)
        descriptor = -1
        os.replace(temporary, path)
        directory_fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        if descriptor >= 0:
            os.close(descriptor)
        with suppress(FileNotFoundError):
            temporary.unlink()


def _read_regular_file(path: Path, expected_size: int) -> bytes | None:
    flags = os.O_RDONLY
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    try:
        descriptor = os.open(path, flags)
    except OSError:
        return None
    try:
        info = os.fstat(descriptor)
        if not stat.S_ISREG(info.st_mode) or info.st_size != expected_size:
            return None
        chunks: list[bytes] = []
        remaining = expected_size
        while remaining:
            chunk = os.read(descriptor, min(remaining, 1 << 20))
            if not chunk:
                return None
            chunks.append(chunk)
            remaining -= len(chunk)
        if os.read(descriptor, 1):
            return None
        return b"".join(chunks)
    except OSError:
        return None
    finally:
        os.close(descriptor)


def _read_json_object(path: Path, max_bytes: int) -> dict[str, Any] | None:
    try:
        size = path.lstat().st_size
    except OSError:
        return None
    if size < 2 or size > max_bytes:
        return None
    payload = _read_regular_file(path, size)
    if payload is None:
        return None
    try:
        value = json.loads(payload)
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None
    return value if type(value) is dict else None


def _replaceable_size(path: Path) -> int:
    try:
        info = path.lstat()
    except OSError:
        return 0
    if stat.S_ISDIR(info.st_mode):
        raise PreparedFrameCacheError(f"expected cache file but found directory: {path}")
    return info.st_size


def _unlink_regular_or_symlink(path: Path) -> None:
    try:
        info = path.lstat()
    except FileNotFoundError:
        return
    if stat.S_ISDIR(info.st_mode):
        raise PreparedFrameCacheError(f"expected cache file but found directory: {path}")
    path.unlink()


def _walk_without_following_links(root: Path) -> Iterator[tuple[Path, os.stat_result]]:
    try:
        entries = list(os.scandir(root))
    except OSError:
        return
    for entry in entries:
        path = Path(entry.path)
        try:
            info = entry.stat(follow_symlinks=False)
        except OSError:
            continue
        yield path, info
        if stat.S_ISDIR(info.st_mode):
            yield from _walk_without_following_links(path)


def _tree_size(root: Path) -> int:
    try:
        root_info = root.lstat()
    except OSError:
        return 0
    return root_info.st_size + sum(info.st_size for _, info in _walk_without_following_links(root))


def _remove_tree_without_following_links(root: Path) -> None:
    try:
        info = root.lstat()
    except FileNotFoundError:
        return
    if not stat.S_ISDIR(info.st_mode):
        root.unlink()
        return
    for path, child_info in list(_walk_without_following_links(root)):
        if stat.S_ISDIR(child_info.st_mode):
            continue
        with suppress(FileNotFoundError):
            path.unlink()
    directories = [path for path, child_info in _walk_without_following_links(root) if stat.S_ISDIR(child_info.st_mode)]
    for directory in sorted(directories, key=lambda item: len(item.parts), reverse=True):
        with suppress(FileNotFoundError):
            directory.rmdir()
    root.rmdir()


__all__ = (
    "CACHE_SCHEMA_VERSION",
    "PNG_CODEC_VERSION",
    "CacheStats",
    "CleanupResult",
    "PreparedFrame",
    "PreparedFrameCache",
    "PreparedFrameCacheError",
    "default_cache_root",
)
