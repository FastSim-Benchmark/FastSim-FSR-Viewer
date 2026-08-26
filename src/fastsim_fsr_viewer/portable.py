"""Bounded conversion of validated portable values into JSON values."""

from __future__ import annotations

import base64
import dataclasses
import hashlib
from collections.abc import Mapping
from typing import Any

from .errors import ViewerLimitError


def to_json_value(
    value: object,
    *,
    include_bytes: bool = False,
    max_nodes: int = 100_000,
    max_depth: int = 32,
    max_binary_bytes: int = 64 << 20,
) -> Any:
    """Detach an immutable typed record without invoking user code.

    Only built-in portable containers and dataclasses from trusted installed packages
    are traversed. Arbitrary object hooks, repr implementations and FSR-provided class
    names are never invoked.
    """

    nodes = 0

    def convert(item: object, depth: int) -> Any:
        nonlocal nodes
        nodes += 1
        if nodes > max_nodes:
            raise ViewerLimitError(f"decoded value exceeds {max_nodes} JSON nodes")
        if depth > max_depth:
            raise ViewerLimitError(f"decoded value exceeds depth {max_depth}")
        if item is None or type(item) in {bool, int, float, str}:
            return item
        if type(item) is bytes:
            raw = item
            if include_bytes:
                if len(raw) > max_binary_bytes:
                    raise ViewerLimitError(f"binary value exceeds {max_binary_bytes} bytes")
                return {"encoding": "base64", "data": base64.b64encode(raw).decode("ascii"), "size_bytes": len(raw)}
            return {"encoding": "omitted", "sha256": hashlib.sha256(raw).hexdigest(), "size_bytes": len(raw)}
        if dataclasses.is_dataclass(item) and not isinstance(item, type):
            return {field.name: convert(getattr(item, field.name), depth + 1) for field in dataclasses.fields(item)}
        if isinstance(item, Mapping):
            result: dict[str, Any] = {}
            for key, nested in item.items():
                if type(key) is not str:
                    raise ViewerLimitError("decoded mapping contains a non-string key")
                result[key] = convert(nested, depth + 1)
            return result
        if isinstance(item, (tuple, list)):
            return [convert(nested, depth + 1) for nested in item]
        raise ViewerLimitError(f"decoded value contains unsupported installed type {type(item).__name__}")

    return convert(value, 0)


__all__ = ("to_json_value",)

