"""Tiny dependency-free RGB24 to PNG encoder."""

from __future__ import annotations

import struct
import zlib

from .errors import ViewerExportError, ViewerLimitError

_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def encode_rgb24_png(
    width: int,
    height: int,
    pixels: bytes,
    *,
    max_pixels: int,
    compression_level: int = 6,
) -> bytes:
    if type(width) is not int or type(height) is not int or width < 1 or height < 1:
        raise ViewerExportError("RGB dimensions must be positive exact integers")
    if width > max_pixels // height:
        raise ViewerLimitError(f"RGB frame exceeds the {max_pixels}-pixel Viewer limit")
    expected = width * height * 3
    if len(pixels) != expected:
        raise ViewerExportError(f"RGB frame has {len(pixels)} bytes; expected {expected}")
    if type(compression_level) is not int or not 0 <= compression_level <= 9:
        raise ViewerExportError("PNG compression_level must be an exact integer in [0,9]")
    scanlines = bytearray(height * (width * 3 + 1))
    source_offset = 0
    target_offset = 0
    row_bytes = width * 3
    for _ in range(height):
        scanlines[target_offset] = 0
        target_offset += 1
        scanlines[target_offset : target_offset + row_bytes] = pixels[source_offset : source_offset + row_bytes]
        target_offset += row_bytes
        source_offset += row_bytes
    return (
        _SIGNATURE
        + _chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
        + _chunk(b"IDAT", zlib.compress(scanlines, level=compression_level))
        + _chunk(b"IEND", b"")
    )


def _chunk(kind: bytes, payload: bytes) -> bytes:
    body = kind + payload
    return struct.pack(">I", len(payload)) + body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)


__all__ = ("encode_rgb24_png",)
