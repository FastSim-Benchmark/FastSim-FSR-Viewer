from __future__ import annotations

import json
import math
import struct
from io import BytesIO
from pathlib import Path
from typing import Literal

from fastsim_recording_format import FSRWriter, GapRecord
from PIL import Image

DIGEST_A = "a" * 64
DIGEST_B = "b" * 64
COMPRESSED_RGB_FAILURES = (
    ("malformed", "payload is invalid"),
    ("wrong_format", "codec received"),
    ("dimensions", "dimensions"),
    ("mode", "mode must be RGB"),
)


def write_fixture(
    path: Path,
    *,
    external_uri: bool = False,
    omit_second_pose: bool = False,
    second_profile_overrides: dict[str, object] | None = None,
    second_focal_override: float | None = None,
    rgb_encoding: str = "raw",
    rgb_defect: str | None = None,
    integrity: Literal["structural", "fast", "strong"] | None = None,
) -> Path:
    if rgb_encoding not in {"raw", "jpeg", "png"}:
        raise ValueError("rgb_encoding must be 'raw', 'jpeg', or 'png'")
    if rgb_defect not in {None, "malformed", "wrong_format", "dimensions", "mode"}:
        raise ValueError("rgb_defect is not supported")
    if rgb_defect is not None and rgb_encoding == "raw":
        raise ValueError("rgb_defect requires a compressed RGB encoding")
    profile_a = calibration_profile(320, 180, 70.0, DIGEST_A)
    profile_b = calibration_profile(320, 180, 65.0, DIGEST_B)
    if second_profile_overrides:
        profile_b.update(second_profile_overrides)
    focal_a = focal_from_horizontal_fov(320, 70.0)
    focal_b = focal_from_horizontal_fov(320, 65.0) if second_focal_override is None else second_focal_override
    with path.open("w+b") as port:
        writer = FSRWriter(port) if integrity is None else FSRWriter(port, integrity=integrity)
        writer.write_manifest(
            {
                "schema": "fastsim-run-manifest/1",
                "run_id": "viewer-fixture",
                "plan_digest": "1" * 64,
                "simulation_contract_digest": "2" * 64,
                "backend": {"alias": "isaaclab", "provider_version": "0.10.0"},
                "asset_provenance": {
                    "source": "https://example.invalid/never-fetch" if external_uri else "asset://fixture"
                },
            }
        )
        schemas = {
            "fastsim-control/1": "fastsim-control/1",
            "fastsim-applied-control-frame/1": "fastsim-applied-control-frame/1",
            "fastsim-control-result/1": "fastsim-control-result/1",
            "fastsim-run-lifecycle-envelope/1": "fastsim-run-lifecycle-envelope/1",
            "fastsim-plugin-event-envelope/1": "fastsim-plugin-event-envelope/1",
            "fastsim-observation-selection/1": "fastsim-observation-selection/1",
            "sensor.camera.rgb/1": "sensor.camera.rgb@1",
            "sensor.camera.intrinsics/1": "sensor.camera.intrinsics@1",
            "sensor.camera.extrinsics-translation/1": "sensor.camera.extrinsics-translation@1",
            "sensor.camera.extrinsics-quaternion-xyzw/1": "sensor.camera.extrinsics-quaternion-xyzw@1",
        }
        for schema_id, schema in schemas.items():
            writer.define_schema(schema_id, {"schema": schema})
        define_json(writer, "control.authored", "fastsim-control/1", "control.authored", required=True)
        define_json(
            writer,
            "control.applied",
            "fastsim-applied-control-frame/1",
            "control.applied",
            required=True,
            codec="fastsim-applied-control-frame-json-v1",
        )
        define_json(
            writer,
            "control.results",
            "fastsim-control-result/1",
            "control.results",
            required=True,
            codec="fastsim-control-result-json-v1",
        )
        define_json(writer, "run.lifecycle", "fastsim-run-lifecycle-envelope/1", "run.lifecycle", required=True)
        define_json(writer, "plugin.events", "fastsim-plugin-event-envelope/1", "plugin.events", required=True)
        define_json(
            writer,
            "observations.numeric",
            "fastsim-observation-selection/1",
            "observations.numeric",
            required=False,
            codec="fastsim-observation-json-v1",
        )
        camera_attributes = {
            "camera": "overview",
            "calibration_digest": DIGEST_A,
            "shape": [180, 320, 3],
            "dtype": "uint8",
            "layout": "HWC",
            "color_space": "srgb",
            "kind": "media",
        }
        media_type, payload_codec = {
            "raw": ("image/rgb", "rgb24-srgb"),
            "jpeg": ("image/jpeg", "jpeg-rgb24-srgb"),
            "png": ("image/png", "png-rgb24-srgb"),
        }[rgb_encoding]
        writer.define_stream(
            "cameras.overview.rgb",
            "sensor.camera.rgb/1",
            required=False,
            media_type=media_type,
            payload_codec=payload_codec,
            attributes=camera_attributes,
        )
        define_calibration(writer, "intrinsics", "sensor.camera.intrinsics/1", [3, 3], DIGEST_A)
        define_calibration(
            writer,
            "extrinsics.translation",
            "sensor.camera.extrinsics-translation/1",
            [3],
            DIGEST_A,
        )
        define_calibration(
            writer,
            "extrinsics.quaternion_xyzw",
            "sensor.camera.extrinsics-quaternion-xyzw/1",
            [4],
            DIGEST_A,
        )

        sequence = 1
        sources: dict[str, int] = {}

        def write(
            stream: str,
            tick: int,
            sim_time_s: float,
            payload: bytes,
            *,
            attributes: dict[str, object] | None = None,
        ) -> None:
            nonlocal sequence
            sources[stream] = sources.get(stream, 0) + 1
            writer.write_record(
                stream,
                record_sequence=sequence,
                source_sequence=sources[stream],
                generation=1,
                tick=tick,
                sim_time_s=sim_time_s,
                attributes=attributes,
                payload=payload,
            )
            sequence += 1

        write("run.lifecycle", 0, 0.0, encoded({"event_kind": "started", "run_id": "viewer-fixture"}))
        write_calibration(write, 0, 0.0, DIGEST_A, profile_a, focal_a)
        write(
            "cameras.overview.rgb",
            0,
            0.0,
            encoded_rgb(320, 180, 20, rgb_encoding, defect=rgb_defect),
            attributes={"camera": "overview", "camera_role": "rgb", "calibration_digest": DIGEST_A},
        )
        write(
            "observations.numeric",
            1,
            1 / 60,
            encoded({"values": {"robot.joint_position": [0.1, 0.2, 0.3]}, "barrier": False}),
        )
        write("control.authored", 1, 1 / 60, encoded({"schema_version": "fastsim-control/1", "chunk_id": "c1"}))
        write(
            "control.applied",
            1,
            1 / 60,
            encoded({"schema_version": "fastsim-applied-control-frame/1", "chunk_id": "c1", "values": [0.1]}),
        )
        writer.write_gap(
            GapRecord(
                stream_id="observations.numeric",
                reason="drop_oldest",
                first_record_sequence=sequence,
                last_record_sequence=sequence,
                first_source_sequence=sources["observations.numeric"] + 1,
                last_source_sequence=sources["observations.numeric"] + 1,
                generation=1,
                first_tick=2,
                last_tick=2,
                item_count=1,
                byte_count=128,
            )
        )
        sources["observations.numeric"] += 1
        sequence += 1
        # A missing-pose fixture deliberately reuses the old digest. This proves that
        # calibration cannot silently borrow an older same-digest pose.
        second_digest = DIGEST_A if omit_second_pose else DIGEST_B
        second_profile = profile_a if omit_second_pose else profile_b
        second_focal = focal_a if omit_second_pose else focal_b
        # The RGB record may precede the matching intrinsics declaration at the same tick.
        write(
            "cameras.overview.rgb",
            2,
            2 / 60,
            encoded_rgb(320, 180, 90, rgb_encoding, defect=rgb_defect),
            attributes={"camera": "overview", "camera_role": "rgb", "calibration_digest": second_digest},
        )
        write_calibration(
            write,
            2,
            2 / 60,
            second_digest,
            second_profile,
            second_focal,
            include_pose=not omit_second_pose,
        )
        write("plugin.events", 2, 2 / 60, encoded({"qualified_topic": "fixture.ready", "payload": {"ok": True}}))
        write("control.results", 3, 3 / 60, encoded({"schema_version": "fastsim-control-result/1", "chunk_id": "c1"}))
        write("run.lifecycle", 3, 3 / 60, encoded({"event_kind": "terminal_semantic_cut", "run_id": "viewer-fixture"}))
        writer.finalize(
            completion={"status": "succeeded", "reason_code": "MISSION_SUCCEEDED"},
            last_record_sequence=sequence - 1,
            primary_integrity="degraded",
            command_replayable=True,
        )
    return path


def define_json(
    writer: FSRWriter,
    stream_id: str,
    schema_id: str,
    kind: str,
    *,
    required: bool,
    codec: str = "fastsim-json-v1",
) -> None:
    writer.define_stream(
        stream_id,
        schema_id,
        required=required,
        media_type="application/json",
        payload_codec=codec,
        attributes={"kind": kind},
    )


def define_calibration(writer: FSRWriter, role: str, schema_id: str, shape: list[int], digest: str) -> None:
    writer.define_stream(
        f"cameras.overview.{role}",
        schema_id,
        required=False,
        media_type="application/octet-stream",
        payload_codec="float64-le",
        attributes={
            "camera": "overview",
            "camera_role": role.split(".")[-1],
            "calibration_digest": digest,
            "dtype": "float64",
            "kind": "calibration",
            "shape": shape,
        },
    )


def write_calibration(
    write,
    tick: int,
    time_s: float,
    digest: str,
    profile: dict[str, object],
    focal: float,
    *,
    include_pose: bool = True,
) -> None:
    common = {"camera": "overview", "calibration_digest": digest}
    write(
        "cameras.overview.intrinsics",
        tick,
        time_s,
        struct.pack("<9d", focal, 0.0, 160.0, 0.0, focal, 90.0, 0.0, 0.0, 1.0),
        attributes={**common, "camera_role": "intrinsics", "calibration_declaration": True, "calibration": profile},
    )
    if include_pose:
        write(
            "cameras.overview.extrinsics.translation",
            tick,
            time_s,
            struct.pack("<3d", 2.2, -2.2, 1.6),
            attributes={**common, "camera_role": "translation"},
        )
        write(
            "cameras.overview.extrinsics.quaternion_xyzw",
            tick,
            time_s,
            struct.pack("<4d", 0.0, 0.0, 0.0, 1.0),
            attributes={**common, "camera_role": "quaternion_xyzw"},
        )


def calibration_profile(width: int, height: int, fov: float, digest: str) -> dict[str, object]:
    return {
        "calibration_digest": digest,
        "width_px": width,
        "height_px": height,
        "near_plane_m": 0.05,
        "far_plane_m": 20.0,
        "horizontal_fov_degrees": fov,
        "projection_model": "pinhole",
        "distortion_model": "none",
        "distortion_parameters": [],
        "pixel_convention": "center",
        "optical_frame_convention": "opencv",
    }


def focal_from_horizontal_fov(width: int, fov: float) -> float:
    return width / (2.0 * math.tan(math.radians(fov) / 2.0))


def encoded(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")


def rgb(width: int, height: int, offset: int) -> bytes:
    pixel = bytes((offset % 256, (offset + 40) % 256, (offset + 90) % 256))
    return pixel * (width * height)


def encoded_rgb(width: int, height: int, offset: int, encoding: str, *, defect: str | None = None) -> bytes:
    raw = rgb(width, height, offset)
    if encoding == "raw":
        return raw
    if defect == "malformed":
        return b"not-a-valid-compressed-image"
    actual_encoding = {"jpeg": "png", "png": "jpeg"}[encoding] if defect == "wrong_format" else encoding
    actual_width = width - 1 if defect == "dimensions" else width
    actual_height = height
    mode = "L" if defect == "mode" else "RGB"
    pixels = (
        bytes([offset % 256]) * (actual_width * actual_height)
        if mode == "L"
        else rgb(actual_width, actual_height, offset)
    )
    output = BytesIO()
    with Image.frombytes(mode, (actual_width, actual_height), pixels) as image:
        if actual_encoding == "jpeg":
            image.save(output, format="JPEG", quality=92, subsampling=0)
        else:
            image.save(output, format="PNG")
    return output.getvalue()


def write_bulk_observation_fixture(path: Path, *, count: int, value_bytes: int) -> Path:
    with path.open("w+b") as port:
        writer = FSRWriter(port)
        writer.write_manifest(
            {
                "schema": "fastsim-run-manifest/1",
                "run_id": "viewer-bulk-fixture",
                "plan_digest": "3" * 64,
                "simulation_contract_digest": "4" * 64,
                "backend": {"alias": "isaaclab", "provider_version": "0.10.0"},
            }
        )
        writer.define_schema(
            "fastsim-observation-selection/1",
            {"schema": "fastsim-observation-selection/1"},
        )
        define_json(
            writer,
            "observations.bulk",
            "fastsim-observation-selection/1",
            "observations.numeric",
            required=False,
            codec="fastsim-observation-json-v1",
        )
        payload = encoded({"values": {"payload": "x" * value_bytes}, "barrier": False})
        for index in range(count):
            sequence = index + 1
            writer.write_record(
                "observations.bulk",
                record_sequence=sequence,
                source_sequence=sequence,
                generation=1,
                tick=index,
                sim_time_s=index / 60,
                attributes=None,
                payload=payload,
            )
        writer.finalize(
            completion={"status": "succeeded", "reason_code": "FIXTURE_COMPLETE"},
            last_record_sequence=count,
            primary_integrity="complete",
            command_replayable=False,
        )
    return path


def write_gap_only_fixture(path: Path) -> Path:
    with path.open("w+b") as port:
        writer = FSRWriter(port)
        writer.write_manifest(
            {
                "schema": "fastsim-run-manifest/1",
                "run_id": "viewer-gap-fixture",
                "plan_digest": "5" * 64,
                "simulation_contract_digest": "6" * 64,
                "backend": {"alias": "isaaclab", "provider_version": "0.10.0"},
            }
        )
        writer.define_schema(
            "fastsim-observation-selection/1",
            {"schema": "fastsim-observation-selection/1"},
        )
        define_json(
            writer,
            "observations.gap-only",
            "fastsim-observation-selection/1",
            "observations.numeric",
            required=False,
            codec="fastsim-observation-json-v1",
        )
        writer.write_gap(
            GapRecord(
                stream_id="observations.gap-only",
                reason="drop_oldest",
                first_record_sequence=1,
                last_record_sequence=3,
                first_source_sequence=1,
                last_source_sequence=3,
                generation=1,
                first_tick=10,
                last_tick=12,
                item_count=3,
                byte_count=1_024,
            )
        )
        writer.finalize(
            completion={"status": "succeeded", "reason_code": "FIXTURE_COMPLETE"},
            last_record_sequence=3,
            primary_integrity="degraded",
            command_replayable=False,
        )
    return path
