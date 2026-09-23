from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

import pytest
from fastsim_recording_format import RGBFrame

from fastsim_fsr_viewer.errors import ViewerExportError, ViewerInputError, ViewerLimitError
from fastsim_fsr_viewer.training.model import (
    CameraDescriptor,
    CameraFrameRef,
    TrainingAxis,
    TrainingDataset,
    TrainingEpisode,
    TrainingStep,
)
from fastsim_fsr_viewer.training.registry import TrainingExportRuntime


@pytest.fixture(autouse=True)
def _unload_serializer_module() -> object:
    yield
    sys.modules.pop("fastsim_fsr_viewer.training.lerobot", None)


class _FakeProjection:
    calls: list[CameraFrameRef] = []

    def __init__(self, _document: object) -> None:
        type(self).calls = []

    def camera_rgb_frame(self, ref: CameraFrameRef) -> RGBFrame:
        type(self).calls.append(ref)
        value = (ref.record_sequence * 29) % 255
        return RGBFrame(4, 4, bytes([value, 255 - value, 31]) * 16)


def _dataset(*, incomplete: bool = False) -> TrainingDataset:
    axes = (
        TrainingAxis("robot/arm/joint_a", "robot", "arm", "joint_a", "rad"),
        TrainingAxis("robot/arm/joint_b", "robot", "arm", "joint_b", "rad"),
    )
    camera = CameraDescriptor("front", "cameras.front.rgb", 4, 4, "srgb")
    sequence = 100
    episodes: list[TrainingEpisode] = []
    for episode_index, generation in enumerate((1, 2)):
        steps: list[TrainingStep] = []
        for step_index in range(2):
            state: tuple[float | None, ...] = (
                None if incomplete and episode_index == 0 and step_index == 0 else episode_index + step_index / 10,
                0.5 + step_index,
            )
            ref = CameraFrameRef("front", camera.stream_id, generation, step_index, step_index / 30, sequence)
            steps.append(
                TrainingStep(
                    step_index=step_index,
                    generation=generation,
                    tick=step_index,
                    sim_time_s=step_index / 30,
                    anchor_record_sequence=sequence,
                    state=state,
                    action=(1.0 + episode_index, 2.0 + step_index),
                    action_valid=(step_index > 0, True),
                    camera_frames=(ref,),
                )
            )
            sequence += 1
        episodes.append(
            TrainingEpisode(
                episode_index=episode_index,
                episode_id=f"run:generation-{generation}",
                generation=generation,
                steps=tuple(steps),
                terminal=episode_index == 0,
                truncated=episode_index == 1,
            )
        )
    return TrainingDataset(
        schema_version="fastsim-training-dataset/1",
        source_name="synthetic.fsr",
        source_sha256="ab" * 32,
        axes=axes,
        cameras=(camera,),
        episodes=tuple(episodes),
        total_steps=4,
        truncated=True,
    )


def _without_camera(dataset: TrainingDataset) -> TrainingDataset:
    episodes = tuple(
        replace(
            episode,
            steps=tuple(replace(step, camera_frames=()) for step in episode.steps),
        )
        for episode in dataset.episodes
    )
    return replace(dataset, cameras=(), episodes=episodes)


def _long_dataset(transition_counts: tuple[int, ...]) -> TrainingDataset:
    axes = (
        TrainingAxis("robot/arm/joint_a", "robot", "arm", "joint_a", "rad"),
        TrainingAxis("robot/arm/joint_b", "robot", "arm", "joint_b", "rad"),
    )
    episodes: list[TrainingEpisode] = []
    transition_offset = 0
    record_sequence = 1
    for episode_index, transition_count in enumerate(transition_counts):
        steps: list[TrainingStep] = []
        for frame_index in range(transition_count + 1):
            value = float(transition_offset + frame_index)
            steps.append(
                TrainingStep(
                    step_index=frame_index,
                    generation=episode_index + 1,
                    tick=frame_index,
                    sim_time_s=frame_index / 30,
                    anchor_record_sequence=record_sequence,
                    state=(value, value + 0.5),
                    action=(value + 10.0, value + 20.0),
                    action_valid=(True, True) if frame_index < transition_count else (False, False),
                    camera_frames=(),
                )
            )
            record_sequence += 1
        episodes.append(
            TrainingEpisode(
                episode_index=episode_index,
                episode_id=f"run:generation-{episode_index + 1}",
                generation=episode_index + 1,
                steps=tuple(steps),
                terminal=False,
                truncated=True,
            )
        )
        transition_offset += transition_count
    return TrainingDataset(
        schema_version="fastsim-training-dataset/1",
        source_name="long.fsr",
        source_sha256="cd" * 32,
        axes=axes,
        cameras=(),
        episodes=tuple(episodes),
        total_steps=sum(len(episode.steps) for episode in episodes),
        truncated=True,
    )


def test_export_lerobot_v3_writes_native_layout_and_lazy_video(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        pytest.skip("ffmpeg and ffprobe are required")
    from fastsim_fsr_viewer.training import lerobot

    monkeypatch.setattr(lerobot, "EpisodeProjection", _FakeProjection)
    original_admit_growth = lerobot._admit_growth
    growth_admissions: list[int] = []

    def observed_admit_growth(runtime, root, *, maximum_growth_bytes):
        growth_admissions.append(maximum_growth_bytes)
        return original_admit_growth(
            runtime,
            root,
            maximum_growth_bytes=maximum_growth_bytes,
        )

    original_popen = subprocess.Popen
    ffmpeg_commands: list[list[str]] = []

    def observed_popen(command, *args, **kwargs):
        if isinstance(command, list) and command and Path(command[0]).name == "ffmpeg":
            ffmpeg_commands.append(command)
        return original_popen(command, *args, **kwargs)

    monkeypatch.setattr(lerobot, "_admit_growth", observed_admit_growth)
    monkeypatch.setattr(lerobot.subprocess, "Popen", observed_popen)
    output = tmp_path / "lerobot"
    result = lerobot.export_lerobot_v3(
        object(),
        _dataset(),
        output,
        options={"dataset_name": "synthetic", "cameras": ("front",)},
        runtime=TrainingExportRuntime(max_bytes=64 << 20),
    )

    assert result["native_format"] == "LeRobotDataset v3.0"
    assert (output / "meta/info.json").is_file()
    assert (output / "meta/stats.json").is_file()
    assert (output / "meta/tasks.parquet").is_file()
    assert (output / "meta/episodes/chunk-000/file-000.parquet").is_file()
    assert (output / "data/chunk-000/file-000.parquet").is_file()
    video = output / "videos/observation.images.front/chunk-000/file-000.mp4"
    assert video.stat().st_size > 0
    assert len(_FakeProjection.calls) == 2
    frame_growth_bound = 4 * 4 * 3 * 2 + lerobot._VIDEO_FRAME_OVERHEAD_BYTES
    assert growth_admissions.count(frame_growth_bound) == 1  # One tree scan; later frames use incremental size.
    assert len(ffmpeg_commands) == 1
    assert "-fs" in ffmpeg_commands[0]
    assert ffmpeg_commands[0][ffmpeg_commands[0].index("-frames:v") + 1] == "2"

    info = json.loads((output / "meta/info.json").read_text(encoding="utf-8"))
    assert info["codebase_version"] == "v3.0"
    assert info["fps"] == 30
    assert info["total_episodes"] == 2
    assert info["total_frames"] == 2
    assert info["features"]["observation.state"]["names"] == [
        "robot/arm/joint_a",
        "robot/arm/joint_b",
    ]
    assert info["features"]["observation.images.front"]["info"]["video.codec"] == "h264"

    data = pq.read_table(output / "data/chunk-000/file-000.parquet")
    assert data.num_rows == 2
    assert data.column("episode_index").to_pylist() == [0, 1]
    assert data.column("frame_index").to_pylist() == [0, 0]
    assert data.column("fastsim.action_valid").to_pylist()[0] == [False, True]
    assert pa.types.is_fixed_size_list(data.schema.field("action").type)

    episodes = pq.read_table(output / "meta/episodes/chunk-000/file-000.parquet")
    assert episodes.column("dataset_from_index").to_pylist() == [0, 1]
    assert episodes.column("dataset_to_index").to_pylist() == [1, 2]
    assert episodes.column("videos/observation.images.front/from_timestamp").to_pylist() == [0.0, 1 / 30]
    task_schema = pq.read_schema(output / "meta/tasks.parquet")
    assert b"pandas" in (task_schema.metadata or {})

    probe = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-count_frames",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=nb_read_frames,width,height,r_frame_rate",
            "-of",
            "json",
            str(video),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    stream = json.loads(probe.stdout)["streams"][0]
    assert stream == {"width": 4, "height": 4, "r_frame_rate": "30/1", "nb_read_frames": "2"}
    ffprobe = shutil.which("ffprobe")
    assert ffprobe is not None
    with pytest.raises(ViewerInputError, match="video verification failed"):
        lerobot._validate_camera_video(
            ffprobe,
            video,
            _dataset().cameras[0],
            expected_frames=3,
            fps=30,
            runtime=None,
        )

    manifest = json.loads((output / "fastsim_export_manifest.json").read_text(encoding="utf-8"))
    assert manifest["schema"] == "fastsim-training-export-manifest/1"
    assert manifest["format"]["id"] == "lerobot-v3"
    assert manifest["semantics"]["task"] == "unavailable"
    assert manifest["semantics"]["reward"] == "unavailable"
    assert manifest["action_encoding"]["requested"] == "format-default"
    assert manifest["action_encoding"]["stored"] == "physical"
    assert manifest["action_encoding"]["normalization"] == "none"
    assert manifest["action_encoding"]["normalized"] is False
    assert manifest["cameras"][0]["feature"] == "observation.images.front"


def test_parquet_uses_fixed_transition_batches_and_preserves_global_alignment(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    from fastsim_fsr_viewer.training import lerobot

    monkeypatch.setattr(lerobot, "_TRANSITION_BATCH_ROWS", 2)
    monkeypatch.setattr(lerobot, "_STATS_SAMPLE_ROWS", 3)
    original_matrix = lerobot._transition_matrix
    materialized_rows: list[int] = []

    def observed_matrix(np, batch, *, field):
        materialized_rows.append(len(batch))
        return original_matrix(np, batch, field=field)

    monkeypatch.setattr(lerobot, "_transition_matrix", observed_matrix)
    output = tmp_path / "lerobot-batched"
    lerobot.export_lerobot_v3(
        object(),
        _long_dataset((3, 2)),
        output,
        options={"dataset_name": "batched", "include_cameras": False},
        runtime=TrainingExportRuntime(max_bytes=64 << 20),
    )

    parquet = pq.ParquetFile(output / "data/chunk-000/file-000.parquet")
    assert [parquet.metadata.row_group(index).num_rows for index in range(parquet.metadata.num_row_groups)] == [
        2,
        2,
        1,
    ]
    table = parquet.read()
    assert table.column("index").to_pylist() == [0, 1, 2, 3, 4]
    assert table.column("episode_index").to_pylist() == [0, 0, 0, 1, 1]
    assert table.column("frame_index").to_pylist() == [0, 1, 2, 0, 1]
    assert table.column("action").to_pylist() == [
        [10.0, 20.0],
        [11.0, 21.0],
        [12.0, 22.0],
        [13.0, 23.0],
        [14.0, 24.0],
    ]
    assert materialized_rows == [2, 2, 2, 2, 1, 1]
    stats = json.loads((output / "meta/stats.json").read_text(encoding="utf-8"))
    assert stats["observation.state"]["count"] == [5]
    assert stats["observation.state"]["min"] == [0.0, 0.5]
    assert stats["observation.state"]["max"] == [4.0, 4.5]
    assert stats["action"]["min"] == [10.0, 20.0]
    assert stats["action"]["max"] == [14.0, 24.0]


def test_parquet_conservative_admission_happens_before_batch_materialization(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("pyarrow")
    from fastsim_fsr_viewer.training import lerobot

    materialized = False

    def forbidden_matrix(*args, **kwargs):
        nonlocal materialized
        materialized = True
        raise AssertionError("quota admission must precede transition matrix construction")

    monkeypatch.setattr(lerobot, "_transition_matrix", forbidden_matrix)
    with pytest.raises(ViewerLimitError, match="exceeds"):
        lerobot.export_lerobot_v3(
            object(),
            _long_dataset((1,)),
            tmp_path / "quota-admission",
            options={"include_cameras": False},
            runtime=TrainingExportRuntime(max_bytes=lerobot._PARQUET_BATCH_OVERHEAD_BYTES),
        )
    assert materialized is False


def test_encoder_working_memory_gate_rejects_extremely_wide_axes_before_stats_allocation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    np = pytest.importorskip("numpy")
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    from fastsim_fsr_viewer.training import lerobot

    dataset = _long_dataset((1,))
    wide_dataset = replace(dataset, axes=dataset.axes * 512)
    stats_allocated = False

    class _ForbiddenStats:
        def __init__(self, *args, **kwargs) -> None:
            nonlocal stats_allocated
            stats_allocated = True
            raise AssertionError("working-memory admission must precede statistics allocation")

    monkeypatch.setattr(lerobot, "_StreamingFeatureStats", _ForbiddenStats)
    with pytest.raises(ViewerLimitError, match="working-memory limit"):
        lerobot._write_data_parquet(
            np,
            pa,
            pq,
            tmp_path / "wide-axis-quota",
            wide_dataset,
            30,
            action_minimum=None,
            action_maximum=None,
            max_working_memory_bytes=4 * 1024 * 1024,
            runtime=TrainingExportRuntime(max_bytes=64 << 20),
        )
    assert stats_allocated is False


def test_encoder_working_memory_gate_accounts_for_minmax_metadata_and_stats_finalization() -> None:
    from fastsim_fsr_viewer.training import lerobot

    axis_count = 2048
    physical_minimum = (
        lerobot._ENCODER_FIXED_WORKING_MEMORY_BYTES
        + axis_count * lerobot._STATS_MOMENT_AXIS_BYTES
        + axis_count * lerobot._STATS_FINALIZE_AXIS_BYTES
        + axis_count * lerobot._ENCODER_BATCH_AXIS_BYTES
        + axis_count * lerobot._STATS_SAMPLE_AXIS_BYTES
    )
    budget = physical_minimum + axis_count * lerobot._MINMAX_ENCODING_AXIS_BYTES - 1
    assert (
        lerobot._encoder_stats_sample_rows(
            axis_count=axis_count,
            transition_count=1,
            max_working_memory_bytes=budget,
            minmax_encoding=False,
        )
        == 1
    )
    with pytest.raises(ViewerLimitError, match="working-memory limit"):
        lerobot._encoder_stats_sample_rows(
            axis_count=axis_count,
            transition_count=1,
            max_working_memory_bytes=budget,
            minmax_encoding=True,
        )


def test_parquet_actual_size_is_enforced_after_writing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    np = pytest.importorskip("numpy")
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    from fastsim_fsr_viewer.training import lerobot

    root = tmp_path / "actual-quota"
    root.mkdir()
    monkeypatch.setattr(lerobot, "_admit_growth", lambda *args, **kwargs: 0)
    with pytest.raises(ViewerLimitError, match="exceeds"):
        lerobot._write_data_parquet(
            np,
            pa,
            pq,
            root,
            _long_dataset((1,)),
            30,
            action_minimum=None,
            action_maximum=None,
            runtime=TrainingExportRuntime(max_bytes=128),
        )
    assert (root / "data/chunk-000/file-000.parquet").stat().st_size > 128


def test_transition_batch_iteration_observes_cancellation_before_a_large_batch_is_built() -> None:
    from fastsim_fsr_viewer.training import lerobot

    checks = 0

    def cancelled() -> bool:
        nonlocal checks
        checks += 1
        return checks > 4

    batches = lerobot._iter_transition_batches(
        _long_dataset((100,)),
        runtime=TrainingExportRuntime(max_bytes=1 << 20, cancelled=cancelled),
    )
    with pytest.raises(ViewerExportError, match="cancelled"):
        next(batches)


def test_video_quota_is_admitted_before_the_first_frame_is_decoded(tmp_path: Path) -> None:
    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        pytest.skip("ffmpeg and ffprobe are required")
    from fastsim_fsr_viewer.training import lerobot

    dataset = _dataset()
    camera = dataset.cameras[0]
    decoder = _FakeProjection(object())
    frame_bound = camera.width * camera.height * 3 * 2 + lerobot._VIDEO_FRAME_OVERHEAD_BYTES
    root = tmp_path / "video-quota"
    root.mkdir()
    video = root / "videos" / "video.mp4"
    with pytest.raises(ViewerLimitError, match="exceeds"):
        lerobot._write_camera_video(
            decoder,
            dataset.episodes,
            camera,
            video,
            fps=30,
            crf=18,
            runtime=TrainingExportRuntime(max_bytes=frame_bound - 1),
            output_root=root,
            progress_start=0.0,
            progress_span=1.0,
        )
    assert _FakeProjection.calls == []
    assert not video.exists()


def test_ffmpeg_pipe_write_observes_cancellation_without_waiting_for_the_child() -> None:
    from fastsim_fsr_viewer.training import lerobot

    checks = 0

    def cancelled() -> bool:
        nonlocal checks
        checks += 1
        return checks > 3

    process = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        stdin=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    assert process.stdin is not None
    os.set_blocking(process.stdin.fileno(), False)
    started = time.monotonic()
    try:
        with pytest.raises(ViewerExportError, match="cancelled"):
            lerobot._write_cancellable(
                process,
                b"x" * (4 * 1024 * 1024),
                TrainingExportRuntime(max_bytes=8 * 1024 * 1024, cancelled=cancelled),
            )
    finally:
        lerobot._stop_process(process)
    assert time.monotonic() - started < 1.0


def test_export_lerobot_v3_minmax_is_reversible_and_recorded(tmp_path: Path) -> None:
    pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    from fastsim_fsr_viewer.training.lerobot import export_lerobot_v3

    output = tmp_path / "lerobot"
    export_lerobot_v3(
        object(),
        _without_camera(_dataset()),
        output,
        options={"dataset_name": "synthetic", "action_encoding": "minmax"},
    )
    actions = pq.read_table(output / "data/chunk-000/file-000.parquet").column("action").to_pylist()
    assert actions == [[-1.0, 0.0], [1.0, 0.0]]
    manifest = json.loads((output / "fastsim_export_manifest.json").read_text(encoding="utf-8"))
    encoding = manifest["action_encoding"]
    assert encoding["stored"] == "normalized-minus-one-to-one"
    assert encoding["normalization"] == "dataset-axis-minmax"
    assert encoding["normalized"] is True
    assert encoding["minimum"] == [1.0, 2.0]
    assert encoding["maximum"] == [2.0, 2.0]
    assert encoding["range"] == [-1.0, 1.0]


def test_export_lerobot_v3_rejects_incomplete_state_before_writing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("pyarrow")
    from fastsim_fsr_viewer.training import lerobot

    monkeypatch.setattr(lerobot, "EpisodeProjection", _FakeProjection)
    output = tmp_path / "lerobot"
    with pytest.raises(ViewerInputError, match="incomplete state"):
        lerobot.export_lerobot_v3(object(), _dataset(incomplete=True), output)
    assert output.is_dir()
    assert list(output.iterdir()) == []


def test_export_lerobot_v3_rejects_nonempty_destination(tmp_path: Path) -> None:
    pytest.importorskip("pyarrow")
    from fastsim_fsr_viewer.training.lerobot import export_lerobot_v3

    output = tmp_path / "lerobot"
    output.mkdir()
    (output / "keep.txt").write_text("user data", encoding="utf-8")
    with pytest.raises(ViewerInputError, match="not empty"):
        export_lerobot_v3(object(), _dataset(), output)
    assert (output / "keep.txt").read_text(encoding="utf-8") == "user data"


def test_video_reuses_one_decoded_frame_for_adjacent_held_camera(tmp_path: Path, monkeypatch) -> None:
    from fastsim_fsr_viewer.training import lerobot
    dataset = _long_dataset((3,))
    camera = CameraDescriptor('front', 'cameras.front.rgb', 4, 4, 'srgb')
    ref = CameraFrameRef('front', camera.stream_id, 1, 0, 0.0, 1)
    episode = replace(dataset.episodes[0], steps=tuple(replace(s, camera_frames=(ref,)) for s in dataset.episodes[0].steps))
    dataset = replace(dataset, cameras=(camera,), episodes=(episode,))
    monkeypatch.setattr(lerobot, 'EpisodeProjection', _FakeProjection)
    lerobot.export_lerobot_v3(object(), dataset, tmp_path / 'held',
                            runtime=TrainingExportRuntime(max_bytes=1 << 20))
    assert _FakeProjection.calls == [ref]


def test_parallel_camera_failure_cancels_other_encoders_and_shares_byte_cap(tmp_path: Path, monkeypatch) -> None:
    import threading
    from fastsim_fsr_viewer.training import lerobot
    dataset = _dataset()
    cameras = tuple(replace(dataset.cameras[0], camera_name=name) for name in ('a', 'b', 'c'))
    barrier = threading.Barrier(3)
    cancelled = []
    limits = []
    threads = []
    monkeypatch.setattr(lerobot, 'EpisodeProjection', _FakeProjection)
    def encode(decoder, episodes, camera, path, **kwargs):
        child = kwargs['runtime']
        limits.append(child.max_bytes)
        threads.append(kwargs['encoder_threads'])
        barrier.wait(timeout=5)
        if camera.camera_name == 'a':
            raise RuntimeError('encoder failed')
        for _ in range(1000):
            if child.cancelled():
                cancelled.append(camera.camera_name)
                child.checkpoint()
            time.sleep(.001)
        raise AssertionError('peer failure did not cancel encoder')
    monkeypatch.setattr(lerobot, '_write_camera_video', encode)
    with pytest.raises((RuntimeError, ViewerExportError)):
        lerobot._write_camera_videos(object(), dataset, cameras, {c.camera_name: c.camera_name for c in cameras},
                                     tmp_path, fps=30, crf=18, runtime=TrainingExportRuntime(max_bytes=65536))
    assert sorted(cancelled) == ['b', 'c']
    assert limits == [65536] * 3 and threads == [4] * 3


def test_parallel_camera_budget_enforces_sum_of_all_outputs(tmp_path: Path, monkeypatch) -> None:
    import threading
    from fastsim_fsr_viewer.training import lerobot
    dataset = _dataset()
    cameras = tuple(replace(dataset.cameras[0], camera_name=name) for name in ('a', 'b', 'c'))
    barrier = threading.Barrier(3)
    monkeypatch.setattr(lerobot, 'EpisodeProjection', _FakeProjection)
    def encode(decoder, episodes, camera, path, **kwargs):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b'x' * 40)
        barrier.wait(timeout=5)
        kwargs['shared_budget'](0)
    monkeypatch.setattr(lerobot, '_write_camera_video', encode)
    with pytest.raises(ViewerLimitError):
        lerobot._write_camera_videos(object(), dataset, cameras, {c.camera_name: c.camera_name for c in cameras},
                                     tmp_path, fps=30, crf=18, runtime=TrainingExportRuntime(max_bytes=100))
