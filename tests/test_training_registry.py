from __future__ import annotations

import json
import os
import sys
import zipfile
from pathlib import Path

import pytest

import fastsim_fsr_viewer.training.export as export_module
from fastsim_fsr_viewer import FSRDocument
from fastsim_fsr_viewer.model import RangeQuery
from fastsim_fsr_viewer.training.export import (
    export_training_archive,
    preflight_training_export,
    prepare_training_export,
    write_training_dataset,
)
from fastsim_fsr_viewer.training.model import (
    CameraDescriptor,
    CameraFrameRef,
    TrainingAxis,
    TrainingDataset,
    TrainingEpisode,
    TrainingStep,
)
from fastsim_fsr_viewer.training.registry import (
    TrainingExportOptions,
    TrainingExportRuntime,
    TrainingFormatDescriptor,
    TrainingFormatRegistry,
    training_format_catalog,
)

_MANAGED_FORMAT = "rlds-tfds"


def test_builtin_catalog_is_explicit_and_does_not_import_format_writers() -> None:
    expected = {
        "lerobot-v3",
        "rlds-tfds",
        "robomimic-hdf5",
        "diffusion-policy-zarr",
    }
    assert {item["id"] for item in training_format_catalog()} == expected
    assert not {
        "fastsim_fsr_viewer.training.lerobot",
        "fastsim_fsr_viewer.training.rlds",
        "fastsim_fsr_viewer.training.robomimic",
        "fastsim_fsr_viewer.training.diffusion_policy",
    }.intersection(sys.modules)
    diffusion = next(item for item in training_format_catalog() if item["id"] == "diffusion-policy-zarr")
    assert diffusion["compatibility"] == "compatibility-profile"
    robomimic = next(item for item in training_format_catalog() if item["id"] == "robomimic-hdf5")
    assert robomimic["compatibility"] == "compatibility-profile"
    lerobot = next(item for item in training_format_catalog() if item["id"] == "lerobot-v3")
    assert lerobot["conditional_requirements"][0]["required_executables"] == ["ffmpeg"]
    assert isinstance(lerobot["camera_available"], bool)


def test_registry_rejects_duplicate_and_unknown_format_ids() -> None:
    registry = TrainingFormatRegistry()
    descriptor = TrainingFormatDescriptor(
        id="test-format",
        label="Test",
        specification="test/1",
        compatibility="standard",
        artifact="directory",
        required_modules=(),
        documentation_url="https://example.invalid/spec",
        summary="Test writer.",
    )
    registry.register(descriptor, module="tests.fake", attribute="write")
    with pytest.raises(ValueError, match="already registered"):
        registry.register(descriptor, module="tests.fake", attribute="write")
    with pytest.raises(ValueError, match="unknown training format"):
        registry.descriptor("missing")


def test_native_and_archive_orchestration_publish_only_a_complete_manifest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset = _dataset()
    monkeypatch.setattr(export_module, "project_training_episodes", lambda *args, **kwargs: dataset)
    monkeypatch.setattr(
        export_module,
        "_preflight_projected_dataset",
        lambda *args, **kwargs: {"ready": True, "cameras": [], "issues": []},
    )

    def writer(document, projected, output_dir, *, options=None):
        del document
        assert projected is dataset
        assert options["dataset_name"] == "demo"
        (output_dir / "payload.txt").write_text("complete", encoding="utf-8")
        (output_dir / "fastsim_export_manifest.json").write_text(
            json.dumps(
                {
                    "schema": "fastsim-training-export-manifest/1",
                    "format": {"id": _MANAGED_FORMAT},
                    "source": {"name": projected.source_name, "sha256": projected.source_sha256},
                    "exporter": {"name": "fastsim-fsr-viewer", "version": "test"},
                    "selection": {"episodes": []},
                    "projection": {
                        "schema_version": projected.schema_version,
                        "source_episodes": len(projected.episodes),
                        "source_observations": projected.total_steps,
                        "episodes": len(projected.episodes),
                        "steps": projected.total_steps,
                        "transition_samples": 0,
                    },
                    "alignment": {"clock": "test"},
                    "semantics": {"state": "test"},
                    "action_encoding": {
                        "requested": "format-default",
                        "stored": "physical",
                    },
                }
            ),
            encoding="utf-8",
        )
        return {"native": "test"}

    monkeypatch.setattr(export_module, "resolve_training_writer", lambda _, **kwargs: writer)
    options = TrainingExportOptions(dataset_name="demo")
    native = tmp_path / "native"
    result = write_training_dataset(object(), _MANAGED_FORMAT, native, options=options, max_bytes=1 << 20)  # type: ignore[arg-type]
    assert result["steps"] == 1
    assert (native / "payload.txt").read_text() == "complete"
    replacement = write_training_dataset(
        object(), _MANAGED_FORMAT, native, options=options, force=True, max_bytes=1 << 20
    )  # type: ignore[arg-type]
    assert replacement["steps"] == 1
    assert (native / "payload.txt").read_text() == "complete"
    archive = tmp_path / "dataset.zip"
    result = export_training_archive(
        _document_stub(dataset),  # type: ignore[arg-type]
        _MANAGED_FORMAT,
        archive,
        options=options,
        max_bytes=1 << 20,
    )
    assert result["archive"] == "zip-store"
    with zipfile.ZipFile(archive) as payload:
        assert payload.read("demo/payload.txt") == b"complete"
        assert json.loads(payload.read("demo/fastsim_export_manifest.json"))["schema"] == (
            "fastsim-training-export-manifest/1"
        )
        assert all(item.compress_type == zipfile.ZIP_STORED for item in payload.infolist())
    replacement = export_training_archive(
        _document_stub(dataset),  # type: ignore[arg-type]
        _MANAGED_FORMAT,
        archive,
        options=options,
        force=True,
        max_bytes=1 << 20,
    )
    assert replacement["archive"] == "zip-store"
    with zipfile.ZipFile(archive) as payload:
        assert payload.read("demo/payload.txt") == b"complete"


def test_missing_or_invalid_manifest_is_never_published(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(export_module, "project_training_episodes", lambda *args, **kwargs: _dataset())
    monkeypatch.setattr(
        export_module,
        "_preflight_projected_dataset",
        lambda *args, **kwargs: {"ready": True, "cameras": [], "issues": []},
    )

    def writer(document, projected, output_dir, *, options=None):
        del document, projected, options
        (output_dir / "payload.txt").write_text("partial", encoding="utf-8")
        return {}

    monkeypatch.setattr(export_module, "resolve_training_writer", lambda _, **kwargs: writer)
    output = tmp_path / "must-not-exist"
    with pytest.raises(Exception, match="manifest"):
        write_training_dataset(object(), "test", output, max_bytes=1 << 20)  # type: ignore[arg-type]
    assert not output.exists()


def test_force_never_recursively_removes_an_unowned_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(export_module, "project_training_episodes", lambda *args, **kwargs: _dataset())
    output = tmp_path / "repository"
    output.mkdir()
    sentinel = output / "keep-me.txt"
    sentinel.write_text("owned by the user", encoding="utf-8")

    with pytest.raises(ValueError, match="not an FSR Viewer training export"):
        write_training_dataset(object(), "test", output, force=True, max_bytes=1 << 20)  # type: ignore[arg-type]

    assert sentinel.read_text(encoding="utf-8") == "owned by the user"


def test_force_rejects_shallow_forged_native_and_archive_manifests(tmp_path: Path) -> None:
    native = tmp_path / "native"
    native.mkdir()
    native_sentinel = native / "USER_SENTINEL"
    native_sentinel.write_text("preserve", encoding="utf-8")
    (native / "fastsim_export_manifest.json").write_text(
        json.dumps({"schema": "fastsim-training-export-manifest/1"}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="not an FSR Viewer training export"):
        write_training_dataset(
            object(),
            _MANAGED_FORMAT,
            native,
            force=True,
            max_bytes=1 << 20,  # type: ignore[arg-type]
        )
    assert native_sentinel.read_text(encoding="utf-8") == "preserve"

    archive_path = tmp_path / "dataset.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr(
            "demo/fastsim_export_manifest.json",
            json.dumps({"schema": "fastsim-training-export-manifest/1"}),
        )
        archive.writestr("demo/USER_SENTINEL", "preserve")
    original = archive_path.read_bytes()
    with pytest.raises(ValueError, match="not an FSR Viewer training archive"):
        export_training_archive(
            object(),
            _MANAGED_FORMAT,
            archive_path,
            force=True,
            max_bytes=1 << 20,  # type: ignore[arg-type]
        )
    assert archive_path.read_bytes() == original


def test_force_rejects_symlink_and_archive_directory_targets(tmp_path: Path) -> None:
    target = tmp_path / "target"
    target.mkdir()
    link = tmp_path / "link"
    link.symlink_to(target, target_is_directory=True)
    with pytest.raises(ValueError, match="symbolic-link"):
        write_training_dataset(object(), "test", link, force=True, max_bytes=1 << 20)  # type: ignore[arg-type]

    archive_directory = tmp_path / "dataset.zip"
    archive_directory.mkdir()
    with pytest.raises(ValueError, match="regular file"):
        export_training_archive(object(), "test", archive_directory, force=True, max_bytes=1 << 20)  # type: ignore[arg-type]


def test_force_failure_preserves_previous_owned_native_export(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset = _dataset()
    output = tmp_path / "native"
    output.mkdir()
    (output / "payload.txt").write_text("old", encoding="utf-8")
    _write_manifest(output, dataset, _MANAGED_FORMAT)
    monkeypatch.setattr(export_module, "project_training_episodes", lambda *args, **kwargs: dataset)
    monkeypatch.setattr(
        export_module,
        "_preflight_projected_dataset",
        lambda *args, **kwargs: {"ready": True, "cameras": [], "issues": []},
    )

    def writer(document, projected, output_dir, *, options=None):
        del document, options
        (output_dir / "payload.txt").write_text("new", encoding="utf-8")
        _write_manifest(output_dir, projected, _MANAGED_FORMAT)
        return {}

    monkeypatch.setattr(export_module, "resolve_training_writer", lambda *args, **kwargs: writer)
    monkeypatch.setattr(
        export_module,
        "_renameat2",
        lambda *args, **kwargs: (_ for _ in ()).throw(OSError("publish interrupted")),
    )
    with pytest.raises(Exception, match="publish interrupted"):
        write_training_dataset(
            object(),
            _MANAGED_FORMAT,
            output,
            force=True,
            max_bytes=1 << 20,  # type: ignore[arg-type]
        )
    assert (output / "payload.txt").read_text(encoding="utf-8") == "old"


def test_atomic_directory_exchange_keeps_both_complete_trees(tmp_path: Path) -> None:
    staging = tmp_path / "staging"
    existing = tmp_path / "existing"
    staging.mkdir()
    existing.mkdir()
    (staging / "value.txt").write_text("new", encoding="utf-8")
    (existing / "value.txt").write_text("old", encoding="utf-8")

    export_module._renameat2(staging, existing, flags=2)

    assert (existing / "value.txt").read_text(encoding="utf-8") == "new"
    assert (staging / "value.txt").read_text(encoding="utf-8") == "old"


def test_force_archive_failure_preserves_previous_owned_archive(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset = _dataset()
    output = tmp_path / "dataset.zip"
    _write_owned_archive(output, dataset, _MANAGED_FORMAT, payload=b"old")
    original = output.read_bytes()
    monkeypatch.setattr(export_module, "project_training_episodes", lambda *args, **kwargs: dataset)
    monkeypatch.setattr(
        export_module,
        "_preflight_projected_dataset",
        lambda *args, **kwargs: {"ready": True, "cameras": [], "issues": []},
    )

    def writer(document, projected, output_dir, *, options=None):
        del document, options
        (output_dir / "payload.txt").write_text("new", encoding="utf-8")
        _write_manifest(output_dir, projected, _MANAGED_FORMAT)
        return {}

    monkeypatch.setattr(export_module, "resolve_training_writer", lambda *args, **kwargs: writer)
    monkeypatch.setattr(
        export_module,
        "_renameat2",
        lambda *args, **kwargs: (_ for _ in ()).throw(OSError("publish interrupted")),
    )
    with pytest.raises(Exception, match="publish interrupted"):
        export_training_archive(
            _document_stub(dataset),  # type: ignore[arg-type]
            _MANAGED_FORMAT,
            output,
            force=True,
            max_bytes=1 << 20,
        )
    assert output.read_bytes() == original


def test_new_native_target_that_appears_during_export_is_preserved(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset = _dataset()
    output = tmp_path / "native"
    monkeypatch.setattr(export_module, "project_training_episodes", lambda *args, **kwargs: dataset)
    monkeypatch.setattr(
        export_module,
        "_preflight_projected_dataset",
        lambda *args, **kwargs: {"ready": True, "cameras": [], "issues": []},
    )

    def writer(document, projected, output_dir, *, options=None):
        del document, options
        output.mkdir()
        (output / "USER_SENTINEL").write_text("preserve", encoding="utf-8")
        (output_dir / "payload.txt").write_text("new", encoding="utf-8")
        _write_manifest(output_dir, projected, "test")
        return {}

    monkeypatch.setattr(export_module, "resolve_training_writer", lambda *args, **kwargs: writer)
    with pytest.raises(Exception, match="appeared while the export was running"):
        write_training_dataset(object(), "test", output, max_bytes=1 << 20)  # type: ignore[arg-type]
    assert (output / "USER_SENTINEL").read_text(encoding="utf-8") == "preserve"


def test_force_native_target_replaced_during_export_is_rolled_back_without_deletion(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset = _dataset()
    output = tmp_path / "native"
    previous = tmp_path / "previous-native"
    output.mkdir()
    (output / "payload.txt").write_text("old", encoding="utf-8")
    _write_manifest(output, dataset, _MANAGED_FORMAT)
    monkeypatch.setattr(export_module, "project_training_episodes", lambda *args, **kwargs: dataset)
    monkeypatch.setattr(
        export_module,
        "_preflight_projected_dataset",
        lambda *args, **kwargs: {"ready": True, "cameras": [], "issues": []},
    )

    def writer(document, projected, output_dir, *, options=None):
        del document, options
        output.rename(previous)
        output.mkdir()
        (output / "USER_SENTINEL").write_text("preserve", encoding="utf-8")
        (output_dir / "payload.txt").write_text("new", encoding="utf-8")
        _write_manifest(output_dir, projected, _MANAGED_FORMAT)
        return {}

    monkeypatch.setattr(export_module, "resolve_training_writer", lambda *args, **kwargs: writer)
    with pytest.raises(Exception, match="changed while export was running"):
        write_training_dataset(
            object(),
            _MANAGED_FORMAT,
            output,
            force=True,
            max_bytes=1 << 20,  # type: ignore[arg-type]
        )
    assert (output / "USER_SENTINEL").read_text(encoding="utf-8") == "preserve"
    assert (previous / "payload.txt").read_text(encoding="utf-8") == "old"


def test_force_archive_target_replaced_during_export_is_rolled_back_without_deletion(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset = _dataset()
    output = tmp_path / "dataset.zip"
    previous = tmp_path / "previous.zip"
    _write_owned_archive(output, dataset, _MANAGED_FORMAT, payload=b"old")
    monkeypatch.setattr(export_module, "project_training_episodes", lambda *args, **kwargs: dataset)
    monkeypatch.setattr(
        export_module,
        "_preflight_projected_dataset",
        lambda *args, **kwargs: {"ready": True, "cameras": [], "issues": []},
    )

    def writer(document, projected, output_dir, *, options=None):
        del document, options
        output.rename(previous)
        output.write_bytes(b"USER_SENTINEL")
        (output_dir / "payload.txt").write_text("new", encoding="utf-8")
        _write_manifest(output_dir, projected, _MANAGED_FORMAT)
        return {}

    monkeypatch.setattr(export_module, "resolve_training_writer", lambda *args, **kwargs: writer)
    with pytest.raises(Exception, match="changed while export was running"):
        export_training_archive(
            _document_stub(dataset),  # type: ignore[arg-type]
            _MANAGED_FORMAT,
            output,
            force=True,
            max_bytes=1 << 20,
        )
    assert output.read_bytes() == b"USER_SENTINEL"
    with zipfile.ZipFile(previous) as archive:
        assert archive.read("demo/old.txt") == b"old"


def test_force_archive_detects_same_inode_same_size_mtime_restored_mutation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset = _dataset()
    output = tmp_path / "dataset.zip"
    original_payload = b"X" * 32
    concurrent_payload = b"Y" * 32
    _write_owned_archive(output, dataset, _MANAGED_FORMAT, payload=original_payload)
    monkeypatch.setattr(export_module, "project_training_episodes", lambda *args, **kwargs: dataset)
    monkeypatch.setattr(
        export_module,
        "_preflight_projected_dataset",
        lambda *args, **kwargs: {"ready": True, "cameras": [], "issues": []},
    )

    def writer(document, projected, output_dir, *, options=None):
        del document, options
        (output_dir / "payload.txt").write_text("new", encoding="utf-8")
        _write_manifest(output_dir, projected, _MANAGED_FORMAT)
        return {}

    original_publish = export_module._atomic_guarded_publish
    concurrent_bytes: list[bytes] = []

    def mutate_then_publish(staging, destination, expected):
        if destination != output:
            original_publish(staging, destination, expected)
            return
        info = destination.stat()
        payload = bytearray(destination.read_bytes())
        offset = payload.index(original_payload)
        payload[offset : offset + len(original_payload)] = concurrent_payload
        destination.write_bytes(payload)
        os.utime(destination, ns=(info.st_atime_ns, info.st_mtime_ns))
        concurrent_bytes.append(destination.read_bytes())
        original_publish(staging, destination, expected)

    monkeypatch.setattr(export_module, "resolve_training_writer", lambda *args, **kwargs: writer)
    monkeypatch.setattr(export_module, "_atomic_guarded_publish", mutate_then_publish)
    with pytest.raises(Exception, match="changed while export was running"):
        export_training_archive(
            _document_stub(dataset),  # type: ignore[arg-type]
            _MANAGED_FORMAT,
            output,
            force=True,
            max_bytes=1 << 20,
        )
    assert output.read_bytes() == concurrent_bytes[0]


def test_prepared_export_rejects_another_document_and_different_range(tmp_path: Path) -> None:
    from .test_training_projection import _write_training_fixture

    first = _write_training_fixture(tmp_path / "first.fsr", include_cameras=True)
    second = _write_training_fixture(tmp_path / "second.fsr", include_cameras=False)
    options = TrainingExportOptions(include_cameras=False)
    query = RangeQuery(generation=1)
    with FSRDocument.open(first) as first_document, FSRDocument.open(second) as second_document:
        prepared = prepare_training_export(
            first_document,
            _MANAGED_FORMAT,
            query=query,
            limit=2,
            options=options,
        )
        with pytest.raises(ValueError, match="different FSR document"):
            write_training_dataset(
                second_document,
                _MANAGED_FORMAT,
                tmp_path / "cross-document",
                query=query,
                limit=2,
                options=options,
                prepared=prepared,
            )
        with pytest.raises(ValueError, match="range does not match"):
            write_training_dataset(
                first_document,
                _MANAGED_FORMAT,
                tmp_path / "different-range",
                query=query,
                limit=3,
                options=options,
                prepared=prepared,
            )


def test_lerobot_ffmpeg_is_required_only_when_cameras_are_selected(monkeypatch) -> None:
    import fastsim_fsr_viewer.training.registry as registry_module

    descriptor = registry_module.BUILTIN_TRAINING_FORMATS.descriptor("lerobot-v3")
    monkeypatch.setattr(registry_module.importlib.util, "find_spec", lambda _: object())
    monkeypatch.setattr(registry_module.shutil, "which", lambda _: None)

    assert descriptor.dependency_status(include_cameras=False)["ready"] is True
    with_camera = descriptor.dependency_status(include_cameras=True)
    assert with_camera["ready"] is False
    assert with_camera["missing_camera_executables"] == ["ffmpeg"]
    assert callable(registry_module.BUILTIN_TRAINING_FORMATS.writer("lerobot-v3", include_cameras=False))
    with pytest.raises(Exception, match="ffmpeg"):
        registry_module.BUILTIN_TRAINING_FORMATS.writer("lerobot-v3", include_cameras=True)


def test_preflight_reports_format_readiness_finite_values_camera_coverage_and_action_policy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import fastsim_fsr_viewer.training.registry as registry_module

    dataset = _dataset_with_two_camera_steps(second_camera=False)
    monkeypatch.setattr(export_module, "project_training_episodes", lambda *args, **kwargs: dataset)
    monkeypatch.setattr(
        registry_module.TrainingFormatDescriptor,
        "dependency_status",
        lambda self, *, include_cameras: {
            "ready": True,
            "include_cameras": include_cameras,
            "required_modules": [],
            "missing_modules": [],
            "required_executables": [],
            "missing_executables": [],
            "camera_required_executables": [],
            "missing_camera_executables": [],
        },
    )

    report = preflight_training_export(
        object(),  # type: ignore[arg-type]
        "lerobot-v3",
        options=TrainingExportOptions(cameras=("front",), invalid_action_policy="reject"),
    )
    assert report["ready"] is False
    assert report["transition_action_values"] == 1
    assert report["reconstructed_action_values"] == 1
    assert report["final_structural_action_values"] == 1
    assert report["finite_state_values"] == 2
    assert report["finite_action_values"] == 2
    assert report["camera_coverage"][0]["covered_steps"] == 1
    assert {item["code"] for item in report["issues"]} == {
        "RECONSTRUCTED_ACTION_REJECTED",
        "CAMERA_STEP_COVERAGE_INCOMPLETE",
    }

    numeric = preflight_training_export(
        object(),  # type: ignore[arg-type]
        "lerobot-v3",
        options=TrainingExportOptions(include_cameras=False),
    )
    assert numeric["ready"] is True
    assert numeric["cameras"] == []
    assert any("bootstrap/hold" in warning for warning in numeric["warnings"])


def test_runtime_aware_writer_receives_cancellation_progress_and_quota_before_publish(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset = _dataset()
    monkeypatch.setattr(export_module, "project_training_episodes", lambda *args, **kwargs: dataset)
    monkeypatch.setattr(
        export_module,
        "_preflight_projected_dataset",
        lambda *args, **kwargs: {
            "ready": True,
            "cameras": [],
            "issues": [],
        },
    )
    progress: list[tuple[float, str]] = []
    received: list[TrainingExportRuntime] = []

    def writer(document, projected, output_dir, *, options=None, runtime=None):
        del document, options
        assert projected is dataset
        assert isinstance(runtime, TrainingExportRuntime)
        received.append(runtime)
        runtime.report(0.5, "half")
        (output_dir / "payload.bin").write_bytes(b"x" * 128)
        _write_manifest(output_dir, projected, "test")
        return {}

    monkeypatch.setattr(export_module, "resolve_training_writer", lambda _, **kwargs: writer)
    output = tmp_path / "too-large"
    with pytest.raises(Exception, match="exceeds"):
        write_training_dataset(
            object(),  # type: ignore[arg-type]
            "test",
            output,
            max_bytes=64,
            progress=lambda value, detail: progress.append((value, detail)),
        )
    assert received and received[0].max_bytes == 64
    assert any(detail == "half" for _, detail in progress)
    assert not output.exists()

    archive = tmp_path / "too-large.zip"
    with pytest.raises(Exception, match="exceeds"):
        export_training_archive(
            _document_stub(dataset),  # type: ignore[arg-type]
            "test",
            archive,
            max_bytes=64,
        )
    assert not archive.exists()


def test_manifest_validation_distinguishes_source_observations_from_transition_samples(
    tmp_path: Path,
) -> None:
    dataset = _dataset_with_two_camera_steps(second_camera=True)
    manifest = {
        "schema": "fastsim-training-export-manifest/1",
        "format": {"id": "lerobot-v3"},
        "source": {"sha256": dataset.source_sha256},
        "exporter": {"name": "fastsim-fsr-viewer", "version": "test"},
        "selection": {"episodes": []},
        "projection": {
            "schema_version": dataset.schema_version,
            "source_episodes": 1,
            "source_observations": 2,
            "episodes": 1,
            "transition_samples": 1,
        },
        "alignment": {"clock": "test"},
        "semantics": {"state": "test"},
        "action_encoding": {"requested": "format-default", "stored": "physical"},
    }
    path = tmp_path / "manifest"
    path.mkdir()
    target = path / "fastsim_export_manifest.json"
    target.write_text(json.dumps(manifest), encoding="utf-8")
    export_module._require_manifest(path, format_id="lerobot-v3", dataset=dataset)

    manifest["projection"]["transition_samples"] = 2
    target.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(Exception, match="transition sample count"):
        export_module._require_manifest(path, format_id="lerobot-v3", dataset=dataset)


@pytest.mark.parametrize(
    ("format_id", "steps"),
    (
        ("lerobot-v3", 1),
        ("rlds-tfds", 2),
        ("robomimic-hdf5", 1),
        ("diffusion-policy-zarr", 1),
    ),
)
def test_public_result_counts_physical_output_not_source_observations(
    format_id: str,
    steps: int,
    tmp_path: Path,
) -> None:
    dataset = _dataset_with_two_camera_steps(second_camera=True)
    result = export_module._canonical_result(
        {"sample_count": steps, "episode_count": 1},
        dataset=dataset,
        preflight={"ready": True},
        format_id=format_id,
        output=tmp_path / "output",
        size_bytes=123,
    )
    assert result["source_observations"] == 2
    assert result["transition_samples"] == 1
    assert result["steps"] == steps
    assert result["sample_count"] == steps


def _write_manifest(output_dir: Path, dataset: TrainingDataset, format_id: str) -> None:
    (output_dir / "fastsim_export_manifest.json").write_text(
        json.dumps(_manifest_payload(dataset, format_id)),
        encoding="utf-8",
    )


class _DocumentStub:
    def __init__(self, source_sha256: str) -> None:
        self.file_sha256 = source_sha256


def _document_stub(dataset: TrainingDataset) -> _DocumentStub:
    return _DocumentStub(dataset.source_sha256)


def _write_owned_archive(
    output: Path,
    dataset: TrainingDataset,
    format_id: str,
    *,
    payload: bytes,
) -> None:
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_STORED) as archive:
        archive.writestr("demo/fastsim_export_manifest.json", json.dumps(_manifest_payload(dataset, format_id)))
        archive.writestr("demo/old.txt", payload)


def _manifest_payload(dataset: TrainingDataset, format_id: str) -> dict[str, object]:
    return {
        "schema": "fastsim-training-export-manifest/1",
        "format": {"id": format_id},
        "source": {"name": dataset.source_name, "sha256": dataset.source_sha256},
        "exporter": {"name": "fastsim-fsr-viewer", "version": "test"},
        "selection": {"episodes": []},
        "projection": {
            "schema_version": dataset.schema_version,
            "source_episodes": len(dataset.episodes),
            "source_observations": dataset.total_steps,
            "episodes": len(dataset.episodes),
            "steps": dataset.total_steps,
            "transition_samples": sum(max(0, len(episode.steps) - 1) for episode in dataset.episodes),
        },
        "alignment": {"clock": "test"},
        "semantics": {"state": "test"},
        "action_encoding": {"requested": "format-default", "stored": "physical"},
    }


def _dataset_with_two_camera_steps(*, second_camera: bool) -> TrainingDataset:
    camera = CameraDescriptor("front", "camera.front.rgb", 2, 2, "srgb")
    steps = []
    for index in range(2):
        frames = ()
        if index == 0 or second_camera:
            frames = (CameraFrameRef("front", camera.stream_id, 1, index, index / 30, index + 1),)
        steps.append(
            TrainingStep(
                step_index=index,
                generation=1,
                tick=index,
                sim_time_s=index / 30,
                anchor_record_sequence=index + 1,
                state=(0.1 + index,),
                action=(0.2 + index,),
                action_valid=(False,),
                camera_frames=frames,
            )
        )
    episode = TrainingEpisode(0, "run:generation-1", 1, tuple(steps), True, False)
    return TrainingDataset(
        schema_version="fastsim-training-dataset/1",
        source_name="source.fsr",
        source_sha256="b" * 64,
        axes=(TrainingAxis("robots.arm/arm/j0", "robots.arm", "arm", "j0", "rad"),),
        cameras=(camera,),
        episodes=(episode,),
        total_steps=2,
        truncated=False,
    )


def _dataset() -> TrainingDataset:
    step = TrainingStep(
        step_index=0,
        generation=1,
        tick=0,
        sim_time_s=0.0,
        anchor_record_sequence=1,
        state=(0.1,),
        action=(0.2,),
        action_valid=(True,),
        camera_frames=(),
    )
    episode = TrainingEpisode(
        episode_index=0,
        episode_id="run:generation-1",
        generation=1,
        steps=(step,),
        terminal=True,
        truncated=False,
    )
    return TrainingDataset(
        schema_version="fastsim-training-dataset/1",
        source_name="source.fsr",
        source_sha256="a" * 64,
        axes=(TrainingAxis("robots.arm/arm/j0", "robots.arm", "arm", "j0", "rad"),),
        cameras=(),
        episodes=(episode,),
        total_steps=1,
        truncated=False,
    )
