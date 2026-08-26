"""Training-data projection API for FSR recordings."""

from .export import (
    PreparedTrainingExport,
    export_training_archive,
    preflight_training_export,
    prepare_training_export,
    write_training_dataset,
)
from .model import (
    CameraDescriptor,
    CameraFrameRef,
    TrainingAxis,
    TrainingDataset,
    TrainingEpisode,
    TrainingStep,
)
from .projection import EpisodeProjection, project_training_episodes
from .registry import (
    TrainingExportOptions,
    TrainingFormatDescriptor,
    TrainingFormatRegistry,
    training_format_catalog,
    training_format_descriptors,
)

__all__ = (
    "CameraDescriptor",
    "CameraFrameRef",
    "EpisodeProjection",
    "PreparedTrainingExport",
    "TrainingAxis",
    "TrainingDataset",
    "TrainingEpisode",
    "TrainingExportOptions",
    "TrainingFormatDescriptor",
    "TrainingFormatRegistry",
    "TrainingStep",
    "export_training_archive",
    "preflight_training_export",
    "prepare_training_export",
    "project_training_episodes",
    "training_format_catalog",
    "training_format_descriptors",
    "write_training_dataset",
)
