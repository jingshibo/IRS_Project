"""Standalone raw-signal classification algorithm."""

from .pipeline import PipelineConfig, prepare_dataset, run_pipeline

__all__ = ["PipelineConfig", "prepare_dataset", "run_pipeline"]
