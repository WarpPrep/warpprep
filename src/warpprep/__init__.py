"""Spatial processing for MRI research. Importing this package does not load CUDA."""

from .core.geometry import Grid, MotionSeries, SamplingPlan

__all__ = ["Grid", "MotionSeries", "SamplingPlan"]
