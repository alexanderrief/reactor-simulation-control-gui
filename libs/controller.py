"""Backward-compatible re-exports; prefer ``from libs.controllers import ...``."""

from libs.controllers import (
    Controller,
    FlatnessFeedbackController,
    LQRController,
    PIDController,
    StateFeedbackController,
    compute_lqr_gain,
)

__all__ = [
    "Controller",
    "StateFeedbackController",
    "FlatnessFeedbackController",
    "LQRController",
    "PIDController",
    "compute_lqr_gain",
]
