"""Abstract controller base."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class Controller(ABC):
    """SISO control input from estimated state and time."""

    @abstractmethod
    def compute_control(self, t: float, x_hat: np.ndarray) -> float:
        """Return scalar control u at time t given state estimate x_hat (column or 1d)."""
        ...

    def control_law(self, x_hat: np.ndarray, t: float) -> float:
        """Legacy API: same as compute_control(t, x_hat)."""
        return self.compute_control(t, x_hat)
