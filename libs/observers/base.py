"""Abstract observer interface."""

from __future__ import annotations

from abc import ABC, abstractmethod


class Observer(ABC):
    """Base class for state observers (Luenberger, Kalman, ...)."""

    @abstractmethod
    def n_states(self) -> int:
        """Dimension of estimated state."""
        ...
