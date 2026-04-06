"""Abstract base class for ODE solvers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Callable, Optional, Tuple

import numpy as np

ProgressCallback = Optional[Callable[[float], None]]


class Solver(ABC):
    """Uniform interface: integrate dy/dt = fun(t, y) from t_span[0] to t_span[-1]."""

    @abstractmethod
    def integrate(
        self,
        fun: Callable[[float, np.ndarray], np.ndarray],
        t_span: Tuple[float, float],
        y0: np.ndarray,
        t_eval: Optional[np.ndarray] = None,
        *,
        progress_callback: ProgressCallback = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Parameters
        ----------
        fun : callable
            (t, y) -> dy/dt as 1d array same length as y0.
        t_span : (t0, t1)
        y0 : initial state, 1d
        t_eval : optional time grid for output (same semantics as scipy solve_ivp).
        progress_callback : optional ``f(p)`` with ``p`` in ``[0, 1]`` for UI progress.

        Returns
        -------
        t : 1d array of time points
        y : 2d array, shape (n_states, n_times)
        """
        ...
