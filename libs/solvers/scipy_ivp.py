"""SciPy solve_ivp wrapper."""

from __future__ import annotations

from typing import Callable, Optional, Tuple

import numpy as np
from scipy.integrate import solve_ivp

from libs.solvers.base import Solver


class ScipyIvpSolver(Solver):
    """Adaptive integration via scipy.integrate.solve_ivp (e.g. RK45)."""

    def __init__(
        self,
        method: str = "RK45",
        rtol: float = 1e-6,
        atol: float = 1e-8,
    ):
        self.method = method
        self.rtol = rtol
        self.atol = atol

    def integrate(
        self,
        fun: Callable[[float, np.ndarray], np.ndarray],
        t_span: Tuple[float, float],
        y0: np.ndarray,
        t_eval: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        y0 = np.asarray(y0, dtype=float).flatten()

        def _fun(t, y):
            return np.asarray(fun(t, y), dtype=float).flatten()

        sol = solve_ivp(
            _fun,
            t_span,
            y0,
            t_eval=t_eval,
            method=self.method,
            rtol=self.rtol,
            atol=self.atol,
        )
        if not sol.success:
            raise RuntimeError(sol.message)
        t = sol.t
        y = sol.y
        return t, y
