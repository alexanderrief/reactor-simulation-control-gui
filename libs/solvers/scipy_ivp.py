"""SciPy solve_ivp wrapper."""

from __future__ import annotations

from typing import Callable, List, Optional, Tuple

import numpy as np
from scipy.integrate import solve_ivp

from libs.solvers.base import ProgressCallback, Solver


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
        *,
        progress_callback: ProgressCallback = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        y0 = np.asarray(y0, dtype=float).flatten()

        def _fun(t, y):
            return np.asarray(fun(t, y), dtype=float).flatten()

        if t_eval is None:
            raise ValueError("ScipyIvpSolver benötigt t_eval für die Ausgabe.")

        t_eval = np.asarray(t_eval, dtype=float)
        n = len(t_eval)
        if n < 2:
            raise ValueError("t_eval muss mindestens zwei Punkte enthalten.")

        if progress_callback is None:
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
            return sol.t, sol.y

        # Segmentierte Integration für Fortschrittsanzeige (ohne Ergebnis zu verfälschen)
        chunk_size = max(2, min(500, n // 15 + 2))
        t_parts: List[np.ndarray] = []
        y_parts: List[np.ndarray] = []
        y = y0.copy()
        start_idx = 0

        while start_idx < n - 1:
            end_idx = min(start_idx + chunk_size - 1, n - 1)
            t_chunk = t_eval[start_idx : end_idx + 1]
            sol = solve_ivp(
                _fun,
                (float(t_chunk[0]), float(t_chunk[-1])),
                y,
                t_eval=t_chunk,
                method=self.method,
                rtol=self.rtol,
                atol=self.atol,
            )
            if not sol.success:
                raise RuntimeError(sol.message)
            if start_idx == 0:
                t_parts.append(sol.t)
                y_parts.append(sol.y)
            else:
                t_parts.append(sol.t[1:])
                y_parts.append(sol.y[:, 1:])
            y = sol.y[:, -1]
            progress_callback(float(end_idx) / float(n - 1))
            if end_idx >= n - 1:
                break
            start_idx = end_idx

        t = np.concatenate(t_parts)
        y = np.concatenate(y_parts, axis=1)
        return t, y
