"""Fixed-step explicit integrators (RK4, Euler)."""

from __future__ import annotations

from typing import Callable, Optional, Tuple

import numpy as np

from libs.solvers.base import Solver


def rk4_fixed_step(
    f: Callable[[float, np.ndarray], np.ndarray],
    z0: np.ndarray,
    t_eval: np.ndarray,
) -> np.ndarray:
    """
    Classical RK4 on an equidistant grid t_eval.
    Returns Z with shape (n_states, len(t_eval)) (same layout as solve_ivp sol.y).
    """
    z0 = np.asarray(z0, dtype=float).flatten()
    t_eval = np.asarray(t_eval, dtype=float)
    n = len(t_eval)
    if n < 2:
        raise ValueError("t_eval must contain at least two points")
    h = t_eval[1] - t_eval[0]
    d = len(z0)
    Z = np.zeros((n, d))
    Z[0] = z0

    for i in range(n - 1):
        t = t_eval[i]
        z = np.asarray(Z[i])
        k1 = np.asarray(f(t, z), dtype=float).flatten()
        k2 = np.asarray(f(t + h / 2, z + h / 2 * k1), dtype=float).flatten()
        k3 = np.asarray(f(t + h / 2, z + h / 2 * k2), dtype=float).flatten()
        k4 = np.asarray(f(t + h, z + h * k3), dtype=float).flatten()
        Z[i + 1] = z + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
    return Z.T


def euler_fixed_step(
    f: Callable[[float, np.ndarray], np.ndarray],
    z0: np.ndarray,
    t_eval: np.ndarray,
) -> np.ndarray:
    """Explicit Euler on an equidistant grid."""
    z0 = np.asarray(z0, dtype=float).flatten()
    t_eval = np.asarray(t_eval, dtype=float)
    n = len(t_eval)
    if n < 2:
        raise ValueError("t_eval must contain at least two points")
    h = t_eval[1] - t_eval[0]
    d = len(z0)
    Z = np.zeros((n, d))
    Z[0] = z0
    for i in range(n - 1):
        t = t_eval[i]
        z = np.asarray(Z[i])
        k = np.asarray(f(t, z), dtype=float).flatten()
        Z[i + 1] = z + h * k
    return Z.T


class RK4FixedSolver(Solver):
    """RK4 with fixed step h = t_eval[1] - t_eval[0]."""

    def integrate(
        self,
        fun: Callable[[float, np.ndarray], np.ndarray],
        t_span: Tuple[float, float],
        y0: np.ndarray,
        t_eval: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        if t_eval is None:
            raise ValueError("RK4FixedSolver requires t_eval (equidistant grid)")
        t_eval = np.asarray(t_eval, dtype=float)
        y = rk4_fixed_step(fun, y0, t_eval)
        return t_eval, y


class EulerFixedSolver(Solver):
    """Explicit Euler with fixed step h = t_eval[1] - t_eval[0]."""

    def integrate(
        self,
        fun: Callable[[float, np.ndarray], np.ndarray],
        t_span: Tuple[float, float],
        y0: np.ndarray,
        t_eval: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        if t_eval is None:
            raise ValueError("EulerFixedSolver requires t_eval (equidistant grid)")
        t_eval = np.asarray(t_eval, dtype=float)
        y = euler_fixed_step(fun, y0, t_eval)
        return t_eval, y
