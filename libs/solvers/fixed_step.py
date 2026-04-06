"""Fixed-step explicit integrators (RK4, Euler)."""

from __future__ import annotations

from typing import Callable, Optional, Tuple

import numpy as np

from libs.solvers.base import ProgressCallback, Solver


def rk4_fixed_step(
    f: Callable[[float, np.ndarray], np.ndarray],
    z0: np.ndarray,
    t_eval: np.ndarray,
    *,
    progress_callback: ProgressCallback = None,
) -> np.ndarray:
    """
    Classical RK4 on an equidistant grid t_eval.
    Returns Z with shape (n_states, len(t_eval)) (same layout as solve_ivp sol.y).

    Raises
    ------
    RuntimeError
        If states or derivatives become non-finite (typical if step size h is too large
        for a stiff / strongly nonlinear ODE — use ``ScipyIvpSolver`` or more time points).
    """
    z0 = np.asarray(z0, dtype=float).flatten()
    t_eval = np.asarray(t_eval, dtype=float)
    n = len(t_eval)
    if n < 2:
        raise ValueError("t_eval must contain at least two points")
    diffs = np.diff(t_eval)
    h = float(diffs[0])
    if not np.allclose(diffs, h, rtol=1e-7, atol=1e-12):
        raise ValueError("RK4: t_eval muss äquidistant sein.")

    d = len(z0)
    Z = np.zeros((n, d))
    Z[0] = z0
    if not np.all(np.isfinite(Z[0])):
        raise RuntimeError("RK4: Anfangszustand enthält nicht-finite Werte.")

    if progress_callback is not None:
        progress_callback(0.0)

    for i in range(n - 1):
        t = t_eval[i]
        z = np.asarray(Z[i])
        k1 = np.asarray(f(t, z), dtype=float).flatten()
        k2 = np.asarray(f(t + h / 2, z + h / 2 * k1), dtype=float).flatten()
        k3 = np.asarray(f(t + h / 2, z + h / 2 * k2), dtype=float).flatten()
        k4 = np.asarray(f(t + h, z + h * k3), dtype=float).flatten()
        for name, kv in (("k1", k1), ("k2", k2), ("k3", k3), ("k4", k4)):
            if kv.shape != (d,) or not np.all(np.isfinite(kv)):
                raise RuntimeError(
                    "RK4: nicht-finite Ableitung "
                    f"({name}) bei t≈{t:.6g}, h={h:g}. "
                    "Tipp: Solver „SciPy RK45“ wählen oder Zeitschrittanzahl erhöhen."
                )
        z_next = z + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        if not np.all(np.isfinite(z_next)):
            raise RuntimeError(
                f"RK4: nicht-finite Zustände nach Schritt bei t≈{t_eval[i + 1]:.6g} (h={h:g}). "
                "Tipp: Solver „SciPy RK45“ wählen oder Zeitschrittanzahl erhöhen."
            )
        Z[i + 1] = z_next
        if progress_callback is not None and n > 1:
            progress_callback((i + 1) / (n - 1))

    if progress_callback is not None:
        progress_callback(1.0)

    return Z.T


def euler_fixed_step(
    f: Callable[[float, np.ndarray], np.ndarray],
    z0: np.ndarray,
    t_eval: np.ndarray,
    *,
    progress_callback: ProgressCallback = None,
) -> np.ndarray:
    """Explicit Euler on an equidistant grid."""
    z0 = np.asarray(z0, dtype=float).flatten()
    t_eval = np.asarray(t_eval, dtype=float)
    n = len(t_eval)
    if n < 2:
        raise ValueError("t_eval must contain at least two points")
    d = len(z0)
    Z = np.zeros((n, d))
    Z[0] = z0
    diffs = np.diff(t_eval)
    h = float(diffs[0])
    if not np.allclose(diffs, h, rtol=1e-7, atol=1e-12):
        raise ValueError("Euler: t_eval muss äquidistant sein.")

    if progress_callback is not None:
        progress_callback(0.0)

    for i in range(n - 1):
        t = t_eval[i]
        z = np.asarray(Z[i])
        k = np.asarray(f(t, z), dtype=float).flatten()
        if not np.all(np.isfinite(k)):
            raise RuntimeError(
                f"Euler: nicht-finite Ableitung bei t≈{t:.6g}, h={h:g}. "
                "Tipp: Solver „SciPy RK45“ oder kleinere Schrittweite."
            )
        z_next = z + h * k
        if not np.all(np.isfinite(z_next)):
            raise RuntimeError(
                f"Euler: nicht-finite Zustände bei t≈{t_eval[i + 1]:.6g}. "
                "Tipp: Solver „SciPy RK45“ oder kleinere Schrittweite."
            )
        Z[i + 1] = z_next
        if progress_callback is not None and n > 1:
            progress_callback((i + 1) / (n - 1))

    if progress_callback is not None:
        progress_callback(1.0)

    return Z.T


class RK4FixedSolver(Solver):
    """RK4 with fixed step h = t_eval[1] - t_eval[0]."""

    def integrate(
        self,
        fun: Callable[[float, np.ndarray], np.ndarray],
        t_span: Tuple[float, float],
        y0: np.ndarray,
        t_eval: Optional[np.ndarray] = None,
        *,
        progress_callback: ProgressCallback = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        if t_eval is None:
            raise ValueError("RK4FixedSolver requires t_eval (equidistant grid)")
        t_eval = np.asarray(t_eval, dtype=float)
        y = rk4_fixed_step(fun, y0, t_eval, progress_callback=progress_callback)
        return t_eval, y


class EulerFixedSolver(Solver):
    """Explicit Euler with fixed step h = t_eval[1] - t_eval[0]."""

    def integrate(
        self,
        fun: Callable[[float, np.ndarray], np.ndarray],
        t_span: Tuple[float, float],
        y0: np.ndarray,
        t_eval: Optional[np.ndarray] = None,
        *,
        progress_callback: ProgressCallback = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        if t_eval is None:
            raise ValueError("EulerFixedSolver requires t_eval (equidistant grid)")
        t_eval = np.asarray(t_eval, dtype=float)
        y = euler_fixed_step(fun, y0, t_eval, progress_callback=progress_callback)
        return t_eval, y
