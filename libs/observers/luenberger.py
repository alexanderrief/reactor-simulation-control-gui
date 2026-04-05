"""Generic Luenberger observer for linear error dynamics (LTI, deviation form)."""

from __future__ import annotations

import numpy as np

from libs.observers.base import Observer


class LuenbergerObserver(Observer):
    """
    Continuous-time Luenberger observer for dx_hat/dt = A x_hat + B u + L (y - C x_hat)
    in deviation coordinates about (x_op, u_op) if plant is linearized.
    """

    def __init__(
        self,
        A: np.ndarray,
        B: np.ndarray,
        C: np.ndarray,
        L: np.ndarray,
    ):
        self.A = np.asarray(A, dtype=float)
        self.B = np.asarray(B, dtype=float)
        self.C = np.asarray(C, dtype=float)
        self.L = np.asarray(L, dtype=float).reshape(-1, 1)

    def n_states(self) -> int:
        return self.A.shape[0]

    def observer_derivative(
        self,
        delta_x_hat: np.ndarray,
        delta_u: float,
        y_tilde: float,
    ) -> np.ndarray:
        """Innovation y_tilde = y - C x_hat (already in appropriate coordinates)."""
        dxh = np.asarray(delta_x_hat, dtype=float).reshape(-1, 1)
        return self.A @ dxh + self.B * delta_u + self.L * y_tilde
