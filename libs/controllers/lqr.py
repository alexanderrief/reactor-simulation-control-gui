"""Linear-quadratic regulator (continuous-time) via algebraic Riccati equation."""

from __future__ import annotations

from typing import Optional

import numpy as np
from scipy import linalg

from libs.controllers.base import Controller


def compute_lqr_gain(
    A: np.ndarray,
    B: np.ndarray,
    Q: np.ndarray,
    R: np.ndarray,
    N: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Return K for u = -K x (state in deviation form) minimizing cost with Q, R
    and optional cross-weight N (integral x'Qx + u'Ru + 2 x'Nu).
    Uses scipy.linalg.solve_continuous_are.
    """
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    Q = np.asarray(Q, dtype=float)
    R = np.asarray(R, dtype=float)
    if N is None:
        P = linalg.solve_continuous_are(A, B, Q, R)
        K = np.linalg.solve(R, B.T @ P)
        return np.asarray(K, dtype=float)
    N = np.asarray(N, dtype=float)
    Rinv = np.linalg.inv(R)
    A_bar = A - B @ Rinv @ N.T
    Q_bar = Q - N @ Rinv @ N.T
    P = linalg.solve_continuous_are(A_bar, B, Q_bar, R)
    K = Rinv @ (B.T @ P + N.T)
    return np.asarray(K, dtype=float)


class LQRController(Controller):
    """
    u = u_op - K (x_hat - x_op)  (regulation about operating point).
    """

    def __init__(
        self,
        A: np.ndarray,
        B: np.ndarray,
        x_op: np.ndarray,
        u_op: np.ndarray,
        Q: np.ndarray,
        R: np.ndarray,
        N: Optional[np.ndarray] = None,
    ):
        self.A = np.asarray(A, dtype=float)
        self.B = np.asarray(B, dtype=float)
        self.x_op = np.asarray(x_op, dtype=float).reshape((-1, 1))
        self.u_op = np.asarray(u_op, dtype=float).reshape((-1, 1))
        self.K = compute_lqr_gain(A, B, Q, R, N=N)

    def compute_control(self, t: float, x_hat: np.ndarray) -> float:
        x_hat = np.asarray(x_hat, dtype=float).reshape((-1, 1))
        dx = x_hat - self.x_op
        du = -self.K @ dx
        u = self.u_op + du
        return float(u.item())

    def print_info(self) -> None:
        print("K (LQR) =")
        print(self.K)
