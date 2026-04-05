"""State feedback with prefilter (stationary accuracy on measured output)."""

from __future__ import annotations

from typing import Optional

import numpy as np
from numpy.linalg import inv
from scipy.signal import place_poles

from libs.controllers.base import Controller


class StateFeedbackController(Controller):
    def __init__(
        self,
        A: np.ndarray,
        B: np.ndarray,
        C: np.ndarray,
        x_op: np.ndarray,
        u_op: np.ndarray,
        r: float,
        K: Optional[np.ndarray] = None,
        poles: Optional[np.ndarray] = None,
    ):
        self.A = A
        self.B = B
        self.C = C
        self.x_op = x_op.reshape((-1, 1))
        self.u_op = u_op.reshape((-1, 1))
        self.r = r

        if K is not None:
            self.K = np.array(K).reshape(1, -1)
        elif poles is not None:
            self.K = place_poles(A, B, poles, method="YT").gain_matrix
        else:
            raise ValueError("Entweder K oder poles müssen angegeben werden.")

        A_cl = A - B @ self.K
        CB = C @ inv(A_cl) @ B
        self.V = -inv(CB)

    def compute_control(self, t: float, x_hat: np.ndarray) -> float:
        x_hat = np.asarray(x_hat, dtype=float).reshape((-1, 1))
        y_op = self.C @ self.x_op
        delta_r = self.r - y_op
        dx = x_hat - self.x_op
        du = -self.K @ dx + self.V * delta_r
        u = du + self.u_op
        return float(u.item())

    def print_info(self) -> None:
        print("K =")
        print(self.K)
        print("V =")
        print(self.V)
