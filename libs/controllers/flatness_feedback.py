"""State feedback with flatness-based feedforward."""

from __future__ import annotations

from typing import Callable, Optional

import numpy as np
from scipy.signal import place_poles

from libs.controllers.base import Controller


class FlatnessFeedbackController(Controller):
    def __init__(
        self,
        A: np.ndarray,
        B: np.ndarray,
        C: np.ndarray,
        x_op: np.ndarray,
        u_op: np.ndarray,
        P_ff_function: Callable[[float], float],
        r: Optional[float] = None,
        K: Optional[np.ndarray] = None,
        poles: Optional[np.ndarray] = None,
    ):
        self.A = A
        self.B = B
        self.C = C
        self.x_op = x_op.reshape((-1, 1))
        self.u_op = u_op.reshape((-1, 1))

        if K is not None:
            self.K = np.array(K).reshape(1, -1)
        elif poles is not None:
            self.K = place_poles(A, B, poles, method="YT").gain_matrix
        else:
            raise ValueError("Entweder K oder poles müssen angegeben werden.")

        self.P_ff_function = P_ff_function

    def compute_control(self, t: float, x_hat: np.ndarray) -> float:
        x_hat = np.asarray(x_hat, dtype=float).reshape((-1, 1))
        dx = x_hat - self.x_op
        u_fb = -self.K @ dx
        u_ff = float(self.P_ff_function(t))
        u = u_ff + self.u_op + u_fb
        return float(u)

    def print_info(self) -> None:
        print("K =")
        print(self.K)
        print("P_ff_function =")
        print(self.P_ff_function)
