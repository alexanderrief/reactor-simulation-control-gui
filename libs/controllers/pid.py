"""SISO PID controller (ideal form, optional anti-windup on integrated error)."""

from __future__ import annotations

from typing import Callable, Optional

import numpy as np

from libs.controllers.base import Controller


class PIDController(Controller):
    """
    u = u_op + Kp e + Ki * integral(e) + Kd * de/dt
    with e = r - y, y = output_index component of x_hat or custom output_fn(x_hat).
    """

    def __init__(
        self,
        Kp: float,
        Ki: float,
        Kd: float,
        r: float,
        u_op: float = 0.0,
        *,
        output_index: Optional[int] = 0,
        output_fn: Optional[Callable[[np.ndarray], float]] = None,
        anti_windup: bool = False,
        u_min: float = -np.inf,
        u_max: float = np.inf,
    ):
        self.Kp = float(Kp)
        self.Ki = float(Ki)
        self.Kd = float(Kd)
        self.r = float(r)
        self.u_op = float(u_op)
        self.output_index = output_index
        self.output_fn = output_fn
        self.anti_windup = anti_windup
        self.u_min = u_min
        self.u_max = u_max
        self._ei = 0.0
        self._y_prev: Optional[float] = None
        self._t_prev: Optional[float] = None

    def _measurement(self, x_hat: np.ndarray) -> float:
        x_hat = np.asarray(x_hat, dtype=float).flatten()
        if self.output_fn is not None:
            return float(self.output_fn(x_hat))
        return float(x_hat[self.output_index])

    def compute_control(self, t: float, x_hat: np.ndarray) -> float:
        y = self._measurement(x_hat)
        e = self.r - y
        if self._t_prev is None:
            dt = 0.0
            dedt = 0.0
        else:
            dt = max(t - self._t_prev, 0.0)
            if dt > 0 and self._y_prev is not None:
                dedt = -(y - self._y_prev) / dt
            else:
                dedt = 0.0
        self._ei += e * dt
        u = self.u_op + self.Kp * e + self.Ki * self._ei + self.Kd * dedt
        u_sat = float(np.clip(u, self.u_min, self.u_max))
        if self.anti_windup and u_sat != u:
            self._ei -= e * dt
        self._t_prev = t
        self._y_prev = y
        return u_sat

    def reset(self) -> None:
        self._ei = 0.0
        self._y_prev = None
        self._t_prev = None
