"""Open-loop integration: plant + solver."""

from __future__ import annotations

from typing import Union

import numpy as np

from libs.models.reactor import ReactorModel
from libs.models.sensor_reactor import SensorReactorModel
from libs.simulation.result import SimulationResult
from libs.solvers.base import ProgressCallback, Solver


class OpenLoopSimulation:
    def __init__(self, plant: Union[ReactorModel, SensorReactorModel], solver: Solver):
        self.plant = plant
        self.solver = solver

    def run_reactor(
        self,
        model_type: str,
        T0: float,
        x_A0: float,
        x_B0: float,
        P: float,
        t_span: tuple,
        t_eval: np.ndarray,
        *,
        progress_callback: ProgressCallback = None,
    ) -> SimulationResult:
        y0 = np.array([T0, x_A0, x_B0], dtype=float)
        if model_type == "nonlinear":

            def fun(t, y):
                return np.asarray(
                    self.plant.nonlinear_dynamics(t, y, P), dtype=float
                ).flatten()

        elif model_type == "linear":

            def fun(t, y):
                return np.asarray(
                    self.plant.linear_dynamics(t, y, P), dtype=float
                ).flatten()

        else:
            raise ValueError("model_type must be 'nonlinear' or 'linear'")

        t, y = self.solver.integrate(
            fun,
            t_span,
            y0,
            t_eval=t_eval,
            progress_callback=progress_callback,
        )
        return SimulationResult(t=t, x=y, meta={"model_type": model_type, "P": P})

    def run_sensor_reactor(
        self,
        model_type: str,
        T0: float,
        x_A0: float,
        x_B0: float,
        x_A_s0: float,
        dx_A_s0: float,
        P: float,
        t_span: tuple,
        t_eval: np.ndarray,
        with_noise: bool = False,
        *,
        progress_callback: ProgressCallback = None,
    ) -> SimulationResult:
        y0 = np.array([T0, x_A0, x_B0, x_A_s0, dx_A_s0], dtype=float)
        if model_type == "nonlinear":

            def fun(t, y):
                return np.asarray(
                    self.plant.nonlinear_dynamics(t, y, P), dtype=float
                ).flatten()

        elif model_type == "linear":

            def fun(t, y):
                return np.asarray(
                    self.plant.linear_dynamics(t, y, P), dtype=float
                ).flatten()

        else:
            raise ValueError("model_type must be 'nonlinear' or 'linear'")

        t, y = self.solver.integrate(
            fun,
            t_span,
            y0,
            t_eval=t_eval,
            progress_callback=progress_callback,
        )
        if with_noise:
            y = np.array(y, copy=True)
            y[3, :] += np.random.normal(
                self.plant.mu, self.plant.sigma, size=y.shape[1]
            )
        return SimulationResult(
            t=t,
            x=y,
            meta={"model_type": model_type, "P": P, "with_noise": with_noise},
        )
