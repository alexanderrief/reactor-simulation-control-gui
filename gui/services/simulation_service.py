"""Kapselt Aufrufe von libs.simulation und libs.models (keine UI)."""

from __future__ import annotations

import copy
from typing import Any, Dict, Tuple

import numpy as np

from libs.parameter import params as default_params
from libs.simulation import ClosedLoopSimulation, OpenLoopSimulation
from libs.simulation.result import SimulationResult
from libs.solvers.base import ProgressCallback

from gui.registry.components import (
    build_controller,
    build_model,
    build_observer,
    build_solver,
)


class SimulationService:
    def __init__(self, streckenparameter: Dict[str, Any]):
        self._p = copy.deepcopy(streckenparameter)

    def update_streckenparameter(self, streckenparameter: Dict[str, Any]) -> None:
        self._p = copy.deepcopy(streckenparameter)

    @property
    def params(self) -> Dict[str, Any]:
        return self._p

    def run_open_loop(
        self,
        model_name: str,
        solver_name: str,
        model_type: str,
        P: float,
        t_span: Tuple[float, float],
        n_points: int,
        *,
        rtol: float = 1e-6,
        atol: float = 1e-8,
        T0: float = 323.15,
        x_A0: float = 0.35,
        x_B0: float = 0.1,
        x_A_s0: float | None = None,
        dx_A_s0: float | None = None,
        with_noise: bool = False,
        progress_callback: ProgressCallback = None,
    ) -> SimulationResult:
        plant = build_model(model_name, self._p)
        solver = build_solver(solver_name, rtol=rtol, atol=atol)
        sim = OpenLoopSimulation(plant, solver)
        t_eval = np.linspace(t_span[0], t_span[1], int(n_points))

        if model_name.startswith("ReactorModel"):
            return sim.run_reactor(
                model_type,
                T0,
                x_A0,
                x_B0,
                P,
                t_span,
                t_eval,
                progress_callback=progress_callback,
            )

        x_as = float(x_A_s0 if x_A_s0 is not None else x_A0)
        dx_as = float(dx_A_s0 if dx_A_s0 is not None else 0.0)
        return sim.run_sensor_reactor(
            model_type,
            T0,
            x_A0,
            x_B0,
            x_as,
            dx_as,
            P,
            t_span,
            t_eval,
            with_noise=with_noise,
            progress_callback=progress_callback,
        )

    def run_closed_loop(
        self,
        controller_id: str,
        controller_spec: Dict[str, Any],
        L_vec: np.ndarray,
        solver_name: str,
        mode: str,
        noise: bool,
        t_span: Tuple[float, float],
        n_points: int,
        *,
        rtol: float = 1e-6,
        atol: float = 1e-8,
        x0: np.ndarray | None = None,
        xhat0: np.ndarray | None = None,
        progress_callback: ProgressCallback = None,
    ) -> SimulationResult:
        obs = build_observer(self._p, L=L_vec)
        ctrl = build_controller(controller_id, obs, controller_spec)
        solver = build_solver(solver_name, rtol=rtol, atol=atol)
        sim = ClosedLoopSimulation(obs, ctrl, noise=noise, mode=mode)

        t_eval = np.linspace(t_span[0], t_span[1], int(n_points))
        if x0 is None:
            x0 = np.asarray(obs.x_op_aug, dtype=float).flatten()
        else:
            x0 = np.asarray(x0, dtype=float).flatten()
        if xhat0 is None:
            xhat0 = np.zeros(5, dtype=float)
        else:
            xhat0 = np.asarray(xhat0, dtype=float).flatten()

        return sim.run(
            x0,
            xhat0,
            t_eval,
            solver,
            progress_callback=progress_callback,
        )


def default_streckenparameter() -> Dict[str, Any]:
    return copy.deepcopy(default_params)
