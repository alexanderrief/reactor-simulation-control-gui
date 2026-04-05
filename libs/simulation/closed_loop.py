"""Closed-loop: plant + Luenberger observer + controller + solver."""

from __future__ import annotations

import numpy as np

from libs.controllers.base import Controller
from libs.observers.reactor_luenberger import ReactorLuenbergerObserver
from libs.simulation.result import SimulationResult
from libs.solvers.base import Solver
from libs.solvers.fixed_step import EulerFixedSolver, RK4FixedSolver
from libs.solvers.fixed_step import euler_fixed_step, rk4_fixed_step
from libs.solvers.scipy_ivp import ScipyIvpSolver


class ClosedLoopSimulation:
    """
    Toolbox-style composition: reactor observer, state-feedback-style controller,
    and numerical solver (SciPy IVP, fixed RK4, or Euler).
    """

    def __init__(
        self,
        reactor_observer: ReactorLuenbergerObserver,
        controller: Controller,
        *,
        noise: bool = False,
        mode: str = "nonlinear",
    ):
        self.obs = reactor_observer
        self.controller = controller
        self.noise = noise
        self.mode = mode

    def run(
        self,
        x0: np.ndarray,
        xhat0: np.ndarray,
        t_eval: np.ndarray,
        solver: Solver,
    ) -> SimulationResult:
        x0 = np.asarray(x0, dtype=float).flatten()
        xhat0 = np.asarray(xhat0, dtype=float).flatten()
        z0 = np.concatenate([x0, xhat0])

        def rhs(t, z):
            u = self.controller.control_law(z[5:].reshape((-1, 1)), t)
            return np.asarray(
                self.obs.ode_observer(t, z, u, self.noise, self.mode), dtype=float
            ).flatten()

        if isinstance(solver, ScipyIvpSolver):
            t, Z = solver.integrate(
                rhs,
                (float(t_eval[0]), float(t_eval[-1])),
                z0,
                t_eval=t_eval,
            )
        elif isinstance(solver, RK4FixedSolver):
            Z = rk4_fixed_step(rhs, z0, t_eval)
            t = t_eval
        elif isinstance(solver, EulerFixedSolver):
            Z = euler_fixed_step(rhs, z0, t_eval)
            t = t_eval
        else:
            t, Z = solver.integrate(
                rhs, (float(t_eval[0]), float(t_eval[-1])), z0, t_eval=t_eval
            )

        if self.noise:
            Z[3, :] += np.random.normal(
                self.obs.mu, self.obs.sigma, size=Z[3, :].shape
            )

        x = Z[:5, :]
        x_hat = Z[5:, :]
        u_log = np.array(
            [
                self.controller.control_law(x_hat[:, i].reshape((-1, 1)), float(t_i))
                for i, t_i in enumerate(t)
            ]
        ).flatten()

        return SimulationResult(
            t=t,
            x=x,
            x_hat=x_hat,
            u=u_log,
            meta={"mode": self.mode, "noise": self.noise},
        )
