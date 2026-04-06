"""
Registrierte Fabriken für Modelle, Solver und Controller

Flatness ist über create_flatness_function angebunden.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Tuple

import numpy as np

from libs.controllers import (
    FlatnessFeedbackController,
    LQRController,
    StateFeedbackController,
)
from libs.controllers.base import Controller
from libs.feedforward import create_flatness_function
from libs.models import ReactorModel, SensorReactorModel
from libs.observers import ReactorLuenbergerObserver
from libs.solvers import EulerFixedSolver, RK4FixedSolver, ScipyIvpSolver


def list_models() -> List[str]:
    return ["ReactorModel (3 Zustände)", "SensorReactorModel (5 Zustände)"]


def list_solvers() -> List[str]:
    return ["SciPy RK45", "RK4 (fest)", "Euler (fest)"]


def list_controller_ids() -> List[str]:
    return ["Flatness + Zustandsrückführung", "Zustandsrückführung + Vorfilter",  "LQR"]


def _make_model(name: str, params: Dict[str, Any]):
    if name.startswith("ReactorModel"):
        return ReactorModel(params)
    if name.startswith("SensorReactorModel"):
        return SensorReactorModel(params)
    raise ValueError(f"Unbekanntes Modell: {name}")


def build_model(name: str, params: Dict[str, Any]):
    return _make_model(name, params)


def build_solver(
    name: str,
    *,
    rtol: float = 1e-6,
    atol: float = 1e-8,
) -> Any:
    if name == "SciPy RK45":
        return ScipyIvpSolver(method="RK45", rtol=rtol, atol=atol)
    if name == "RK4 (fest)":
        return RK4FixedSolver()
    if name == "Euler (fest)":
        return EulerFixedSolver()
    raise ValueError(f"Unbekannter Solver: {name}")


def build_observer(
    params: Dict[str, Any],
    L: np.ndarray,
) -> ReactorLuenbergerObserver:
    return ReactorLuenbergerObserver(params, L=L)


# Ausgangsvektor C für Regler (x_B)
C_XB = np.array([[0, 0, 1, 0, 0]])


def build_controller(
    controller_id: str,
    obs: ReactorLuenbergerObserver,
    spec: Dict[str, Any],
) -> Controller:
    A, B = obs.A_aug, obs.B_aug
    x_op, u_op = obs.x_op_aug, obs.u_op

    if controller_id == "Zustandsrückführung + Vorfilter":
        K = np.asarray(spec["K"], dtype=float).reshape(1, -1)
        r = float(spec["r"])
        return StateFeedbackController(A, B, C_XB, x_op, u_op, r, K=K)

    if controller_id == "Flatness + Rückführung":
        K = np.asarray(spec["K"], dtype=float).reshape(1, -1)
        b = np.asarray(spec["b"], dtype=float).flatten()
        y0 = float(spec["y0"])
        y1 = float(spec["y1"])
        T_ff = float(spec["T_ff"])
        u_ff = create_flatness_function(b.tolist(), y0, y1, T_ff)
        return FlatnessFeedbackController(
            A, B, C_XB, x_op, u_op, u_ff, K=K
        )

    if controller_id == "LQR":
        Q = np.diag(np.asarray(spec["Q_diag"], dtype=float).flatten())
        R = np.asarray(spec["R"], dtype=float).reshape(1, 1)
        return LQRController(A, B, x_op, u_op, Q, R)

    raise ValueError(f"Unbekannter Regler: {controller_id}")
