"""Luenberger observer for the reactor + sensor augmented model."""

from __future__ import annotations

from typing import Optional

import control as ct
import numpy as np
from scipy.integrate import solve_ivp
from scipy.signal import ss2tf

from libs.linearization import compute_linear_matrices
from libs.observers.base import Observer
from libs.solvers.fixed_step import rk4_fixed_step


class ReactorLuenbergerObserver(Observer):
    """
    Strecke (5 Zustände) + Beobachter (gleiche Dimension), gekoppelt über Messung xAs.
    """

    def __init__(
        self,
        params,
        L: Optional[np.ndarray] = None,
        desired_poles: Optional[np.ndarray] = None,
    ):
        self.params = params
        self.V = self.params["V"]
        self.cp_vol = self.params["cp_vol"]
        self.V_dot = self.params["V_dot"]
        self.T_in = self.params["T_in"]
        self.alpha_ma = self.params["alpha_ma"]
        self.A_O = self.params["A_O"]
        self.T_amb = self.params["T_amb"]
        self.beta = self.params["beta"]
        self.k_A = self.params["k_A"]
        self.E_A = self.params["E_A"]
        self.R = self.params["R"]
        self.k_B = self.params["k_B"]
        self.E_B = self.params["E_B"]
        self.x_A_in = self.params["x_A_in"]
        self.v = self.params["v"]
        self.l = self.params["l"]
        self.K = self.params["K"]
        self.tau1 = self.params["tau1"]
        self.tau2 = self.params["tau2"]
        self.mu = self.params["mu"]
        self.sigma = self.params["sigma"]

        self.A, self.B, x_op, self.u_op = compute_linear_matrices(params)
        n = self.A.shape[0]

        _num1, _den1 = ss2tf(
            self.A, self.B, np.array([[0, 0, 1]]), np.array([[0]])
        )

        A_aug = np.zeros((n + 2, n + 2))
        A_aug[:n, :n] = self.A
        A_aug[n, n + 1] = 1.0
        inv_tau = 1.0 / (self.tau1 * self.tau2)
        A_aug[n + 1, n] = -inv_tau
        A_aug[n + 1, n + 1] = -(self.tau1 + self.tau2) * inv_tau
        A_aug[n + 1, 1] += inv_tau

        B_aug = np.vstack(
            [
                self.B,
                [0.0],
                [0.0],
            ]
        )

        C_aug = np.zeros((1, n + 2))
        C_aug[0, n] = 1.0

        self.A_aug = A_aug
        self.B_aug = B_aug
        self.C_aug = C_aug

        _C_flatness = np.array([[0, 0, 1, 0, 0]])
        _D_flatness = np.array([[0]])
        _num2, _den2 = ss2tf(A_aug, B_aug, _C_flatness, _D_flatness)

        self.x_op = x_op.reshape((-1, 1))
        xA_op = x_op[1]
        z1_op = xA_op
        z2_op = 0.0
        x_op_aug = np.vstack([self.x_op, [[z1_op]], [[z2_op]]])
        self.x_op_aug = x_op_aug
        self.u_op = self.u_op.reshape((1, 1))

        if L is not None:
            self.L = np.array(L).reshape((-1, 1))
        elif desired_poles is not None:
            self.L = self.compute_gain(A_aug, C_aug, desired_poles).reshape((-1, 1))
        else:
            raise ValueError(
                "Either L or desired_poles must be provided to compute observer gain"
            )

    def n_states(self) -> int:
        return self.A_aug.shape[0]

    @staticmethod
    def compute_gain(A_aug, C_aug, desired_poles):
        """Beobachter-Gain L per Pole-Placement."""
        L_T = ct.place_acker(A_aug.T, C_aug.T, desired_poles)
        return L_T.T

    def nonlinear_dynamics(self, t, state, P):
        T, x_A, x_B, xAs, dxAs_dt = state

        r_A = self.k_A * np.exp(self.E_A / (self.R * (T)))
        r_B = self.k_B * np.exp(self.E_B / (self.R * (T)))

        dT_dt = (
            self.v / self.l * (self.T_in - T)
            + 1 / self.cp_vol * self.beta * r_A
            + P / (self.V * self.cp_vol)
            - self.alpha_ma * self.A_O * (T - self.T_amb) / (self.V * self.cp_vol)
        )

        dxA_dt = (
            self.v / self.l * (self.x_A_in - x_A) - r_A * x_A + r_B * x_B
        )

        dxB_dt = -r_B * x_B + r_A * x_A

        ddxAs_ddt = (
            (-1 / (self.tau1 * self.tau2)) * xAs
            - ((self.tau1 + self.tau2) / (self.tau1 * self.tau2)) * dxAs_dt
            + (1 / (self.tau1 * self.tau2)) * x_A
        )

        return [dT_dt, dxA_dt, dxB_dt, dxAs_dt, ddxAs_ddt]

    def linear_dynamics(self, t, state, P):
        x_vec = np.array(state).reshape((-1, 1))
        delta_x = x_vec - self.x_op_aug
        du = P - self.u_op
        dxdt = self.A_aug @ delta_x + self.B_aug * du
        return dxdt.flatten().tolist()

    def ode_observer(self, t, z, P, noise, mode):
        x = np.array(z[:5]).reshape((-1, 1))
        x_hat = np.array(z[5:10]).reshape((-1, 1))

        if mode == "nonlinear":
            dx = np.array(self.nonlinear_dynamics(t, x.flatten(), P)).reshape((-1, 1))
        elif mode == "linear":
            dx = np.array(self.linear_dynamics(t, x.flatten(), P)).reshape((-1, 1))
        else:
            raise ValueError("mode must be 'nonlinear' or 'linear'")
        y_meas = float(x[3])
        if noise:
            y_meas += np.random.normal(self.mu, self.sigma)

        y_op = float(self.C_aug @ self.x_op_aug)
        y_tilde = y_meas - y_op

        delta_u = P - self.u_op
        delta_xhat = x_hat - self.x_op_aug
        d_xhat = (
            self.A_aug @ delta_xhat
            + self.B_aug * delta_u
            + self.L @ (y_tilde - self.C_aug @ delta_xhat)
        )

        deriv = np.vstack([dx, d_xhat]).flatten()
        return deriv.tolist()

    def simulate(
        self,
        x0,
        xhat0,
        P,
        t_span,
        t_eval,
        mode,
        noise=False,
        method="rk45",
    ):
        z0 = np.concatenate([x0.flatten(), xhat0.flatten()])

        if method.lower() == "rk45":
            sol = solve_ivp(
                fun=lambda t, z: self.ode_observer(t, z, P, noise, mode),
                t_span=t_span,
                y0=z0,
                t_eval=t_eval,
                rtol=1e-6,
                atol=1e-8,
            )
            Z = sol.y
            t_out = sol.t

        elif method.lower() == "rk4":
            f = lambda t, z: np.array(self.ode_observer(t, z, P, noise, mode))
            Z = rk4_fixed_step(f, z0, t_eval)
            Z = np.asarray(Z)
            t_out = t_eval

        else:
            raise ValueError("Methode muss 'rk45' oder 'rk4' sein.")

        if noise:
            Z[3, :] += np.random.normal(self.mu, self.sigma, size=Z[3, :].shape)
        x = Z[:5, :]
        x_hat = Z[5:10, :]

        return t_out, x, x_hat

    def simulate_with_controller(
        self,
        x0,
        xhat0,
        controller,
        t_eval,
        mode="nonlinear",
        noise=False,
        method="rk45",
    ):
        x0 = np.asarray(x0, dtype=float).flatten()
        xhat0 = np.asarray(xhat0, dtype=float).flatten()
        z0 = np.concatenate([x0, xhat0])

        def f_obs(t, z):
            u = controller.control_law(z[5:].reshape((-1, 1)), t)
            return self.ode_observer(t, z, u, noise, mode)

        if method.lower() == "rk45":
            sol = solve_ivp(
                fun=f_obs,
                t_span=(t_eval[0], t_eval[-1]),
                y0=z0,
                t_eval=t_eval,
                rtol=1e-6,
                atol=1e-8,
            )
            Z = sol.y
            t_out = sol.t

        elif method.lower() == "rk4":
            Z = rk4_fixed_step(f_obs, z0, t_eval)
            t_out = t_eval

        else:
            raise ValueError(f"Unknown method: {method}")
        if noise:
            Z[3, :] += np.random.normal(self.mu, self.sigma, size=Z[3, :].shape)
        x = Z[:5, :]
        x_hat = Z[5:, :]

        u_log = np.array(
            [
                controller.control_law(x_hat[:, i].reshape((-1, 1)), t)
                for i, t in enumerate(t_out)
            ]
        ).flatten()

        return t_out, x, x_hat, u_log

    def print_info(self):
        print("L =")
        print(self.L)


# Backward-compatible name (legacy scripts use ``from libs.model import observer``)
observer = ReactorLuenbergerObserver
