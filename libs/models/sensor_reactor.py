"""Reactor with sensor dynamics (augmented states)."""

from __future__ import annotations

import numpy as np
from scipy.integrate import solve_ivp

from libs.linearization import compute_linear_matrices


class SensorReactorModel:
    def __init__(self, params):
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

        self.A, self.B, self.x_op, self.u_op = compute_linear_matrices(params)
        n = self.A.shape[0]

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

        x_op = self.x_op

        xA_op = x_op[1]
        z1_op = self.K * xA_op
        z2_op = 0.0

        self.x_op_aug = np.hstack([x_op, z1_op, z2_op])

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
        dx = np.array(state) - self.x_op_aug
        du = P - self.u_op
        dxdt = self.A_aug.dot(dx) + self.B_aug.flatten() * du
        return dxdt.tolist()

    def simulate(
        self,
        model_type,
        T0,
        x_A0,
        x_B0,
        x_A_s0,
        dx_A_s0,
        P,
        t_span,
        t_eval,
        with_noise=False,
    ):
        y0 = [T0, x_A0, x_B0, x_A_s0, dx_A_s0]
        if model_type == "nonlinear":
            sol = solve_ivp(
                self.nonlinear_dynamics,
                t_span,
                y0,
                args=(P,),
                t_eval=t_eval,
                method="RK45",
            )
        elif model_type == "linear":
            sol = solve_ivp(
                self.linear_dynamics,
                t_span,
                y0,
                args=(P,),
                t_eval=t_eval,
                method="RK45",
            )
        else:
            raise ValueError("model_type must be 'nonlinear' or 'linear'")

        x_hist = sol.y.T
        t_hist = sol.t

        if with_noise:
            noise = np.random.normal(self.mu, self.sigma, size=len(t_hist))
            x_hist[:, 3] += noise
        return t_hist, x_hist

    def check_observability(self):
        n = self.A_aug.shape[0]
        O = np.vstack(
            [self.C_aug @ np.linalg.matrix_power(self.A_aug, i) for i in range(n)]
        )
        rank_O = np.linalg.matrix_rank(O)
        is_obs = rank_O == n

        return O, rank_O, is_obs

    def eigenvalues(self):
        return np.linalg.eigvals(self.A_aug)
