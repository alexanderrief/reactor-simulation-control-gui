"""Reactor plant model (3 states: T, x_A, x_B)."""

from __future__ import annotations

import numpy as np
from scipy.integrate import solve_ivp

from libs.linearization import compute_linear_matrices


class ReactorModel:
    def __init__(self, params):
        self.params = params
        self.A, self.B, self.x_op, self.u_op = compute_linear_matrices(params)

    def nonlinear_dynamics(self, t, state, P):
        """
        Nichtlineare Zustandsgleichungen des Reaktors.
        t: Zeit
        state: [T, x_A, x_B]
        P: Heizleistung als Stellgröße
        """
        T, x_A, x_B = state
        V = self.params["V"]
        cp_vol = self.params["cp_vol"]
        V_dot = self.params["V_dot"]
        T_in = self.params["T_in"]
        alpha_ma = self.params["alpha_ma"]
        A_O = self.params["A_O"]
        T_amb = self.params["T_amb"]
        beta = self.params["beta"]
        k_A = self.params["k_A"]
        E_A = self.params["E_A"]
        R = self.params["R"]
        k_B = self.params["k_B"]
        E_B = self.params["E_B"]
        x_A_in = self.params["x_A_in"]
        v = self.params["v"]
        l = self.params["l"]

        r_A = k_A * np.exp(E_A / (R * (T)))
        r_B = k_B * np.exp(E_B / (R * (T)))

        dT_dt = (
            v / l * (T_in - T)
            + 1 / cp_vol * beta * r_A
            + P / (V * cp_vol)
            - alpha_ma * A_O * (T - T_amb) / (V * cp_vol)
        )

        dx_A_dt = v / l * (x_A_in - x_A) - r_A * x_A + r_B * x_B

        dx_B_dt = -r_B * x_B + r_A * x_A

        return [dT_dt, dx_A_dt, dx_B_dt]

    def linear_dynamics(self, t, state, P):
        dx = np.array(state) - self.x_op
        du = P - self.u_op
        dxdt = self.A.dot(dx) + self.B.flatten() * du
        return dxdt.tolist()

    def simulate(self, model_type, T0, x_A0, x_B0, P, t_span, t_eval):
        """
        Simuliert entweder das nichtlineare oder das lineare Modell.
        model_type: 'nonlinear' oder 'linear'
        """
        y0 = [T0, x_A0, x_B0]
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
            raise ValueError(
                "Ungültiger Modelltyp. Verwenden Sie 'nonlinear' oder 'linear'."
            )
        return sol
