import numpy as np
import control as ct
from scipy.integrate import solve_ivp
from libs.linearization import compute_linear_matrices, compute_linear_matrices
from scipy.signal import place_poles
from scipy.signal import ss2tf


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
        V = self.params['V']
        cp_vol = self.params['cp_vol']
        V_dot = self.params['V_dot']
        T_in = self.params['T_in']
        alpha_ma = self.params['alpha_ma']
        A_O = self.params['A_O']
        T_amb = self.params['T_amb']
        beta = self.params['beta']
        k_A = self.params['k_A']
        E_A = self.params['E_A']
        R = self.params['R']
        k_B = self.params['k_B']
        E_B = self.params['E_B']
        x_A_in = self.params['x_A_in']
        v = self.params['v']
        l = self.params['l']
        
        # Arrhenius-Gleichungen
        r_A = k_A * np.exp(E_A / (R * (T)))
        r_B = k_B * np.exp(E_B / (R * (T)))
        
        # Zustandsgleichungen
        dT_dt = v/l * (T_in - T) + 1/cp_vol * beta * r_A  + P/(V * cp_vol) - alpha_ma * A_O * (T - T_amb) / (V * cp_vol)
        
        dx_A_dt = v/l * (x_A_in - x_A) -  r_A * x_A +   r_B * x_B
        
        dx_B_dt = -r_B * x_B +  r_A * x_A # -v/l * x_B
        
        return [dT_dt, dx_A_dt, dx_B_dt]

    def linear_dynamics(self, t, state, P):
        dx = np.array(state) - self.x_op
        du = P - self.u_op
        dxdt = self.A.dot(dx) + self.B.flatten()*du
        return dxdt.tolist()


    def simulate(self, model_type, T0, x_A0, x_B0, P, t_span, t_eval):
        """
        Simuliert entweder das nichtlineare oder das lineare Modell.
        model_type: 'nonlinear' oder 'linear'
        T0: Anfangstemperatur
        x_A0: Anfangskonzentration von A
        x_B0: Anfangskonzentration von B
        P: Heizleistung
        t_span: Simulationszeitraum (Start, Ende)
        t_eval: Zeitpunkte zur Auswertung
        """
        y0 = [T0, x_A0, x_B0]
        if model_type == 'nonlinear':
            sol = solve_ivp(self.nonlinear_dynamics, t_span, y0, args=(P,), t_eval=t_eval, method='RK45')
        elif model_type == 'linear':
            sol = solve_ivp(self.linear_dynamics, t_span, y0, args=(P,), t_eval=t_eval, method='RK45')
        else:
            raise ValueError("Ungültiger Modelltyp. Verwenden Sie 'nonlinear' oder 'linear'.")
        return sol

class SensorReactorModel:
    def __init__(self, params):
        self.params = params
        """
        params: Dictionary mit den Reaktorparametern.
        """
        
        self.V = self.params['V']
        self.cp_vol = self.params['cp_vol']
        self.V_dot = self.params['V_dot']
        self.T_in = self.params['T_in']
        self.alpha_ma = self.params['alpha_ma']
        self.A_O = self.params['A_O']
        self.T_amb = self.params['T_amb']
        self.beta = self.params['beta']
        self.k_A = self.params['k_A']
        self.E_A = self.params['E_A']
        self.R = self.params['R']
        self.k_B = self.params['k_B']
        self.E_B = self.params['E_B']
        self.x_A_in = self.params['x_A_in']
        self.v = self.params['v']
        self.l = self.params['l']
        self.K = self.params['K']
        self.tau1 = self.params['tau1']
        self.tau2 = self.params['tau2']
        self.mu = self.params['mu']
        self.sigma = self.params['sigma']

        self.A, self.B, self.x_op, self.u_op = compute_linear_matrices(params)
        n = self.A.shape[0] 

        # Erstelle A_aug und B_aug mit zwei zusätzlichen Zuständen
        A_aug = np.zeros((n+2, n+2))
        A_aug[:n, :n] = self.A

        A_aug[n, n+1] = 1.0

        inv_tau = 1.0/(self.tau1 * self.tau2)
        A_aug[n+1, n]   = -inv_tau
        A_aug[n+1, n+1] = -(self.tau1 + self.tau2) * inv_tau

        A_aug[n+1, 1] += inv_tau

        B_aug = np.vstack([
            self.B,       
            [0.0],         
            [0.0]          
        ])

        C_aug = np.zeros((1, n+2))
        C_aug[0, n] = 1.0

        self.A_aug = A_aug
        self.B_aug = B_aug
        self.C_aug = C_aug

        
        x_op = self.x_op 

        xA_op     = x_op[1]                    
        z1_op     = self.K * xA_op            
        z2_op     = 0.0    # Ableitung RL 0                  

        self.x_op_aug = np.hstack([x_op, z1_op, z2_op])
    
    def nonlinear_dynamics(self, t, state, P):
        T, x_A, x_B, xAs, dxAs_dt = state
        # Arrhenius-Gleichungen
        r_A = self.k_A * np.exp(self.E_A / (self.R * (T)))
        r_B = self.k_B * np.exp(self.E_B / (self.R * (T)))
        
        # Zustandsgleichungen
        dT_dt = self.v/self.l * (self.T_in - T) + 1/self.cp_vol * self.beta * r_A  + P/(self.V * self.cp_vol) - self.alpha_ma * self.A_O * (T - self.T_amb) / (self.V * self.cp_vol)
        
        dxA_dt = self.v/self.l * (self.x_A_in - x_A) -  r_A * x_A +   r_B * x_B
        
        dxB_dt = -r_B * x_B +  r_A * x_A 

        ddxAs_ddt = (-1/(self.tau1*self.tau2)) * xAs - ((self.tau1 + self.tau2)/(self.tau1*self.tau2)) * dxAs_dt + (1/(self.tau1*self.tau2)) * x_A
       
        return [dT_dt, dxA_dt, dxB_dt, dxAs_dt, ddxAs_ddt]
        

    def linear_dynamics(self, t, state, P):
        dx = np.array(state) - self.x_op_aug
        du = P - self.u_op
        dxdt = self.A_aug.dot(dx) + self.B_aug.flatten()*du
        return dxdt.tolist()


    def simulate(self, model_type, T0, x_A0, x_B0, x_A_s0, dx_A_s0, P,
                 t_span, t_eval, with_noise=False):
        
        y0 = [T0, x_A0, x_B0, x_A_s0, dx_A_s0]
        if model_type == 'nonlinear':
            sol = solve_ivp(self.nonlinear_dynamics, t_span, y0,
                            args=(P,), t_eval=t_eval, method='RK45')
        elif model_type == 'linear':
            sol = solve_ivp(self.linear_dynamics, t_span, y0,
                            args=(P,), t_eval=t_eval, method='RK45')
        else:
            raise ValueError("model_type must be 'nonlinear' or 'linear'")

        
        x_hist = sol.y.T    
        t_hist = sol.t

        if with_noise:
            noise = np.random.normal(self.mu,
                                     self.sigma,
                                     size=len(t_hist))
            x_hist[:,3] += noise
        return t_hist, x_hist
    
    def check_observability(self):
        n = self.A_aug.shape[0]
        O = np.vstack([
            self.C_aug @ np.linalg.matrix_power(self.A_aug, i)
            for i in range(n)
        ])
        rank_O = np.linalg.matrix_rank(O)
        is_obs = (rank_O == n)

        return O, rank_O, is_obs

    def eigenvalues(self):
        return np.linalg.eigvals(self.A_aug)

class observer:
    def __init__(
                self,
                params,
                L=None,
                desired_poles=None
            ):
        """
        params: Dictionary mit den Reaktorparametern.
        L: Beobachter-Verstärkung als (n×1)-Array oder None.
        desired_poles: Liste der gewünschten Pole für den Beobachter oder None.
        """
        self.params = params
        self.V = self.params['V']
        self.cp_vol = self.params['cp_vol']
        self.V_dot = self.params['V_dot']
        self.T_in = self.params['T_in']
        self.alpha_ma = self.params['alpha_ma']
        self.A_O = self.params['A_O']
        self.T_amb = self.params['T_amb']
        self.beta = self.params['beta']
        self.k_A = self.params['k_A']
        self.E_A = self.params['E_A']
        self.R = self.params['R']
        self.k_B = self.params['k_B']
        self.E_B = self.params['E_B']
        self.x_A_in = self.params['x_A_in']
        self.v = self.params['v']
        self.l = self.params['l']
        self.K = self.params['K']
        self.tau1 = self.params['tau1']
        self.tau2 = self.params['tau2']
        self.mu = self.params['mu']
        self.sigma = self.params['sigma']

        self.A, self.B, x_op, self.u_op = compute_linear_matrices(params)
        n = self.A.shape[0] 

        [num1, den1] = ss2tf(self.A, self.B, np.array([[0, 0, 1]]), np.array([[0]]))
        
        if False:
            print("Zähler:", num1)
            print("Nenner:", den1)
            print("A: ", self.A)
            print("B: ", self.B)

        A_aug = np.zeros((n+2, n+2))
        A_aug[:n, :n] = self.A
        A_aug[n, n+1] = 1.0
        inv_tau = 1.0/(self.tau1 * self.tau2)
        A_aug[n+1, n]   = -inv_tau
        A_aug[n+1, n+1] = -(self.tau1 + self.tau2) * inv_tau
        A_aug[n+1, 1] += inv_tau

        B_aug = np.vstack([
            self.B,        
            [0.0],        
            [0.0]  
        ])

        C_aug = np.zeros((1, n+2))
        C_aug[0, n] = 1.0

        self.A_aug = A_aug
        self.B_aug = B_aug
        self.C_aug = C_aug

        C_flatness= np.array([[0, 0, 1, 0, 0]])
        D_flatness = np.array([[0]])
        num2, den2 = ss2tf(A_aug, B_aug, C_flatness, D_flatness)

        if False:
            print("Zähler:", num2)
            print("Nenner:", den2)
        
        self.x_op = x_op.reshape((-1,1)) 
        xA_op = x_op[1]                                 
        z1_op = xA_op
        z2_op = 0.0
        x_op_aug = np.vstack([self.x_op, [[z1_op]], [[z2_op]]])  
        self.x_op_aug  = x_op_aug
        self.u_op      = self.u_op.reshape((1,1))

        if L is not None:
            self.L = np.array(L).reshape((-1,1))
        elif desired_poles is not None:
            self.L = self.compute_gain(A_aug, C_aug, desired_poles).reshape((-1,1))
        else:
            raise ValueError("Either L or desired_poles must be provided to compute observer gain")

    @staticmethod
    def compute_gain(A_aug, C_aug, desired_poles):
        """
        Berechnet den Beobachter-Gain L per Pole-Placement
        """
        L_T = ct.place_acker(A_aug.T, C_aug.T, desired_poles)
        L = L_T.T
        #placement = place_poles(A_aug.T, C_aug.T, desired_poles, method = 'YT')
        #return placement.gain_matrix.T
        return L
    
    def nonlinear_dynamics(self, t, state, P):
        T, x_A, x_B, xAs, dxAs_dt = state
        
        r_A = self.k_A * np.exp(self.E_A / (self.R * (T)))
        r_B = self.k_B * np.exp(self.E_B / (self.R * (T)))
        
        dT_dt = self.v/self.l * (self.T_in - T) + 1/self.cp_vol * self.beta * r_A  + P/(self.V * self.cp_vol) - self.alpha_ma * self.A_O * (T - self.T_amb) / (self.V * self.cp_vol)
        
        dxA_dt = self.v/self.l * (self.x_A_in - x_A) -  r_A * x_A +   r_B * x_B
        
        dxB_dt = -r_B * x_B +  r_A * x_A 

        ddxAs_ddt = (-1/(self.tau1*self.tau2)) * xAs - ((self.tau1 + self.tau2)/(self.tau1*self.tau2)) * dxAs_dt + (1/(self.tau1*self.tau2)) * x_A
       
        return [dT_dt, dxA_dt, dxB_dt, dxAs_dt, ddxAs_ddt]
        

    def linear_dynamics(self, t, state, P):
        x_vec = np.array(state).reshape((-1,1))      
        delta_x = x_vec - self.x_op_aug             
        du = P - self.u_op                         
        dxdt = self.A_aug @ delta_x + self.B_aug * du
        return dxdt.flatten().tolist()


    def ode_observer(self, t, z, P, noise, mode):
        x     = np.array(z[:5]).reshape((-1,1))      
        x_hat = np.array(z[5:10]).reshape((-1,1))    

        # Plant-Dynamik
        if mode == "nonlinear":
            dx = np.array(self.nonlinear_dynamics(t, x.flatten(), P)).reshape((-1,1))
        elif mode == "linear":
            dx = np.array(self.linear_dynamics(t, x.flatten(), P)).reshape((-1,1))
        else:
            raise ValueError("mode must be 'nonlinear' or 'linear'")
        y_meas = float(x[3])
        if noise:
            y_meas += np.random.normal(self.mu, self.sigma)
       
        y_op     = float(self.C_aug @ self.x_op_aug)
        y_tilde  = y_meas - y_op

        delta_u   = P - self.u_op                  
        delta_xhat = x_hat - self.x_op_aug         
        d_xhat    = (
            self.A_aug @ delta_xhat
            + self.B_aug * delta_u
            + self.L @ (y_tilde - self.C_aug @ delta_xhat)
        )                                           

        deriv = np.vstack([dx, d_xhat]).flatten()
        return deriv.tolist()

    def simulate(self,
                 x0,
                 xhat0,
                 P,
                 t_span,
                 t_eval,
                 mode,
                 noise=False,
                 method="rk45"):
            """
            method:
            - "rk45":        adaptive RK45 via solve_ivp
            - "rk4":         explizite RK4 mit fester Schrittweite)
            """
          
            z0 = np.concatenate([x0.flatten(), xhat0.flatten()])

            if method.lower() == "rk45":
                sol = solve_ivp(
                    fun=lambda t,z: self.ode_observer(t, z, P, noise, mode),
                    t_span=t_span, y0=z0, t_eval=t_eval,
                    rtol=1e-6, atol=1e-8
                )
                Z     = sol.y
                t_out = sol.t

            elif method.lower() == "rk4":
                f = lambda t, z: np.array(self.ode_observer(t, z, P, noise, mode))
                Z = rk4_fixed_step(f, z0, t_eval)
                Z = np.array(Z) 
                t_out = t_eval

            else:
                raise ValueError("Methode muss 'rk45' oder 'rk4' sein.")

            if noise == True:
                Z[3, :] += np.random.normal(self.mu, self.sigma, size=Z[3, :].shape)
            x     = Z[:5, :]       
            x_hat = Z[5:10, :]   

            return t_out, x, x_hat

    def simulate_with_controller(self,
                             x0,
                             xhat0,
                             controller,
                             t_eval,
                             mode="nonlinear",
                             noise=False,
                             method="rk45"):
        """
        Simuliere Strecke + Beobachter mit Rückführung u = controller(x_hat, t)

        x0:     Initialzustand des Systems 
        xhat0:  Initialzustand des Beobachters
        controller: Objekt mit .control_law(x_hat, t) -> u 
        t_eval: Zeitraster
        mode:   "nonlinear" oder "linear"
        noise:  Messrauschen auf xAs
        method: "rk45" oder "rk4" (fester Schritt)

        Returns:
        t_out: Zeitvektor
        x:     Systemverlauf
        x_hat: Beobachterverlauf
        u_log: Steuerverlauf
        """
        
         # Startzustand: [x0; xhat0]
        x0     = np.asarray(x0, dtype=float).flatten()
        xhat0  = np.asarray(xhat0, dtype=float).flatten()
        z0     = np.concatenate([x0, xhat0])

        f_obs = lambda t, z: self.ode_observer(
            t, z,
            P=controller.control_law(z[5:].reshape((-1, 1)), t),
            noise=noise,
            mode=mode
        )

        if method.lower() == "rk45":
            sol = solve_ivp(
                fun=f_obs,
                t_span=(t_eval[0], t_eval[-1]),
                y0=z0,
                t_eval=t_eval,
                rtol=1e-6,
                atol=1e-8
            )
            Z = sol.y
            t_out = sol.t

        elif method.lower() == "rk4":

            Z = rk4_fixed_step(f_obs, z0, t_eval)
            t_out = t_eval

        else:
            raise ValueError(f"Unknown method: {method}")
        if noise == True:
                Z[3, :] += np.random.normal(self.mu, self.sigma, size=Z[3, :].shape)
        x     = Z[:5, :]  
        x_hat = Z[5:, :] 

        u_log = np.array([
            controller.control_law(x_hat[:, i].reshape((-1, 1)), t)
            for i, t in enumerate(t_out)
        ]).flatten()

       
        return t_out, x, x_hat, u_log



    def print_info(self):
            print("L =")
            print(self.L)


def rk4_fixed_step(f, z0, t_eval):
    z0 = np.asarray(z0)
    N = len(t_eval)
    h = t_eval[1] - t_eval[0]
    d = len(z0)
    Z = np.zeros((N, d))
    Z[0] = z0

    for i in range(N - 1):
        t = t_eval[i]
        z = np.asarray(Z[i])
        k1 = np.asarray(f(t, z), dtype=float)
        k2 = np.asarray(f(t + h / 2, z + h / 2 * k1), dtype=float)
        k3 = np.asarray(f(t + h / 2, z + h / 2 * k2), dtype=float)
        k4 = np.asarray(f(t + h,     z + h * k3),    dtype=float)
        Z[i + 1] = z + (h / 6) * (k1 + 2 * k2 + 2 * k3 + k4)
    return Z.T

