import sympy as sp
import numpy as np
from scipy.signal import ss2tf

def compute_linear_matrices(params):
    
    T, xA, xB, P = sp.symbols('T xA xB P')
    V, cp_vol, T_in, alpha_ma, A_O, T_amb, beta, \
    k_A, E_A, R, k_B, E_B, x_A_in, v, l = sp.symbols(
        'V cp_vol T_in alpha_ma A_O T_amb beta k_A E_A R k_B E_B x_A_in v l'
    )

    # Arrhenius-Raten
    rA = k_A * sp.exp(E_A/(R*T))
    rB = k_B * sp.exp(E_B/(R*T))

    # Nichtlineare Gleichungen
    f1 = v/l*(T_in - T) \
         + beta/cp_vol * rA \
         + P/(V*cp_vol) \
         - alpha_ma*A_O*(T - T_amb)/(V*cp_vol)

    f2 = v/l*(x_A_in - xA) \
         - rA*xA \
         + rB*xB

    f3 = -rB*xB \
         + rA*xA

    f = sp.Matrix([f1, f2, f3])
    state = sp.Matrix([T, xA, xB])
    u = sp.Matrix([P])

    A_sym = sp.simplify(f.jacobian(state))
    B_sym = sp.simplify(f.jacobian(u))

    T0  = params['T_']
    xA0 = params['x_A_']
   
    rA0 = params['k_A'] * np.exp(params['E_A']/(params['R']*T0))
    rB0 = params['k_B'] * np.exp(params['E_B']/(params['R']*T0))
    xB0 = (rA0/rB0) * xA0
   
    P0 = (
        params['V'] * params['cp_vol'] * (params['v'] / params['l']) * (T0 - params['T_in'])
        - params['V'] * params['beta'] * rA0
        + params['alpha_ma'] * params['A_O'] * (T0 - params['T_amb'])
    )
    
    subs = {
        V:        params['V'],
        cp_vol:   params['cp_vol'],
        T_in:     params['T_in'],
        alpha_ma: params['alpha_ma'],
        A_O:      params['A_O'],
        T_amb:    params['T_amb'],
        beta:     params['beta'],
        k_A:      params['k_A'],
        E_A:      params['E_A'],
        R:        params['R'],
        k_B:      params['k_B'],
        E_B:      params['E_B'],
        x_A_in:   params['x_A_in'],
        v:        params['v'],
        l:        params['l'],
        T:        T0,
        xA:       xA0,
        xB:       xB0,
        P:        P0,
    }

    A_num = np.array(A_sym.subs(subs).evalf(), dtype=float)
    B_num = np.array(B_sym.subs(subs).evalf(), dtype=float)
    
    x_op = np.array([T0, xA0, xB0])
    u_op = P0
    
    return A_num, B_num, x_op, u_op
