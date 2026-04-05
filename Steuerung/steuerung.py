if __name__ == "__main__":
    import sys
    import os
    import numpy as np
    import matplotlib.pyplot as plt

    sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
   

    from libs.controller import FlatnessFeedbackController
    from libs.model import observer
    from libs.feedforward import create_flatness_function
    from libs.parameter import params



    L = np.array([5, 5, 5, 1, 0.01]).reshape(-1, 1)
    obs = observer(params, L = L)
    A = obs.A_aug
    B = obs.B_aug
    C = obs.C_aug
    D = np.zeros((C.shape[0], B.shape[1]))

    x_op = obs.x_op_aug
    u_op = obs.u_op

    print("Arbeitspunkt x_op:", x_op)
    print("Arbeitspunkt u_op:", u_op)
    # Startwerte
    x0 = x_op
    # Observer
    x0_hat = np.zeros_like(x_op)
 
    K = np.array([10, 100, 100, 50, 1 ])

    T = 300
    y0 = 1.5
    y1 = 0.5
    r = x_op[2]

    # Nenner der TF
    b = [1.00000000e+00, 1.91656760e+02, 1.25494886e+03, 1.98582392e+01]

    u_ff = create_flatness_function(b, y0, y1, T)
    controller = FlatnessFeedbackController(A, B, np.array([[0, 0, 1, 0, 0]]), x_op, u_op, u_ff, K = K)

    controller.print_info()

    t_span = (0, 400)
    t_eval = np.arange(t_span[0], t_span[1], 0.01)
    mode = 'nonlinear'
    t, x_log, xhat_log, u_log = obs.simulate_with_controller(
        x0=x0,
        xhat0=x0_hat,
        controller=controller,
        t_eval=t_eval,
        mode=mode,
        noise=True,
        method='rk4'
    )

fig, (ax0, ax1, ax2) = plt.subplots(1, 3, figsize=(12, 4), sharex=True)
step = 10

temp_plant, temp_obs = "#00ff55", "#004e1a90"    
xa_plant, xa_obs     = "#00f2ff", "#0084ff"      
xb_plant, xb_obs     = "#a200ffeb", "#C60000"    

# Plot 1: Temperatur
ax0.plot(t[::step], x_log[0, ::step], color=temp_plant, linestyle='-', linewidth=2, label=r'$T$')
ax0.plot(t[::step], xhat_log[0, ::step], color=temp_obs, linestyle='--', linewidth=2, label=r'$\hat{T}$')
ax0.set_ylabel(r'$T$ in K', labelpad=6)
ax0.set_ylim(320, 450)
ax0.set_xlim(0, 400)
ax0.grid(which='both', linestyle=':', linewidth=0.5)

# Plot 2: Konzentration x_A
ax1.plot(t[::step], x_log[1, ::step], color=xa_plant, linestyle='-', linewidth=2, label=r'$x_A$')
ax1.plot(t[::step], xhat_log[1, ::step], color=xa_obs, linestyle='--', linewidth=2, label=r'$\hat{x}_A$')
ax1.set_ylabel(r'$x_A$ in mol/m$^3$', labelpad=6)
ax1.set_ylim(0.0, 0.6)
ax1.set_xlim(0, 400)
ax1.grid(which='both', linestyle=':', linewidth=0.5)
# Plot 3: Konzentration x_B
ax2.plot(t[::step], x_log[2, ::step], color=xb_plant, linestyle='-', linewidth=2, label=r'$x_B$')
ax2.plot(t[::step], xhat_log[2, ::step], color=xb_obs, linestyle='--', linewidth=2, label=r'$\hat{x}_B$')
ax2.set_ylabel(r'$x_B$ in mol/m$^3$', labelpad=6)
ax2.set_xlabel(r'Zeit $t$ in s', labelpad=6)
ax2.set_ylim(0, 1.6)
ax2.set_xlim(0, 400)
ax2.grid(which='both', linestyle=':', linewidth=0.5)

plt.tight_layout()
plt.subplots_adjust(top=0.9)
plt.show()


