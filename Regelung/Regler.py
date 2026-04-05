# --- Hauptprogramm ---
if __name__ == "__main__":
    import sys
    import os
    import numpy as np
    import matplotlib.pyplot as plt

    sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

    from libs.controller import StateFeedbackController
    from libs.model import observer
    from libs.parameter import params

    L = np.array([-0.1, 5, 5, 1, 0.01]).reshape(-1, 1)
    obs = observer(params, L=L)

    A = obs.A_aug
    B = obs.B_aug
    C = obs.C_aug
    x_op = obs.x_op_aug
    u_op = obs.u_op

    x0 = x_op
    x0_hat = np.zeros_like(x_op)

    K = np.array([10, 100, 100, 50, 1])
    r = 0.5  # Sollwert für x_B
    controller = StateFeedbackController(
        A, B, np.array([[0, 0, 1, 0, 0]]), x_op, u_op, r, K=K
    )
    controller.print_info()

    t_span = (0, 400)
    t_eval = np.arange(t_span[0], t_span[1], 0.01)

    mode = "nonlinear"
    t, x_log, xhat_log, u_log = obs.simulate_with_controller(
        x0=x0,
        xhat0=x0_hat,
        controller=controller,
        t_eval=t_eval,
        mode=mode,
        noise=True,
        method="rk4",
    )

    fig, axes = plt.subplots(2, 2, figsize=(10, 8), sharex=True)
    ax1, ax2, ax3, ax4 = axes.flatten()
    step = 100

    colors = [
        ("#00ff55", "#004e1a90"),
        ("#00f2ff", "#0084ff"),
        ("#a200ffeb", "#C60000"),
        ("#f2fa00", "#f88900"),
    ]

    plant_color, obs_color = colors[0]
    ax1.plot(t[::step], x_log[0, ::step], color=plant_color, linestyle="-", linewidth=2)
    ax1.plot(t[::step], xhat_log[0, ::step], color=obs_color, linestyle="--", linewidth=2)
    ax1.set_ylabel(r"$T$ in K", labelpad=6)
    ax1.set_ylim(320, 440)
    ax1.grid(which="both", linestyle=":", linewidth=0.5)

    plant_color, obs_color = colors[1]
    ax2.plot(t[::step], x_log[1, ::step], color=plant_color, linestyle="-", linewidth=2)
    ax2.plot(t[::step], xhat_log[1, ::step], color=obs_color, linestyle="--", linewidth=2)
    ax2.set_ylabel(r"$x_A$ in mol/m$^3$", labelpad=6)
    ax2.set_ylim(0, 0.8)
    ax2.grid(which="both", linestyle=":", linewidth=0.5)

    plant_color, obs_color = colors[2]
    ax3.plot(t[::step], x_log[2, ::step], color=plant_color, linestyle="-", linewidth=2)
    ax3.plot(t[::step], xhat_log[2, ::step], color=obs_color, linestyle="--", linewidth=2)
    ax3.set_ylabel(r"$x_B$ in mol/m$^3$", labelpad=6)
    ax3.set_ylim(0, 1.5)
    ax3.set_xlabel(r"Zeit $t$ in s", labelpad=6)
    ax3.grid(which="both", linestyle=":", linewidth=0.5)

    plant_color, obs_color = colors[3]
    ax4.plot(t[::step], u_log[::step], color=obs_color, linestyle="-", linewidth=2)
    ax4.set_ylabel(r"$P$ in Watt", labelpad=6)
    ax4.set_xlabel(r"Zeit $t$ in s", labelpad=6)
    ax4.grid(which="both", linestyle=":", linewidth=0.5)
    plt.tight_layout()
    plt.subplots_adjust(top=0.93)
    plt.show()
