"""
Matplotlib-Figuren in eigenen Fenstern (nicht im Tk-Hauptfenster).

``plt.show(block=False)`` erlaubt weiteres Bedienen der Steuerzentrale.
"""

from __future__ import annotations

from typing import Optional

import matplotlib

matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from libs.simulation.result import SimulationResult

_last_figure: Optional[Figure] = None


def get_last_figure() -> Optional[Figure]:
    """Letzte gezeichnete Figure (für PNG-Export)."""
    return _last_figure


def _store(fig: Figure) -> Figure:
    global _last_figure
    _last_figure = fig
    return fig


def show_open_loop_figure(
    res: SimulationResult,
    *,
    title: str = "Open-Loop",
    compare: Optional[SimulationResult] = None,
) -> Figure:
    t = np.asarray(res.t)
    x = np.asarray(res.x)
    n = x.shape[0]
    names = [r"$T$", r"$x_A$", r"$x_B$", r"$x_{A,s}$", r"$\dot x_{A,s}$"]

    fig = plt.figure(figsize=(8, 2.2 * max(n, 1)), num=title)
    _store(fig)
    axs = fig.subplots(n, 1, sharex=True, squeeze=False)
    for i in range(n):
        ax = axs[i, 0]
        ax.plot(t, x[i], label="aktuell", color="C0")
        if compare is not None:
            tc = np.asarray(compare.t)
            xc = np.asarray(compare.x)
            if i < xc.shape[0] and i < x.shape[0]:
                ax.plot(tc, xc[i], "--", label="Vergleich", color="C1")
        ax.set_ylabel(names[i] if i < len(names) else f"x{i}")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", fontsize=7)
        if i == 0:
            ax.set_title(title)
    axs[-1, 0].set_xlabel(r"$t$ (s)")
    fig.tight_layout()
    plt.show(block=False)
    return fig


def show_closed_loop_figure(
    res: SimulationResult,
    *,
    title: str = "Closed-Loop",
    compare: Optional[SimulationResult] = None,
) -> Figure:
    t = np.asarray(res.t)
    x = np.asarray(res.x)
    xh = res.x_hat
    u = res.u
    if xh is None or u is None:
        raise ValueError("Closed-Loop-Ergebnis ohne x_hat oder u")

    fig = plt.figure(figsize=(8, 9), num=title)
    _store(fig)
    ax1, ax2, ax3, ax4 = fig.subplots(4, 1, sharex=True)

    ax1.plot(t, x[0], label=r"$T$")
    ax1.plot(t, xh[0], "--", label=r"$\hat T$")
    if compare is not None and compare.x_hat is not None:
        tc = np.asarray(compare.t)
        ax1.plot(tc, compare.x[0], ":", color="C2", alpha=0.8)
        ax1.plot(tc, compare.x_hat[0], ":", color="C3", alpha=0.8)
    ax1.set_ylabel(r"$T$")
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="upper right", fontsize=8)
    ax1.set_title(title)

    ax2.plot(t, x[1], label=r"$x_A$")
    ax2.plot(t, xh[1], "--", label=r"$\hat x_A$")
    ax2.set_ylabel(r"$x_A$")
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="upper right", fontsize=8)

    ax3.plot(t, x[2], label=r"$x_B$")
    ax3.plot(t, xh[2], "--", label=r"$\hat x_B$")
    ax3.set_ylabel(r"$x_B$")
    ax3.grid(True, alpha=0.3)
    ax3.legend(loc="upper right", fontsize=8)

    ax4.plot(t, u, color="darkgreen", label=r"$P$")
    ax4.set_ylabel(r"$P$")
    ax4.set_xlabel(r"$t$ (s)")
    ax4.grid(True, alpha=0.3)

    fig.tight_layout()
    plt.show(block=False)
    return fig
