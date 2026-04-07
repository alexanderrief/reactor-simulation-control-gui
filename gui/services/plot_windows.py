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
    p_value = float(res.meta.get("P", 0.0))

    series = [
        (r"$T$", x[0]),
        (r"$x_A$", x[1]),
        (r"$x_B$", x[2]),
    ]
    if x.shape[0] >= 4:
        series.append((r"$x_{A,s}$", x[3]))
    if x.shape[0] >= 5:
        # Show control power instead of sensor derivative to reduce confusion.
        series.append((r"$P$", np.full_like(t, p_value, dtype=float)))
    n = len(series)

    fig = plt.figure(figsize=(8, 2.2 * max(n, 1)), num=title)
    _store(fig)
    axs = fig.subplots(n, 1, sharex=True, squeeze=False)
    handle_current = None
    handle_compare = None
    for i in range(n):
        ax = axs[i, 0]
        ylabel, y_values = series[i]
        line_current = ax.plot(t, y_values, color="C0")[0]
        if handle_current is None:
            handle_current = line_current
        if compare is not None:
            tc = np.asarray(compare.t)
            xc = np.asarray(compare.x)
            if i < 4 and i < xc.shape[0]:
                line_compare = ax.plot(tc, xc[i], "--", color="C1")[0]
                if handle_compare is None:
                    handle_compare = line_compare
            elif i == 4 and xc.shape[0] >= 5:
                p_comp = float(compare.meta.get("P", p_value))
                line_compare = ax.plot(
                    tc, np.full_like(tc, p_comp, dtype=float), "--", color="C1"
                )[0]
                if handle_compare is None:
                    handle_compare = line_compare
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.3)
        if i == 0:
            ax.set_title(title)
    axs[-1, 0].set_xlabel(r"$t$ (s)")
    if handle_current is not None:
        handles = [handle_current]
        labels = ["current"]
        if handle_compare is not None:
            handles.append(handle_compare)
            labels.append("comparison")
        fig.legend(handles, labels, loc="upper right", bbox_to_anchor=(0.98, 0.92))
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

    line_true = ax1.plot(t, x[0], color="C0")[0]
    line_obs = ax1.plot(t, xh[0], "--", color="C1")[0]
    if compare is not None and compare.x_hat is not None:
        tc = np.asarray(compare.t)
        ax1.plot(tc, compare.x[0], ":", color="C2", alpha=0.8)
        ax1.plot(tc, compare.x_hat[0], ":", color="C3", alpha=0.8)
    ax1.set_ylabel(r"$T$")
    ax1.grid(True, alpha=0.3)
    ax1.set_title(title)

    ax2.plot(t, x[1], color="C0")
    ax2.plot(t, xh[1], "--", color="C1")
    ax2.set_ylabel(r"$x_A$")
    ax2.grid(True, alpha=0.3)

    ax3.plot(t, x[2], color="C0")
    ax3.plot(t, xh[2], "--", color="C1")
    ax3.set_ylabel(r"$x_B$")
    ax3.grid(True, alpha=0.3)

    line_u = ax4.plot(t, u, color="darkgreen")[0]
    ax4.set_ylabel(r"$P$")
    ax4.set_xlabel(r"$t$ (s)")
    ax4.grid(True, alpha=0.3)

    fig.legend(
        [line_true, line_obs, line_u],
        ["true trajectory", "observer estimate", "control power P"],
        loc="upper right",
        bbox_to_anchor=(0.98, 0.94),
    )

    fig.tight_layout()
    plt.show(block=False)
    return fig
