"""Matplotlib in tkinter."""

from __future__ import annotations

import tkinter as tk
from tkinter import ttk
from typing import Optional

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from libs.simulation.result import SimulationResult


class PlottingPanel(ttk.Frame):
    def __init__(self, master: tk.Widget, **kwargs):
        super().__init__(master, **kwargs)
        self.fig = Figure(figsize=(8, 5.5), dpi=100)
        self.canvas = FigureCanvasTkAgg(self.fig, master=self)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    def clear(self) -> None:
        self.fig.clear()
        self.canvas.draw_idle()

    def show_open_loop(
        self,
        res: SimulationResult,
        title: str = "",
        compare: Optional[SimulationResult] = None,
    ) -> None:
        self.fig.clear()
        t = np.asarray(res.t)
        x = np.asarray(res.x)
        n = x.shape[0]
        names = [r"$T$", r"$x_A$", r"$x_B$", r"$x_{A,s}$", r"$\dot x_{A,s}$"]
        axs = self.fig.subplots(n, 1, sharex=True, squeeze=False)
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
            if i == 0:
                ax.set_title(title or "Open-Loop")
            ax.legend(loc="upper right", fontsize=7)
        axs[-1, 0].set_xlabel(r"$t$ (s)")
        self.fig.tight_layout()
        self.canvas.draw_idle()

    def show_closed_loop(
        self,
        res: SimulationResult,
        title: str = "",
        compare: Optional[SimulationResult] = None,
    ) -> None:
        self.fig.clear()
        t = np.asarray(res.t)
        x = np.asarray(res.x)
        xh = res.x_hat
        u = res.u
        if xh is None or u is None:
            return

        ax1, ax2, ax3, ax4 = self.fig.subplots(4, 1, sharex=True)

        ax1.plot(t, x[0], label=r"$T$")
        ax1.plot(t, xh[0], "--", label=r"$\hat T$")
        if compare is not None and compare.x_hat is not None:
            tc = np.asarray(compare.t)
            ax1.plot(tc, compare.x[0], ":", color="C2", alpha=0.8)
            ax1.plot(tc, compare.x_hat[0], ":", color="C3", alpha=0.8)
        ax1.set_ylabel(r"$T$")
        ax1.grid(True, alpha=0.3)
        ax1.legend(loc="upper right", fontsize=8)
        ax1.set_title(title or "Closed-Loop")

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

        self.fig.tight_layout()
        self.canvas.draw_idle()
