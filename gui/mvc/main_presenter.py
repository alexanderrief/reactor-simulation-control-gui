"""Verbindet MainWindow mit SimulationService (MVC)."""

from __future__ import annotations

import threading
import math
from tkinter import filedialog, messagebox
from typing import Any, Callable, Dict

import numpy as np

from gui.mvc.state import AppState
from gui.registry.components import CONTROLLER_FLATNESS, CONTROLLER_STATE_FEEDBACK
from gui.services.plot_export import export_figure_png
from gui.services.plot_windows import get_last_figure, show_closed_loop_figure, show_open_loop_figure
from gui.services.simulation_service import SimulationService, default_streckenparameter
from gui.views.main_window import MainWindow


def _parse_float_list(s: str) -> np.ndarray:
    parts = [p.strip() for p in s.replace(";", ",").split(",") if p.strip()]
    return np.array([float(p) for p in parts], dtype=float)


def _n_points_from_dt(t0: float, t1: float, dt: float) -> int:
    if dt <= 0.0:
        raise ValueError("dt must be > 0.")
    if t1 <= t0:
        raise ValueError("t_end must be greater than t_start.")
    return max(2, int(math.floor((t1 - t0) / dt)) + 1)


class MainPresenter:
    def __init__(self, view: MainWindow):
        self.view = view
        self.state = AppState(streckenparameter=default_streckenparameter())
        self.service = SimulationService(self.state.streckenparameter)
        self._last_kind: str = "open"
        self._root = view.winfo_toplevel()

        view.set_param_defaults(self.state.streckenparameter)
        view.set_run_open_callback(self._run_open_loop)
        view.set_run_closed_callback(self._run_closed_loop)
        view.set_save_params_callback(self._save_params)
        view.set_export_callbacks(self._export_csv, self._export_png)

    def _begin_simulation_work(self) -> None:
        self.view.set_simulation_progress(0.0)
        self.view.status_var.set("Simulation running ...")

    def _thread_progress_cb(self) -> Callable[[float], None]:
        def cb(p: float) -> None:
            self._root.after(0, lambda v=p: self.view.set_simulation_progress(v))

        return cb

    def _save_params(self) -> None:
        updates = self.view.get_param_updates()
        self.state.streckenparameter.update(updates)
        self.service.update_streckenparameter(self.state.streckenparameter)
        messagebox.showinfo("Parameters", "Plant parameters applied.", parent=self._root)
        self.view.status_var.set("Plant parameters applied.")

    def _run_open_loop(self) -> None:
        progress_cb = self._thread_progress_cb()

        def work() -> None:
            self._root.after(0, self._begin_simulation_work)
            try:
                v = self.view
                prev = self.state.last_open if v.ol_compare.get() else None
                model = v.ol_model.get()
                solver = v.ol_solver.get()
                mt = v.ol_mode.get()
                P = float(v.ol_P.get())
                T0 = float(v.ol_T0.get())
                xA = float(v.ol_xA.get())
                xB = float(v.ol_xB.get())
                xAs = float(v.ol_xAs.get())
                dxAs = float(v.ol_dxAs.get())
                t0 = float(v.ol_t0.get())
                t1 = float(v.ol_t1.get())
                dt = float(v.ol_dt.get())
                n_points = _n_points_from_dt(t0, t1, dt)
                rtol = float(v.ol_rtol.get())
                atol = float(v.ol_atol.get())
                noise = v.ol_noise.get()

                res = self.service.run_open_loop(
                    model,
                    solver,
                    mt,
                    P,
                    (t0, t1),
                    n_points,
                    rtol=rtol,
                    atol=atol,
                    T0=T0,
                    x_A0=xA,
                    x_B0=xB,
                    x_A_s0=xAs,
                    dx_A_s0=dxAs,
                    with_noise=noise,
                    progress_callback=progress_cb,
                )
                self._root.after(
                    0,
                    lambda res=res, prev=prev: self._finish_open(res, prev),
                )
            except Exception as e:
                self._root.after(
                    0,
                    lambda e=e: self._simulation_error("Open-loop", e),
                )

        threading.Thread(target=work, daemon=True).start()

    def _simulation_error(self, title: str, e: Exception) -> None:
        messagebox.showerror(title, str(e), parent=self._root)
        self.view.set_simulation_progress(0.0)
        self.view.status_var.set("Ready. Plots open in separate windows.")

    def _finish_open(self, res: Any, prev: Any) -> None:
        self.state.last_open = res
        self.state.last_open_label = "Open-Loop"
        self._last_kind = "open"
        show_open_loop_figure(res, title="Open-Loop", compare=prev)
        self.view.status_var.set("Open-loop completed. Plot window opened.")

    def _run_closed_loop(self) -> None:
        progress_cb = self._thread_progress_cb()

        def work() -> None:
            self._root.after(0, self._begin_simulation_work)
            try:
                v = self.view
                prev = self.state.last_closed
                cid = v.cl_controller.get()
                solver = v.cl_solver.get()
                mode = v.cl_mode.get()
                noise = v.cl_noise.get()
                L = _parse_float_list(v.cl_L.get())
                if L.size != 5:
                    raise ValueError("L must contain exactly 5 values.")
                t0 = float(v.cl_t0.get())
                t1 = float(v.cl_t1.get())
                dt = float(v.cl_dt.get())
                n_points = _n_points_from_dt(t0, t1, dt)
                rtol = float(v.cl_rtol.get())
                atol = float(v.cl_atol.get())
                use_xop = True

                spec: Dict[str, Any] = {}
                if cid == CONTROLLER_STATE_FEEDBACK:
                    spec["K"] = _parse_float_list(v.cl_sf_K.get())
                    if spec["K"].size != 5:
                        raise ValueError("K must contain 5 values.")
                    spec["r"] = float(v.cl_sf_r.get())
                elif cid == CONTROLLER_FLATNESS:
                    spec["K"] = _parse_float_list(v.cl_ff_K.get())
                    if spec["K"].size != 5:
                        raise ValueError("K must contain 5 values.")
                    spec["b"] = _parse_float_list(v.cl_ff_b.get())
                    if spec["b"].size != 4:
                        raise ValueError("b must contain 4 coefficients.")
                    spec["y0"] = float(v.cl_ff_y0.get())
                    spec["y1"] = float(v.cl_ff_y1.get())
                    spec["T_ff"] = float(v.cl_ff_T.get())
                else:
                    raise ValueError(f"Unknown controller: {cid}")

                x0 = None
                if not use_xop:
                    x0 = np.zeros(5)

                res = self.service.run_closed_loop(
                    cid,
                    spec,
                    L.reshape(-1, 1),
                    solver,
                    mode,
                    noise,
                    (t0, t1),
                    n_points,
                    rtol=rtol,
                    atol=atol,
                    x0=x0,
                    xhat0=None,
                    progress_callback=progress_cb,
                )
                self._root.after(
                    0,
                    lambda res=res, prev=prev: self._finish_closed(res, prev),
                )
            except Exception as e:
                self._root.after(
                    0,
                    lambda e=e: self._simulation_error("Closed-loop", e),
                )

        threading.Thread(target=work, daemon=True).start()

    def _finish_closed(self, res: Any, prev: Any) -> None:
        self.state.last_closed = res
        self._last_kind = "closed"
        show_closed_loop_figure(res, title="Closed-Loop", compare=prev)
        self.view.status_var.set("Closed-loop completed. Plot window opened.")

    def _export_csv(self) -> None:
        if self._last_kind == "open" and self.state.last_open is not None:
            res = self.state.last_open
            path = filedialog.asksaveasfilename(
                parent=self._root,
                defaultextension=".csv",
                filetypes=[("CSV", "*.csv")],
            )
            if not path:
                return
            t = np.asarray(res.t)
            x = np.asarray(res.x)
            np.savetxt(path, np.vstack([t, x]).T, delimiter=",", header="t,x...", comments="")
            messagebox.showinfo("Export", path, parent=self._root)
        elif self._last_kind == "closed" and self.state.last_closed is not None:
            res = self.state.last_closed
            path = filedialog.asksaveasfilename(
                parent=self._root,
                defaultextension=".csv",
                filetypes=[("CSV", "*.csv")],
            )
            if not path:
                return
            t = np.asarray(res.t)
            x = np.asarray(res.x)
            xh = res.x_hat
            u = res.u
            if xh is not None and u is not None:
                block = np.vstack([t, x, xh, u])
            else:
                block = np.vstack([t, x])
            np.savetxt(path, block.T, delimiter=",", comments="")
            messagebox.showinfo("Export", path, parent=self._root)
        else:
            messagebox.showwarning("Export", "No simulation result available.", parent=self._root)

    def _export_png(self) -> None:
        path = filedialog.asksaveasfilename(
            parent=self._root,
            defaultextension=".png",
            filetypes=[("PNG", "*.png")],
        )
        if not path:
            return
        fig = get_last_figure()
        if fig is None:
            messagebox.showwarning("Export", "No plot window available.", parent=self._root)
            return
        export_figure_png(fig, path)
        messagebox.showinfo("Export", path, parent=self._root)
