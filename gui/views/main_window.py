"""Main window: Open-loop, closed-loop, and plant parameter tabs."""

from __future__ import annotations

import tkinter as tk
from tkinter import ttk
from typing import Any, Callable, Dict, List, Optional

from gui.registry.components import list_controller_ids, list_models, list_solvers


def _scrollable_notebook_host(parent: tk.Widget) -> tuple[tk.Canvas, ttk.Notebook]:
    """
    Notebook in einem vertikal scrollbaren Bereich
    """
    canvas = tk.Canvas(parent, highlightthickness=0)
    vsb = ttk.Scrollbar(parent, orient="vertical", command=canvas.yview)
    inner = ttk.Frame(canvas)
    inner_id = canvas.create_window((0, 0), window=inner, anchor="nw")

    def _on_inner_configure(_event: tk.Event) -> None:
        canvas.configure(scrollregion=canvas.bbox("all"))

    inner.bind("<Configure>", _on_inner_configure)

    def _on_canvas_configure(event: tk.Event) -> None:
        canvas.itemconfigure(inner_id, width=max(int(event.width) - 1, 1))

    canvas.bind("<Configure>", _on_canvas_configure)
    canvas.configure(yscrollcommand=vsb.set)
    canvas.grid(row=0, column=0, sticky="nsew")
    vsb.grid(row=0, column=1, sticky="ns")
    parent.columnconfigure(0, weight=1)
    parent.rowconfigure(0, weight=1)

    def _on_mousewheel(event: tk.Event) -> None:
        canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")

    canvas.bind("<Enter>", lambda _e: canvas.bind_all("<MouseWheel>", _on_mousewheel))
    canvas.bind("<Leave>", lambda _e: canvas.unbind_all("<MouseWheel>"))

    nb = ttk.Notebook(inner)
    nb.pack(fill=tk.X, expand=False)

    return canvas, nb


def _row(parent: tk.Widget, r: int, label: str, var: tk.Variable) -> None:
    ttk.Label(parent, text=label).grid(row=r, column=0, sticky="w", padx=4, pady=2)
    ttk.Entry(parent, textvariable=var, width=22).grid(
        row=r, column=1, sticky="ew", padx=4, pady=2
    )


class MainWindow(ttk.Frame):
    """Provides UI variables; actions are connected via callbacks."""

    def __init__(self, master: tk.Tk):
        super().__init__(master)
        self.pack(fill=tk.BOTH, expand=True, padx=8, pady=8)
        master.columnconfigure(0, weight=1)
        master.rowconfigure(0, weight=1)
        self.columnconfigure(0, weight=1)
        self.rowconfigure(1, weight=1)

        self.status_var = tk.StringVar(value="Ready. Plots open in separate windows.")

        self._on_run_open: Optional[Callable[[], None]] = None
        self._on_run_closed: Optional[Callable[[], None]] = None
        self._on_save_params: Optional[Callable[[], None]] = None
        self._on_export_csv: Optional[Callable[[], None]] = None
        self._on_export_png: Optional[Callable[[], None]] = None

        bar = ttk.Frame(self)
        bar.grid(row=0, column=0, sticky="ew")
        ttk.Label(bar, text="PR Simulation - Control Center", font=("Segoe UI", 12, "bold")).pack(
            side=tk.LEFT
        )
        ttk.Button(bar, text="Export CSV", command=self._export_csv_click).pack(
            side=tk.RIGHT, padx=4
        )
        ttk.Button(bar, text="Export PNG", command=self._export_png_click).pack(side=tk.RIGHT)

        mid = ttk.Frame(self)
        mid.grid(row=1, column=0, sticky="nsew", pady=(0, 2))
        _, nb = _scrollable_notebook_host(mid)
        self._build_tab_open(nb)
        self._build_tab_closed(nb)
        self._build_tab_params(nb)

        self.progress_percent = tk.DoubleVar(value=0.0)
        self.progress_pct_text = tk.StringVar(value="0 %")
        prog = ttk.Frame(self)
        prog.grid(row=2, column=0, sticky="ew", pady=(2, 0))
        prog.columnconfigure(1, weight=1)
        ttk.Label(prog, text="Simulation progress:").grid(
            row=0, column=0, sticky="w", padx=(0, 8)
        )
        ttk.Progressbar(
            prog,
            variable=self.progress_percent,
            maximum=100.0,
            mode="determinate",
            length=320,
        ).grid(row=0, column=1, sticky="ew")
        ttk.Label(prog, textvariable=self.progress_pct_text, width=9).grid(
            row=0, column=2, padx=(8, 0)
        )

        ttk.Label(self, textvariable=self.status_var, wraplength=900).grid(
            row=3, column=0, sticky="ew", pady=(4, 0)
        )

    def _export_csv_click(self) -> None:
        if self._on_export_csv:
            self._on_export_csv()

    def _export_png_click(self) -> None:
        if self._on_export_png:
            self._on_export_png()

    def set_simulation_progress(self, fraction: float) -> None:
        """Fortschritt 0…1 für die laufende Simulation (Hauptthread)."""
        p = max(0.0, min(1.0, float(fraction)))
        self.progress_percent.set(p * 100.0)
        self.progress_pct_text.set(f"{p * 100:.1f} %")

    def set_run_open_callback(self, cb: Callable[[], None]) -> None:
        self._on_run_open = cb

    def set_run_closed_callback(self, cb: Callable[[], None]) -> None:
        self._on_run_closed = cb

    def set_save_params_callback(self, cb: Callable[[], None]) -> None:
        self._on_save_params = cb

    def set_export_callbacks(
        self,
        csv_cb: Callable[[], None],
        png_cb: Callable[[], None],
    ) -> None:
        self._on_export_csv = csv_cb
        self._on_export_png = png_cb

    # --- Open-loop tab ---
    def _build_tab_open(self, nb: ttk.Notebook) -> None:
        tab = ttk.Frame(nb, padding=8)
        nb.add(tab, text="Open-Loop")
        tab.columnconfigure(0, weight=1)

        self.ol_model = tk.StringVar(value=list_models()[0])
        self.ol_solver = tk.StringVar(value=list_solvers()[0])
        self.ol_mode = tk.StringVar(value="nonlinear")
        self.ol_P = tk.StringVar(value="1000")
        self.ol_T0 = tk.StringVar(value="323.15")
        self.ol_xA = tk.StringVar(value="0.35")
        self.ol_xB = tk.StringVar(value="0.1")
        self.ol_xAs = tk.StringVar(value="0.35")
        self.ol_dxAs = tk.StringVar(value="0.0")
        self.ol_t0 = tk.StringVar(value="0")
        self.ol_t1 = tk.StringVar(value="200")
        self.ol_dt = tk.StringVar(value="0.01")
        self.ol_rtol = tk.StringVar(value="1e-6")
        self.ol_atol = tk.StringVar(value="1e-8")
        self.ol_noise = tk.BooleanVar(value=False)
        self.ol_compare = tk.BooleanVar(value=False)

        model_frame = ttk.LabelFrame(tab, text="Model")
        model_frame.grid(row=0, column=0, sticky="ew", pady=(4, 6))
        model_frame.columnconfigure(1, weight=1)

        r = 0
        ttk.Label(model_frame, text="Model").grid(row=r, column=0, sticky="w")
        ttk.Combobox(
            model_frame,
            textvariable=self.ol_model,
            values=list_models(),
            state="readonly",
            width=30,
        ).grid(row=r, column=1, sticky="w")
        r += 1
        ttk.Label(model_frame, text="Model type").grid(row=r, column=0, sticky="w")
        ttk.Combobox(
            model_frame, textvariable=self.ol_mode, values=["nonlinear", "linear"], state="readonly", width=30
        ).grid(row=r, column=1, sticky="w")

        init_frame = ttk.LabelFrame(tab, text="Initial values")
        init_frame.grid(row=1, column=0, sticky="ew", pady=(4, 6))
        init_frame.columnconfigure(1, weight=1)

        r = 0
        _row(init_frame, r, "P (W)", self.ol_P)
        r += 1
        _row(init_frame, r, "T0 (K)", self.ol_T0)
        r += 1
        _row(init_frame, r, "x_A0", self.ol_xA)
        r += 1
        _row(init_frame, r, "x_B0", self.ol_xB)
        r += 1
        _row(init_frame, r, "x_A,s0", self.ol_xAs)
        r += 1
        _row(init_frame, r, "dx_A,s0", self.ol_dxAs)

        solver_frame = ttk.LabelFrame(tab, text="Solver")
        solver_frame.grid(row=2, column=0, sticky="ew", pady=(4, 6))
        solver_frame.columnconfigure(1, weight=1)

        r = 0
        ttk.Label(solver_frame, text="Solver").grid(row=r, column=0, sticky="w")
        ttk.Combobox(
            solver_frame, textvariable=self.ol_solver, values=list_solvers(), state="readonly", width=30
        ).grid(row=r, column=1, sticky="w")
        r += 1
        _row(solver_frame, r, "t_start [s]", self.ol_t0)
        r += 1
        _row(solver_frame, r, "t_end [s]", self.ol_t1)
        r += 1
        _row(solver_frame, r, "dt [s]", self.ol_dt)
        r += 1
        _row(solver_frame, r, "rtol (SciPy)", self.ol_rtol)
        r += 1
        _row(solver_frame, r, "atol (SciPy)", self.ol_atol)

        extras_frame = ttk.LabelFrame(tab, text="Extra options")
        extras_frame.grid(row=3, column=0, sticky="ew", pady=(4, 6))
        extras_frame.columnconfigure(1, weight=1)

        r = 0
        ttk.Checkbutton(
            extras_frame, text="Measurement noise (sensor model only)", variable=self.ol_noise
        ).grid(row=r, column=1, sticky="w")
        r += 1
        ttk.Checkbutton(
            extras_frame, text="Compare with previous run", variable=self.ol_compare
        ).grid(row=r, column=1, sticky="w")
        ttk.Button(tab, text="Start simulation", command=self._run_open_click).grid(
            row=4, column=0, sticky="w", pady=8
        )

    def _run_open_click(self) -> None:
        if self._on_run_open:
            self._on_run_open()

    # --- Closed-loop tab ---
    def _build_tab_closed(self, nb: ttk.Notebook) -> None:
        tab = ttk.Frame(nb, padding=8)
        nb.add(tab, text="Closed-Loop")
        tab.columnconfigure(0, weight=1)

        self.cl_controller = tk.StringVar(value=list_controller_ids()[0])
        # Adaptiver SciPy-Solver ist robuster für nichtlinearen Closed-Loop (RK4 kann instabil werden).
        self.cl_solver = tk.StringVar(value="SciPy RK45")
        self.cl_mode = tk.StringVar(value="nonlinear")
        self.cl_noise = tk.BooleanVar(value=False)
        self.cl_L = tk.StringVar(value="-0.1, 5, 5, 1, 0.01")
        self.cl_t0 = tk.StringVar(value="0")
        self.cl_t1 = tk.StringVar(value="400")
        self.cl_dt = tk.StringVar(value="0.01")
        self.cl_rtol = tk.StringVar(value="1e-6")
        self.cl_atol = tk.StringVar(value="1e-8")
        # Zustandsrückführung
        self.cl_sf_K = tk.StringVar(value="10, 100, 100, 50, 1")
        self.cl_sf_r = tk.StringVar(value="0.5")
        # Flatness
        self.cl_ff_b = tk.StringVar(value="1, 191.65676, 1254.94886, 19.8582392")
        self.cl_ff_y0 = tk.StringVar(value="1.5")
        self.cl_ff_y1 = tk.StringVar(value="0.5")
        self.cl_ff_T = tk.StringVar(value="300")
        self.cl_ff_K = tk.StringVar(value="10, 100, 100, 50, 1")

        controller_frame = ttk.LabelFrame(tab, text="Controller")
        controller_frame.grid(row=1, column=0, sticky="ew", pady=(4, 6))
        controller_frame.columnconfigure(1, weight=1)

        r = 0
        ttk.Label(controller_frame, text="Controller").grid(row=r, column=0, sticky="w")
        ttk.Combobox(
            controller_frame,
            textvariable=self.cl_controller,
            values=list_controller_ids(),
            state="readonly",
            width=30,
        ).grid(row=r, column=1, sticky="w")

        solver_frame = ttk.LabelFrame(tab, text="Solver")
        solver_frame.grid(row=0, column=0, sticky="ew", pady=(4, 6))
        solver_frame.columnconfigure(1, weight=1)

        r = 0
        ttk.Label(solver_frame, text="Solver").grid(row=r, column=0, sticky="w")
        ttk.Combobox(
            solver_frame, textvariable=self.cl_solver, values=list_solvers(), state="readonly", width=30
        ).grid(row=r, column=1, sticky="w")
        r += 1
        ttk.Label(solver_frame, text="Plant mode").grid(row=r, column=0, sticky="w")
        ttk.Combobox(
            solver_frame, textvariable=self.cl_mode, values=["nonlinear", "linear"], state="readonly", width=30
        ).grid(row=r, column=1, sticky="w")
        r += 1
        _row(solver_frame, r, "t_start [s]", self.cl_t0)
        r += 1
        _row(solver_frame, r, "t_end [s]", self.cl_t1)
        r += 1
        _row(solver_frame, r, "dt [s]", self.cl_dt)
        r += 1
        _row(solver_frame, r, "rtol", self.cl_rtol)
        r += 1
        _row(solver_frame, r, "atol", self.cl_atol)

        observer_frame = ttk.LabelFrame(tab, text="Observer")
        observer_frame.grid(row=2, column=0, sticky="ew", pady=(4, 6))
        observer_frame.columnconfigure(1, weight=1)

        r = 0
        _row(observer_frame, r, "L (observer, 5 values)", self.cl_L)
        r += 1
        ttk.Checkbutton(
            observer_frame, text="Measurement noise", variable=self.cl_noise
        ).grid(row=r, column=1, sticky="w")

        sf_frame = ttk.LabelFrame(tab, text="State feedback")
        sf_frame.grid(row=3, column=0, sticky="ew", pady=(4, 6))
        sf_frame.columnconfigure(1, weight=1)
        _row(sf_frame, 0, "K", self.cl_sf_K)

        vf_frame = ttk.LabelFrame(tab, text="Prefilter")
        vf_frame.grid(row=4, column=0, sticky="ew", pady=(4, 6))
        vf_frame.columnconfigure(1, weight=1)
        _row(vf_frame, 0, "r (target x_B)", self.cl_sf_r)

        flatness_frame = ttk.LabelFrame(tab, text="Flatness")
        flatness_frame.grid(row=5, column=0, sticky="ew", pady=(4, 6))
        flatness_frame.columnconfigure(1, weight=1)
        _row(flatness_frame, 0, "b", self.cl_ff_b)
        _row(flatness_frame, 1, "y0", self.cl_ff_y0)
        _row(flatness_frame, 2, "y1", self.cl_ff_y1)
        _row(flatness_frame, 3, "T (transition)", self.cl_ff_T)
        _row(flatness_frame, 4, "K", self.cl_ff_K)

        ttk.Button(tab, text="Start simulation", command=self._run_closed_click).grid(
            row=6, column=0, sticky="w", pady=8
        )

    def _run_closed_click(self) -> None:
        if self._on_run_closed:
            self._on_run_closed()

    # --- Params tab ---
    def _build_tab_params(self, nb: ttk.Notebook) -> None:
        tab = ttk.Frame(nb, padding=8)
        nb.add(tab, text="Plant parameters")
        self.param_vars: Dict[str, tk.StringVar] = {}
        keys: List[str] = [
            "V",
            "cp_vol",
            "T_in",
            "alpha_ma",
            "A_O",
            "T_amb",
            "beta",
            "k_A",
            "E_A",
            "k_B",
            "E_B",
            "R",
            "x_A_in",
            "v",
            "l",
            "T_",
            "x_A_",
            "K",
            "tau1",
            "tau2",
            "mu",
            "sigma",
        ]
        for i, k in enumerate(keys):
            self.param_vars[k] = tk.StringVar(value="")
            _row(tab, i, k, self.param_vars[k])
        ttk.Button(tab, text="Apply values (simulation)", command=self._save_params_click).grid(
            row=len(keys), column=1, sticky="w", pady=8
        )

    def _save_params_click(self) -> None:
        if self._on_save_params:
            self._on_save_params()

    def set_param_defaults(self, params: Dict[str, Any]) -> None:
        for k, var in self.param_vars.items():
            if k in params:
                var.set(str(params[k]))

    def get_param_updates(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for k, var in self.param_vars.items():
            s = var.get().strip()
            if not s:
                continue
            try:
                v = float(s)
                if v == int(v):
                    out[k] = int(v)
                else:
                    out[k] = v
            except ValueError:
                out[k] = s
        return out
