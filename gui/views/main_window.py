"""Hauptfenster: Tabs Open-Loop, Closed-Loop, Streckenparameter."""

from __future__ import annotations

import tkinter as tk
from tkinter import ttk
from typing import Any, Callable, Dict, List, Optional

from gui.registry.components import list_controller_ids, list_models, list_solvers


def _scrollable_notebook_host(parent: tk.Widget) -> tuple[tk.Canvas, ttk.Notebook]:
    """
    Notebook in einem vertikal scrollbaren Bereich: keine künstliche Leerfläche unter
    den Formularen; bei kleinem Fenster bleibt die Fortschrittszeile unten sichtbar.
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
    """Stellt UI-Variablen bereit; Aktionen über Callbacks."""

    def __init__(self, master: tk.Tk):
        super().__init__(master)
        self.pack(fill=tk.BOTH, expand=True, padx=8, pady=8)
        master.columnconfigure(0, weight=1)
        master.rowconfigure(0, weight=1)
        self.columnconfigure(0, weight=1)
        self.rowconfigure(1, weight=1)

        self.status_var = tk.StringVar(value="Bereit. Plots erscheinen in separaten Fenstern.")

        self._on_run_open: Optional[Callable[[], None]] = None
        self._on_run_closed: Optional[Callable[[], None]] = None
        self._on_save_params: Optional[Callable[[], None]] = None
        self._on_export_csv: Optional[Callable[[], None]] = None
        self._on_export_png: Optional[Callable[[], None]] = None

        bar = ttk.Frame(self)
        bar.grid(row=0, column=0, sticky="ew")
        ttk.Label(bar, text="PR Simulation – Steuerzentrale", font=("Segoe UI", 12, "bold")).pack(
            side=tk.LEFT
        )
        ttk.Button(bar, text="CSV exportieren", command=self._export_csv_click).pack(
            side=tk.RIGHT, padx=4
        )
        ttk.Button(bar, text="Plot als PNG", command=self._export_png_click).pack(side=tk.RIGHT)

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
        ttk.Label(prog, text="Fortschritt (Simulation):").grid(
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
        tab.columnconfigure(1, weight=1)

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
        self.ol_n = tk.StringVar(value="400")
        self.ol_rtol = tk.StringVar(value="1e-6")
        self.ol_atol = tk.StringVar(value="1e-8")
        self.ol_noise = tk.BooleanVar(value=False)
        self.ol_compare = tk.BooleanVar(value=False)

        r = 0
        ttk.Label(tab, text="Modell").grid(row=r, column=0, sticky="w")
        ttk.Combobox(
            tab, textvariable=self.ol_model, values=list_models(), state="readonly", width=30
        ).grid(row=r, column=1, sticky="w")
        r += 1
        ttk.Label(tab, text="Solver").grid(row=r, column=0, sticky="w")
        ttk.Combobox(
            tab, textvariable=self.ol_solver, values=list_solvers(), state="readonly", width=30
        ).grid(row=r, column=1, sticky="w")
        r += 1
        ttk.Label(tab, text="Modelltyp").grid(row=r, column=0, sticky="w")
        ttk.Combobox(
            tab, textvariable=self.ol_mode, values=["nonlinear", "linear"], state="readonly"
        ).grid(row=r, column=1, sticky="w")
        r += 1
        _row(tab, r, "P (W)", self.ol_P)
        r += 1
        _row(tab, r, "T0 (K)", self.ol_T0)
        r += 1
        _row(tab, r, "x_A0", self.ol_xA)
        r += 1
        _row(tab, r, "x_B0", self.ol_xB)
        r += 1
        _row(tab, r, "x_A,s0 (nur Sensor)", self.ol_xAs)
        r += 1
        _row(tab, r, "dx_A,s0 (nur Sensor)", self.ol_dxAs)
        r += 1
        _row(tab, r, "t_start", self.ol_t0)
        r += 1
        _row(tab, r, "t_ende", self.ol_t1)
        r += 1
        _row(tab, r, "Anzahl Zeitschritte", self.ol_n)
        r += 1
        _row(tab, r, "rtol (SciPy)", self.ol_rtol)
        r += 1
        _row(tab, r, "atol (SciPy)", self.ol_atol)
        r += 1
        ttk.Checkbutton(tab, text="Messrauschen (nur Sensormodell)", variable=self.ol_noise).grid(
            row=r, column=1, sticky="w"
        )
        r += 1
        ttk.Checkbutton(
            tab, text="Vergleich mit vorherigem Lauf einblenden", variable=self.ol_compare
        ).grid(row=r, column=1, sticky="w")
        r += 1
        ttk.Button(tab, text="Simulation starten", command=self._run_open_click).grid(
            row=r, column=1, sticky="w", pady=8
        )

    def _run_open_click(self) -> None:
        if self._on_run_open:
            self._on_run_open()

    # --- Closed-loop tab ---
    def _build_tab_closed(self, nb: ttk.Notebook) -> None:
        tab = ttk.Frame(nb, padding=8)
        nb.add(tab, text="Closed-Loop")
        tab.columnconfigure(1, weight=1)

        self.cl_controller = tk.StringVar(value=list_controller_ids()[0])
        # Adaptiver SciPy-Solver ist robuster für nichtlinearen Closed-Loop (RK4 kann instabil werden).
        self.cl_solver = tk.StringVar(value="SciPy RK45")
        self.cl_mode = tk.StringVar(value="nonlinear")
        self.cl_noise = tk.BooleanVar(value=False)
        self.cl_L = tk.StringVar(value="-0.1, 5, 5, 1, 0.01")
        self.cl_t0 = tk.StringVar(value="0")
        self.cl_t1 = tk.StringVar(value="400")
        self.cl_n = tk.StringVar(value="4000")
        self.cl_rtol = tk.StringVar(value="1e-6")
        self.cl_atol = tk.StringVar(value="1e-8")
        self.cl_use_xop = tk.BooleanVar(value=True)

        # Zustandsrückführung
        self.cl_sf_K = tk.StringVar(value="10, 100, 100, 50, 1")
        self.cl_sf_r = tk.StringVar(value="0.5")
        # Flatness
        self.cl_ff_b = tk.StringVar(value="1, 191.65676, 1254.94886, 19.8582392")
        self.cl_ff_y0 = tk.StringVar(value="1.5")
        self.cl_ff_y1 = tk.StringVar(value="0.5")
        self.cl_ff_T = tk.StringVar(value="300")
        self.cl_ff_K = tk.StringVar(value="10, 100, 100, 50, 1")

        r = 0
        ttk.Label(tab, text="Controller").grid(row=r, column=0, sticky="w")
        ttk.Combobox(
            tab,
            textvariable=self.cl_controller,
            values=list_controller_ids(),
            state="readonly",
            width=32,
        ).grid(row=r, column=1, sticky="w")
        r += 1
        ttk.Label(tab, text="Solver").grid(row=r, column=0, sticky="w")
        ttk.Combobox(
            tab, textvariable=self.cl_solver, values=list_solvers(), state="readonly", width=32
        ).grid(row=r, column=1, sticky="w")
        r += 1
        ttk.Label(tab, text="Streckenmodus").grid(row=r, column=0, sticky="w")
        ttk.Combobox(
            tab, textvariable=self.cl_mode, values=["nonlinear", "linear"], state="readonly"
        ).grid(row=r, column=1, sticky="w")
        r += 1
        ttk.Checkbutton(tab, text="Messrauschen", variable=self.cl_noise).grid(
            row=r, column=1, sticky="w"
        )
        r += 1
        _row(tab, r, "L (Beobachter, 5 Werte)", self.cl_L)
        r += 1
        _row(tab, r, "t_start", self.cl_t0)
        r += 1
        _row(tab, r, "t_ende", self.cl_t1)
        r += 1
        _row(tab, r, "Anzahl Zeitschritte", self.cl_n)
        r += 1
        _row(tab, r, "rtol", self.cl_rtol)
        r += 1
        _row(tab, r, "atol", self.cl_atol)
        r += 1
        ttk.Checkbutton(
            tab, text="Anfang = Arbeitspunkt x_op", variable=self.cl_use_xop
        ).grid(row=r, column=1, sticky="w")
        r += 1

        sep = ttk.Separator(tab, orient=tk.HORIZONTAL)
        sep.grid(row=r, column=0, columnspan=2, sticky="ew", pady=8)
        r += 1
        ttk.Label(tab, text="Zustandsrückführung: K (5), r", font=("Segoe UI", 9, "bold")).grid(
            row=r, column=0, columnspan=2, sticky="w"
        )
        r += 1
        _row(tab, r, "K", self.cl_sf_K)
        r += 1
        _row(tab, r, "r (Soll x_B)", self.cl_sf_r)
        r += 1

        ttk.Label(tab, text="Flatness: b (4), y0, y1, T, K (5)", font=("Segoe UI", 9, "bold")).grid(
            row=r, column=0, columnspan=2, sticky="w", pady=(8, 0)
        )
        r += 1
        _row(tab, r, "b", self.cl_ff_b)
        r += 1
        _row(tab, r, "y0", self.cl_ff_y0)
        r += 1
        _row(tab, r, "y1", self.cl_ff_y1)
        r += 1
        _row(tab, r, "T (Übergang)", self.cl_ff_T)
        r += 1
        _row(tab, r, "K", self.cl_ff_K)
        r += 1

        ttk.Button(tab, text="Simulation starten", command=self._run_closed_click).grid(
            row=r, column=1, sticky="w", pady=8
        )

    def _run_closed_click(self) -> None:
        if self._on_run_closed:
            self._on_run_closed()

    # --- Params tab ---
    def _build_tab_params(self, nb: ttk.Notebook) -> None:
        tab = ttk.Frame(nb, padding=8)
        nb.add(tab, text="Streckenparameter")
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
        ttk.Button(tab, text="Werte übernehmen (Simulation)", command=self._save_params_click).grid(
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
