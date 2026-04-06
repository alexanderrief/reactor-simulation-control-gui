"""Tkinter-Hauptfenster."""

from __future__ import annotations

import tkinter as tk

from gui.mvc.main_presenter import MainPresenter
from gui.views.main_window import MainWindow


def main() -> None:
    root = tk.Tk()
    root.title("PR Simulation & Regelung – Steuerzentrale")
    root.minsize(1000, 1500)
    view = MainWindow(root)
    MainPresenter(view)
    root.mainloop()
