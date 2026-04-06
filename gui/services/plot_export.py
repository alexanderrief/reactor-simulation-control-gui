"""CSV- und PNG-Export."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
from matplotlib.figure import Figure


def export_csv(
    path: str | Path,
    t: np.ndarray,
    data: np.ndarray,
    header: str = "t",
) -> None:
    """Speichert t und data (Zeilen = Zeit, Spalten = Zustände oder eine Reihe)."""
    path = Path(path)
    t = np.asarray(t).flatten()
    d = np.asarray(data)
    if d.ndim == 1:
        mat = np.column_stack([t, d])
        hdr = f"{header}_col0"
    else:
        mat = np.column_stack([t, d.T])
        hdr = header
    np.savetxt(path, mat, delimiter=",", header=hdr, comments="")


def export_figure_png(fig: Figure, path: str | Path, dpi: int = 120) -> None:
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
