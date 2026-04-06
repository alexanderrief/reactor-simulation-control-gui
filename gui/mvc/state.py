"""Anwendungszustand (letzte Läufe für Vergleich)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional

from libs.simulation.result import SimulationResult


@dataclass
class AppState:
    streckenparameter: Dict[str, Any] = field(default_factory=dict)
    last_open: Optional[SimulationResult] = None
    last_open_label: str = ""
    last_closed: Optional[SimulationResult] = None
    last_closed_label: str = ""
