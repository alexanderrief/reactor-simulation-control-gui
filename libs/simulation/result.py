"""Simulation output container."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import numpy as np


@dataclass
class SimulationResult:
    """Standard result for open- and closed-loop runs."""

    t: np.ndarray
    x: np.ndarray
    meta: Dict[str, Any] = field(default_factory=dict)
    x_hat: Optional[np.ndarray] = None
    u: Optional[np.ndarray] = None
