from dataclasses import dataclass
from typing import Optional

import numpy as np

MISSING_SCORE: float = -1.0


@dataclass
class Detection:
    z_3d: bool
    z_2d: bool
    z_both: bool
    box_3d: Optional[np.ndarray]
    score_3d: float
    box_2d: Optional[np.ndarray]
    score_2d: float
    projected_area_log: float = 0.0
