from dataclasses import dataclass
from typing import Callable

import numpy as np


@dataclass(frozen=True)
class EffectDefinition:
    name: str
    category: str
    apply: Callable[[np.ndarray], np.ndarray]
