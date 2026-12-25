from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml


@dataclass(frozen=True)
class ResampleConfig:
    clip: float
    flavour_mean_weight: tuple[float, ...]
    jet_class_weights: tuple[float, ...]
    origin_class_weights: tuple[float, ...]

    @classmethod
    def load(cls, path: str | Path) -> "ResampleConfig":
        d = yaml.safe_load(Path(path).read_text())
        return cls(float(d["clip"]), tuple(d["flavour_mean_weight"]), tuple(d["jet_class_weights"]), tuple(d["origin_class_weights"]))


def acceptance(weight: np.ndarray, flavour: np.ndarray, clip: float, flavour_mean_weight: tuple[float, ...]) -> np.ndarray:
    # JetSet2's weight balances class counts as well as kinematics. Divide by each flavor's mean weight so resampling adjusts only kinematics, as in GN3.
    w_kin = np.asarray(weight, np.float64) / np.asarray(flavour_mean_weight, np.float64)[np.asarray(flavour, np.int64)]
    return np.minimum(1.0, w_kin / clip)


def accept(weight: np.ndarray, flavour: np.ndarray, cfg: ResampleConfig, seed: int) -> np.ndarray:
    p = acceptance(weight, flavour, cfg.clip, cfg.flavour_mean_weight)
    return np.random.default_rng([seed, 0x5E5A]).random(len(p)) < p


def class_weights(fractions: np.ndarray) -> list[float]:
    inv = 1.0 / np.asarray(fractions, np.float64)
    return [round(float(x), 4) for x in inv / inv.min()]
