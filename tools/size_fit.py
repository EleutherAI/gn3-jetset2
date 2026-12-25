import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
_PARAMS = {256: 3188113, 384: 6758545, 512: 11738001, 1024: 45746065}
_SEED_SD = 0.00034  # Seed standard deviation of total loss, equal to the 0.048% paired gap between cl384mu_s11 and cl384mu_s12 divided by sqrt(2).
C_LOW, C_TOP = 1.4154e17, 5.46e17
_C_RATIO = 3.86
# Pairs of (GFLOP per jet, parameter count) for five model shapes from configs/suite_plan.json.
_SHAPES = {"4x384": (1.562, 6_758_545), "4x512": (2.726, 11_738_001), "4x1024": (10.891, 45_746_065),
           "6x192": (0.610, 2_672_785), "10x144": (0.5761, 2_473_297)}
_TRAIN_JETS = 9_859_015_723  # Total jets across JetSet2's 198 training files, with file 197 included.
_ACCEPTED = 0.4914  # Fraction of JetSet2 training jets kept by flavor resampling.
_A_CD = 0.10  # Carpe Datum's training-FLOP scaling exponent (arXiv 2611.31311, section 4.3).


def _final_loss(runs: Path, run: str) -> float:
    return float(json.loads((runs / run / "summary.json").read_text())["final_val"]["loss"])


def _vertex(points: list[tuple[int, float]]) -> float:
    c = np.polyfit(np.log([p for p, _ in points]), [loss for _, loss in points], 2)
    return math.exp(-c[1] / (2 * c[0])) if c[0] > 0 else float("nan")


def _exponent(low: list[tuple[int, float]], top: list[tuple[int, float]]) -> float:
    return math.log(_vertex(top) / _vertex(low)) / math.log(_C_RATIO)


def _moved(points: list[tuple[int, float]], rel: list[float]) -> list[tuple[int, float]]:
    return [(p, loss * (1 + r)) for (p, loss), r in zip(points, rel)]


def _fit(runs: Path) -> dict:
    low = [(_PARAMS[w], _final_loss(runs, r)) for w, r in ((256, "cl256mu_s11"), (384, "cl384mu_s11"), (512, "rc512mu4"))]
    # Estimate width-1024 loss under spectral muP by reducing w1024mu's loss by the 0.26% gain from a short width-1024 comparison.
    w1024_sp = _final_loss(runs, "w1024mu") * (1 - 0.0026)
    top = [(_PARAMS[384], _final_loss(runs, "w384mu")), (_PARAMS[512], _final_loss(runs, "w512mu")), (_PARAMS[1024], w1024_sp)]
    n_low, n_top = _vertex(low), _vertex(top)
    signs = list(itertools.product([-1, 1], repeat=3))
    lows = [_moved(low, [_SEED_SD * x for x in s]) for s in signs]
    tops = [_moved(top, [_SEED_SD * x for x in s]) for s in signs]
    corners = [_exponent(lo, tp) for lo in lows for tp in tops]
    n_low_corners = [_vertex(lo) for lo in lows]
    n_top_corners = [_vertex(tp) for tp in tops]
    rng = np.random.default_rng(0)
    draws = np.array(
        [_exponent(_moved(low, list(e[:3])), _moved(top, list(e[3:]))) for e in rng.normal(0, _SEED_SD, (20000, 6))]
    )
    measured_top = top[:2] + [(_PARAMS[1024], _final_loss(runs, "w1024mu"))]
    return {
        "n_star_low": n_low,
        "n_star_top": n_top,
        "a": _exponent(low, top),
        "a_with_measured_completep_w1024": _exponent(low, measured_top),
        "n_star_low_corners_min_max": [min(n_low_corners), max(n_low_corners)],
        "n_star_top_corners_min_max": [min(n_top_corners), max(n_top_corners)],
        "a_corners_min_max": [min(corners), max(corners)],
        "a_gaussian_median": float(np.median(draws)),
        "a_gaussian_16_84": [float(x) for x in np.percentile(draws, [16, 84])],
        "a_gaussian_2p5_97p5": [float(x) for x in np.percentile(draws, [2.5, 97.5])],
    }


def _sig3(x: float, unit: str) -> str:
    return f"{x:.3g}{unit}"


def _tables(e: dict) -> None:
    n_top = e["n_star_top"]
    a_lo, a_hi = (round(a, 2) for a in e["a_gaussian_16_84"])  # Round to two decimals (0.28 and 0.75) to match the values printed in the report.
    flops_per_param = sum(g * 1e9 / p for g, p in _SHAPES.values()) / len(_SHAPES)
    one_pass = _TRAIN_JETS * _ACCEPTED
    print(f"a = {e['a']:.3f}; 68% range {a_lo:.2f} to {a_hi:.2f}; {flops_per_param:.1f} FLOPs per parameter per jet")
    print(f"\nTable 1. Compute-optimal parameters, {n_top / 1e6:.2f}M x k^a")
    print(f"| Compute | Exp. 0.5 | Exp. {a_lo:.2f} to {a_hi:.2f} | Exp. {_A_CD:.2f} |")
    for k in (1, 10, 100, 1000):
        n = {a: n_top * k**a for a in (0.5, a_lo, a_hi, _A_CD)}
        band = "-" if k == 1 else f"{_sig3(n[a_lo] / 1e6, 'M')} to {_sig3(n[a_hi] / 1e6, 'M')}"
        print(f"| {C_TOP * k:.3g} FLOPs ({k}x) | {_sig3(n[0.5] / 1e6, 'M')} | {band} | {_sig3(n[_A_CD] / 1e6, 'M')} |")
    print(f"\nTable 2. Compute-optimal training jets for one pass, C / ({flops_per_param:.1f} N)")
    print(f"| Compute | Exp. 0.5 | Exp. {a_hi:.2f} to {a_lo:.2f} | Exp. {_A_CD:.2f} |")
    for k in (1, 10, 100, 1000):
        d = {a: k * C_TOP / (flops_per_param * n_top * k**a) for a in (0.5, a_lo, a_hi, _A_CD)}
        band = "-" if k == 1 else f"{_sig3(d[a_hi] / 1e9, 'B')} to {_sig3(d[a_lo] / 1e9, 'B')}"
        print(f"| {C_TOP * k:.3g} FLOPs ({k}x) | {_sig3(d[0.5] / 1e9, 'B')} | {band} | {_sig3(d[_A_CD] / 1e9, 'B')} |")
    jets_1x = C_TOP / (flops_per_param * n_top)
    print(f"\nOne pass of resampled JetSet2: {one_pass / 1e9:.2f}B jets")
    for a in (0.5, _A_CD):
        print(f"a = {a:.2f}: one pass covers budgets up to {(one_pass / jets_1x) ** (1 / (1 - a)):.0f}x C_top")
    for a in (0.5, _A_CD):
        jets = 1000 * C_TOP / (flops_per_param * n_top * 1000**a)
        print(f"a = {a:.2f}: 1000x C_top needs {jets / one_pass:.2f} passes")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(ROOT / "results/runs"), help="folder of run folders that hold summary.json")
    ap.add_argument("--out", default=str(ROOT / "results/size_fit.json"))
    a = ap.parse_args()
    e = _fit(Path(a.runs))
    Path(a.out).write_text(json.dumps(e, indent=1) + "\n")
    _tables(e)


if __name__ == "__main__":
    main()
