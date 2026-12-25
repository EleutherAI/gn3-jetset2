import argparse
import json
import math
from pathlib import Path
from typing import NamedTuple

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.text import Text

from tools.size_fit import C_LOW, C_TOP

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "figures"

# Light-jet and c-jet counts among top-quark pair (ttbar) jets with pT from 20 to 250 GeV in the resampled validation split.
N_LIGHT = 107_157
N_C = 24_266

ARMS = ["GN3 with Muon", "Ours 6 × 192", "Ours 8 × 168", "Ours 10 × 144"]
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]  # Keep one consistent color per training arm across all figures.
MAGENTA = "#ee7fac"
GRAY = "#7a7a7a"
TEXT_WIDTH = 6.5  # Report text width in inches so figures render at scale 1 without rescaling.
TEXT = "#191919"
TEXT2 = "#666666"


class Row(NamedTuple):
    light77: float
    c77: float
    light70: float
    c70: float


def _row(run: str, weights: str) -> Row:
    for r in json.loads((ROOT / "results/rejections.json").read_text()):
        if r["run"] == run and r["weights"] == weights:
            return Row(r["light@77"], r["c@77"], r["light@70"], r["c@70"])
    raise KeyError(f"{run} ({weights}) not in results/rejections.json")


def _ratio_95(rej_arm: float, rej_ref: float, n_bkg: int) -> tuple[float, float, float]:
    # Assume independent Poisson passing counts, which overstates the ratio noise because the arms share validation jets.
    n_arm, n_ref = n_bkg / rej_arm, n_bkg / rej_ref
    r = rej_arm / rej_ref
    se = math.sqrt(1 / n_arm + 1 / n_ref)
    return r, r * math.exp(-1.96 * se), r * math.exp(1.96 * se)


def _style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 7,
            "figure.titlesize": 8,
            "axes.titlesize": 7.5,
            "axes.labelsize": 7.5,
            "legend.fontsize": 7,
            "xtick.labelsize": 6.5,
            "ytick.labelsize": 6.5,
            "axes.edgecolor": TEXT2,
            "axes.labelcolor": TEXT,
            "axes.linewidth": 0.6,
            "xtick.color": TEXT2,
            "ytick.color": TEXT2,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "xtick.minor.width": 0.4,
            "ytick.minor.width": 0.4,
            "xtick.major.size": 2.5,
            "ytick.major.size": 2.5,
            "text.color": TEXT,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "hatch.linewidth": 0.8,
            "pdf.fonttype": 42,
            "savefig.dpi": 300,
        }
    )


def _save(fig: Figure, stem: str) -> None:
    clashes = _text_clashes(fig, dpi=600)
    if clashes:
        raise RuntimeError(f"{stem}: text touches other elements: {clashes}")
    fig.savefig(OUT / f"{stem}.pdf")
    fig.savefig(OUT / f"{stem}.png", dpi=300)
    w, h = fig.get_size_inches()
    print(f"{stem}: {w:.2f} x {h:.2f} in, PDF and 300 dpi PNG; 600 dpi text check passed")
    plt.close(fig)


def _text_clashes(fig: Figure, dpi: int) -> list[str]:
    fig.set_dpi(dpi)
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    pad = dpi / 72 * 0.5  # Add 0.5 pt of clearance around each text bounding box.
    hidden = set()  # Exclude tick labels outside the visible axis range because matplotlib does not render them.
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            lo, hi = sorted(axis.get_view_interval())
            for tick in axis.get_major_ticks() + axis.get_minor_ticks():
                if not lo - 1e-9 * abs(hi - lo) <= tick.get_loc() <= hi + 1e-9 * abs(hi - lo):
                    hidden.update({id(tick.label1), id(tick.label2)})
    texts = [t for t in fig.findobj(Text) if t.get_visible() and t.get_text().strip() and id(t) not in hidden]
    boxes = [(t.get_text().replace("\n", " "), t.get_window_extent(r).expanded(1, 1).padded(pad)) for t in texts]
    obstacles: list[tuple[str, np.ndarray]] = []
    bars: list = []

    def dense(xy: np.ndarray, step: float = 2.0) -> np.ndarray:
        pts = [xy[:1]]
        for a, b in zip(xy[:-1], xy[1:]):
            n = max(1, int(np.hypot(*(b - a)) / step))
            pts.append(a + (b - a) * np.linspace(0, 1, n + 1)[1:, None])
        return np.concatenate(pts)

    for ax in fig.axes:
        for line in ax.lines + ax.get_xgridlines() + ax.get_ygridlines():
            if not line.get_visible():
                continue
            xy = line.get_transform().transform(np.asarray(line.get_xydata(), dtype=float))
            xy = xy[np.isfinite(xy).all(axis=1)]
            if len(xy) == 0:
                continue
            if line.get_linestyle() not in ("None", "", " "):
                obstacles.append((f"line {line.get_label()}", dense(xy)))
            if line.get_marker() not in ("None", None, "", " "):
                half = line.get_markersize() / 2 * dpi / 72
                for x, y in xy:
                    if line.get_marker() == "_":  # Error-bar caps draw only a horizontal line segment, without vertical height.
                        shape = np.array([[x - half, y], [x + half, y]])
                    else:
                        shape = np.array([[x - half, y - half], [x + half, y - half], [x + half, y + half], [x - half, y + half], [x - half, y - half]])
                    obstacles.append(("marker", dense(shape)))
        for coll in ax.collections:
            if isinstance(coll, LineCollection):
                for seg in coll.get_segments():
                    obstacles.append(("error bar", dense(coll.get_transform().transform(np.asarray(seg)))))
        for patch in ax.patches:
            if isinstance(patch, Rectangle) and patch.get_visible():
                bars.append(patch.get_window_extent(r))
        for name, spine in ax.spines.items():
            if spine.get_visible():
                bb = spine.get_window_extent(r)
                obstacles.append((f"{name} axis", dense(np.array([[bb.x0, bb.y0], [bb.x1, bb.y1]]))))
    out = []
    for i, (label, bb) in enumerate(boxes):
        for name, pts in obstacles:
            inside = (pts[:, 0] >= bb.x0) & (pts[:, 0] <= bb.x1) & (pts[:, 1] >= bb.y0) & (pts[:, 1] <= bb.y1)
            if inside.any():
                out.append(f"'{label}' touches {name}")
                break
        if any(bb.overlaps(bar) for bar in bars):
            out.append(f"'{label}' touches a bar")
        for label2, bb2 in boxes[i + 1:]:
            if bb.overlaps(bb2):
                out.append(f"'{label}' touches '{label2}'")
    return out


def rejection_figure() -> None:
    ref = _row("w512lion", "final")
    arms = [
        _row("w512mu", "final"),
        _row("w6x192mu", "ema999"),
        _row("w8x168mu", "ema999"),
        _row("w10x144mu", "ema999"),
    ]
    print("GN3 published (final weights):", ref)
    print("passing background jets: light@77", round(N_LIGHT / ref.light77), " c@77", round(N_C / ref.c77))

    fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH, 2.9), layout="constrained")
    panels = [("(a) Light-Jet Rejection", "light77", N_LIGHT), ("(b) c-Jet Rejection", "c77", N_C)]
    for ax, (title, key, n_bkg) in zip(axes, panels):
        for i, (label, row) in enumerate(zip(ARMS, arms)):
            r, lo, hi = _ratio_95(getattr(row, key), getattr(ref, key), n_bkg)
            print(f"{key} {label:14s} ratio {r:.3f}  95% [{lo:.3f}, {hi:.3f}]  passing {n_bkg / getattr(row, key):.0f}")
            ax.bar(i, r, width=0.72, color=COLORS[i], edgecolor="white", linewidth=1, zorder=2)
            ax.errorbar(i, r, yerr=[[r - lo], [hi - r]], fmt="none", ecolor=TEXT, elinewidth=0.8, capsize=2.5,
                        capthick=0.8, zorder=3)
            ax.annotate(f"{r:.2f}×", (i, hi), xytext=(0, 2.5), textcoords="offset points", ha="center", va="bottom",
                        fontsize=7, color=TEXT)
        ax.axhline(1.0, color=TEXT2, linestyle=(0, (3, 2)), linewidth=0.8, zorder=1)
        ax.set_xticks(range(len(ARMS)), [a.replace(" ", "\n", 1) for a in ARMS])
        ax.tick_params(axis="x", length=0)
        ax.set_xlim(-0.6, 3.6)
        ax.set_ylim(0, 2.45)
        ax.set_title(title, loc="left", color=TEXT)
    axes[0].set_ylabel("Rejection Relative to GN3 Published\n(Higher Is Better)")
    # Place the reference-line legend in the title row so it does not overlap the bars or the dashed line.
    axes[1].legend([Line2D([0], [0], color=TEXT2, linestyle=(0, (3, 2)), linewidth=0.8)], ["GN3 Published (Ratio of 1)"],
                   loc="lower right", bbox_to_anchor=(1.0, 1.0), frameon=False, handlelength=2.4, borderaxespad=0.2)
    fig.suptitle("Rejection at 77% b-Jet Efficiency Relative to GN3's Published Recipe", x=0.01, ha="left")
    _save(fig, "fig1_rejection_relative_to_gn3")


class Step(NamedTuple):
    label: str
    path: str
    layers: int


LARGE_STEPS = [
    Step("GN3 with Muon\n→ Ours 6 × 192", "results/paired/w6x192mu.json", 6),
    Step("6 × 192\n→ 8 × 168", "results/paired/w8x168mu.json", 8),
    Step("8 × 168\n→ 10 × 144", "results/paired/w10x144mu.json", 10),
]
SMALL_STEPS = [
    Step("4 × 384\n→ 6 × 320", "results/paired/cl6x320mu_s11.json", 6),
    Step("6 × 192\n→ 8 × 168", "results/paired/cl8x168mu_s11.json", 8),
    Step("8 × 168\n→ 10 × 144", "results/paired/cl10x144mu_s11.json", 10),
    Step("10 × 144\n→ 12 × 128", "results/paired/cl12x128mu_s11.json", 12),
]
LAYER_COLORS = {6: COLORS[1], 8: COLORS[2], 10: COLORS[3], 12: MAGENTA}  # Reuse the Figure 1 arm colors for 6, 8, and 10 layers.


def _paired_change(path: str, swap: bool = False) -> tuple[float, float]:
    t = json.loads((ROOT / path).read_text())["tasks"]["loss"]
    # Swap ref and cand when swap is True because w512lion.json stores w512mu as ref and w512lion as cand.
    base, other = (t["cand"], t["ref"]) if swap else (t["ref"], t["cand"])
    return 100 * (other - base) / base, 100 * 1.96 * t["se"] / base


def loss_steps_figure() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH, 2.7), sharey=True, layout="constrained",
                             gridspec_kw={"width_ratios": [len(LARGE_STEPS), len(SMALL_STEPS)]})
    for ax, title, steps in zip(axes, ["(a) Large Budget", "(b) Small Budget"], [LARGE_STEPS, SMALL_STEPS]):
        for i, step in enumerate(steps):
            change, half = _paired_change(step.path)
            print(f"{title[4:]:12s} {step.label.replace(chr(10), ' '):28s} {change:+.3f}% +-{half:.3f}%")
            ax.bar(i, change, width=0.62, color=LAYER_COLORS[step.layers], edgecolor="white", linewidth=0,
                   hatch="////" if step.layers == 12 else None, zorder=2)
            ax.errorbar(i, change, yerr=half, fmt="none", ecolor=TEXT, elinewidth=0.8, capsize=2.5, capthick=0.8, zorder=3)
        ax.axhline(0, color=TEXT2, linestyle=(0, (3, 2)), linewidth=0.6, zorder=1)
        ax.set_xticks(range(len(steps)), [st.label for st in steps])
        ax.tick_params(axis="x", length=0)
        ax.set_xlim(-0.6, len(steps) - 0.4)
        ax.set_title(title, loc="left", color=TEXT)
    axes[0].set_ylim(-0.75, 0.25)
    axes[0].set_ylabel("Change in Total Loss (%, Lower Is Better)")
    axes[1].tick_params(axis="y", labelleft=False)
    fig.suptitle("Paired Change in Total Loss per Step at Equal Training FLOPs", x=0.01, ha="left")
    _save(fig, "fig2_paired_loss_change")


def size_figure() -> None:
    e = json.loads((ROOT / "results/size_fit.json").read_text())
    n_low, n_top = e["n_star_low"], e["n_star_top"]
    (low_lo, low_hi), (top_lo, top_hi) = e["n_star_low_corners_min_max"], e["n_star_top_corners_min_max"]
    a_lo, a_hi = (round(a, 2) for a in e["a_gaussian_16_84"])  # Round to two decimals (0.28 and 0.75) to match the values printed in the report.
    a_cd = 0.10  # Carpe Datum's training-FLOP scaling exponent (arXiv 2611.31311).
    ks = [10 ** (j / 20) for j in range(0, 61)]
    c = [C_TOP * k for k in ks]

    fig, ax = plt.subplots(figsize=(TEXT_WIDTH, 3.4), layout="constrained")
    ax.fill_between(c, [n_top * k**a_lo for k in ks], [n_top * k**a_hi for k in ks], color="#cce3fd", lw=0, zorder=1)
    ax.plot(c, [n_top * k**0.5 for k in ks], color=COLORS[0], lw=1.2, zorder=2)
    ax.plot(c, [n_top * k**a_cd for k in ks], color=GRAY, lw=1.0, linestyle=(0, (4, 2)), zorder=2)
    opt = ax.errorbar([C_LOW, C_TOP], [n_low, n_top], yerr=[[n_low - low_lo, n_top - top_lo], [low_hi - n_low, top_hi - n_top]],
                      fmt="o", ms=4.5, color=TEXT, ecolor=TEXT, elinewidth=0.8, capsize=2.5, capthick=0.8, zorder=3)
    for k in (10, 100, 1000):
        lo, mid, hi, cd = n_top * k**a_lo, n_top * k**0.5, n_top * k**a_hi, n_top * k**a_cd
        print(f"{k:5d}x C_top: N* {mid / 1e6:6.1f}M  68% band {lo / 1e6:6.1f}M to {hi / 1e6:6.1f}M  a=0.10 {cd / 1e6:5.2f}M")
        ax.plot([C_TOP * k], [mid], "o", ms=4, mfc="white", mec=COLORS[0], mew=1.0, zorder=3)
        ax.plot([C_TOP * k], [cd], "s", ms=3.6, mfc="white", mec=GRAY, mew=1.0, zorder=3)
        ax.annotate(f"{k:,}×", (C_TOP * k, cd), xytext=(0, -5), textcoords="offset points", ha="center", va="top",
                    fontsize=6.5, color=TEXT2)
    print(f"optima: small {n_low / 1e6:.2f}M [{low_lo / 1e6:.2f}, {low_hi / 1e6:.2f}], "
          f"large {n_top / 1e6:.2f}M [{top_lo / 1e6:.2f}, {top_hi / 1e6:.2f}]")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(8e16, 1.6e21)
    ax.set_ylim(1e6, 1.2e9)
    ax.set_xlabel("Training Compute (FLOPs)")
    ax.set_ylabel("Compute-Optimal Parameter Count")
    ax.set_title("Compute-Optimal Parameter Count Against Training Compute", loc="left", fontsize=8)
    handles = [
        Patch(color="#cce3fd", lw=0),
        Line2D([0], [0], color=COLORS[0], lw=1.2, marker="o", ms=4, mfc="white", mec=COLORS[0], mew=1.0),
        Line2D([0], [0], color=GRAY, lw=1.0, linestyle=(0, (4, 2)), marker="s", ms=3.6, mfc="white", mec=GRAY, mew=1.0),
        opt,
    ]
    labels = [f"Our 68% range of the exponent ({a_lo:.2f} to {a_hi:.2f})", "Adopted exponent, 0.5",
              "Carpe Datum exponent, 0.10", "Fitted optimum at our two budgets"]
    ax.legend(handles, labels, loc="upper left", frameon=False, handlelength=2.6)
    _save(fig, "fig3_compute_optimal_size")


def paired_intervals() -> None:
    files = {
        "GN3 with Muon against GN3 published": ("results/paired/w512lion.json", True),
        "Ours 6 x 192 against GN3 with Muon (large)": ("results/paired/w6x192mu.json", False),
        "Ours 8 x 168 against Ours 6 x 192 (large)": ("results/paired/w8x168mu.json", False),
        "Ours 10 x 144 against Ours 8 x 168 (large)": ("results/paired/w10x144mu.json", False),
        "6 x 320 against 4 x 384 (small)": ("results/paired/cl6x320mu_s11.json", False),
        "8 x 168 against 6 x 192 (small)": ("results/paired/cl8x168mu_s11.json", False),
        "10 x 144 against 8 x 168 (small)": ("results/paired/cl10x144mu_s11.json", False),
        "12 x 128 against 10 x 144 (small)": ("results/paired/cl12x128mu_s11.json", False),
        "width 384 against 512 (large)": ("results/paired/w384mu.json", False),
        "width 1024 against 512 (large)": ("results/paired/w1024mu.json", False),
        "seed 12 against seed 11 (small, 4 x 384)": ("results/paired/cl384mu_seeds.json", False),
    }
    for name, (path, swap) in files.items():
        change, half = _paired_change(path, swap)
        print(f"{name:44s} change {change:+.3f}%  95% +-{half:.3f}%  ({abs(change) / half * 1.96:.1f} SE)")


def rejection_noise() -> None:
    rows = {
        "GN3 published": _row("w512lion", "final"),
        "GN3 with Muon": _row("w512mu", "final"),
        "Ours 6 x 192": _row("w6x192mu", "ema999"),
        "Ours 8 x 168": _row("w8x168mu", "ema999"),
        "Ours 10 x 144": _row("w10x144mu", "ema999"),
    }
    keys = {"light70": N_LIGHT, "light77": N_LIGHT, "c70": N_C, "c77": N_C}
    for name, row in rows.items():
        cells = []
        for k, n_bkg in keys.items():
            n = n_bkg / getattr(row, k)
            cells.append(f"{k} {getattr(row, k):7.1f} (n {n:5.0f}, 95% +-{100 * 1.96 / math.sqrt(n):4.1f}%)")
        print(f"{name:14s} " + "  ".join(cells))
    mu = rows["GN3 with Muon"]
    for name in ("Ours 6 x 192", "Ours 8 x 168", "Ours 10 x 144"):
        row = rows[name]
        out = []
        for k, n_bkg in keys.items():
            d = math.log(getattr(row, k) / getattr(mu, k))
            se = math.sqrt(getattr(row, k) / n_bkg + getattr(mu, k) / n_bkg)
            out.append(f"{k} {100 * (math.exp(d) - 1):+.1f}% ({d / se:+.2f} sd)")
        print(f"{name} against GN3 with Muon: " + "  ".join(out))
    for k in keys:
        print(f"GN3 with Muon / GN3 published {k}: {getattr(mu, k) / getattr(rows['GN3 published'], k):.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT))
    OUT = Path(ap.parse_args().out)
    plt.switch_backend("Agg")
    OUT.mkdir(parents=True, exist_ok=True)
    _style()
    rejection_figure()
    loss_steps_figure()
    size_figure()
    paired_intervals()
    rejection_noise()
