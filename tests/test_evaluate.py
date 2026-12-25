import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("evaluate", REPO / "tools/evaluate.py")
ev = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ev)


def _probs(n: int, rng: np.random.Generator) -> dict[str, np.ndarray]:
    raw = rng.random((n, 6)) + 1e-3
    raw /= raw.sum(1, keepdims=True)
    p = {k: raw[:, i] for i, k in enumerate(ev.CLS6)}
    p["plight"] = p["ps"] + p["pud"] + p["pg"]
    return p


def test_discriminant_matches_gn3_formula() -> None:
    p = _probs(1000, np.random.default_rng(0))
    want = np.log(p["pb"] / (0.2 * p["pc"] + 0.1 * p["ptau"] + 0.7 * p["plight"]))
    np.testing.assert_allclose(ev.disc(p, 0.2, 0.1), want, rtol=1e-12, atol=0)


def test_rejection_exact_on_constructed_scores() -> None:
    n_b = 10_000
    d_b = (np.arange(n_b) + 0.5) / n_b
    d_light = np.linspace(-1.0, 0.5, 15_001)
    d_c = np.linspace(0.0, 2.0, 4_001)
    d = np.concatenate([d_b, d_light, d_c])
    fl = np.concatenate([np.zeros(n_b, int), np.full(len(d_light), 3), np.ones(len(d_c), int)])
    rej, cuts = ev.rejections(d, fl)
    for e in ev.WPS:
        k = int(np.ceil(e * n_b)) - 1  # Match wquantile_cut, which places the threshold at the (k + 1)-th highest b-jet discriminant.
        cut = np.sort(d_b)[::-1][k]
        assert cuts[e] == cut
        assert ((d_b > cut).sum()) == k  # Strict inequality excludes the threshold jet, so b-jet efficiency is k / n_b, within 1 / n_b of e.
        assert rej[("light", e)] == pytest.approx(len(d_light) / (d_light > cut).sum(), rel=1e-12)
        assert rej[("c", e)] == pytest.approx(len(d_c) / (d_c > cut).sum(), rel=1e-12)
        assert np.isinf(rej[("tau", e)])  # An empty background class produces infinite rejection.


def test_rejection_matches_analytic_value_at_large_n() -> None:
    rng = np.random.default_rng(1)
    d_b, d_l = rng.uniform(0, 1, 2_000_000), rng.uniform(-1, 0.5, 2_000_000)
    d = np.concatenate([d_b, d_l])
    fl = np.concatenate([np.zeros(len(d_b), int), np.full(len(d_l), 2)])
    rej, _ = ev.rejections(d, fl)
    for e in ev.WPS:
        cut = 1 - e  # Analytic threshold for b-jet scores drawn uniformly from (0, 1).
        assert rej[("light", e)] == pytest.approx(1.5 / (0.5 - cut), rel=5e-3)


def test_roc_agrees_with_working_points_and_is_monotonic() -> None:
    rng = np.random.default_rng(2)
    n = 200_000
    fl = rng.choice(6, n, p=[0.3, 0.1, 0.1, 0.2, 0.2, 0.1])
    d = rng.normal(np.where(fl == 0, 2.0, np.where(fl == 1, 0.5, 0.0)), 1.0)
    rej, _ = ev.rejections(d, fl)
    r = ev.roc(d, fl, np.array(ev.WPS))
    for i, e in enumerate(ev.WPS):
        for name in ev.BKG:
            assert r[name][i] == pytest.approx(rej[(name, e)], rel=1e-12)
    full = ev.roc(d, fl)
    for name in ev.BKG:
        assert np.all(np.diff(full[name]) <= 1e-12), f"{name} rejection must not rise with b efficiency"


def test_unit_weights_give_the_unweighted_result() -> None:
    rng = np.random.default_rng(3)
    fl = rng.choice(6, 50_000)
    d = rng.normal(fl == 0, 1.0)
    a, ca = ev.rejections(d, fl)
    b, cb = ev.rejections(d, fl, np.ones(len(d)))
    assert a == b and ca == cb


def test_cross_entropy_limits() -> None:
    n = 1000
    fl = np.random.default_rng(4).choice(6, n)
    onehot = {k: np.where(fl == i, 1.0, 1e-12) for i, k in enumerate(ev.CLS6)}
    onehot["plight"] = onehot["ps"] + onehot["pud"] + onehot["pg"]
    assert ev.ce(onehot, fl, True)["ce6"] == pytest.approx(0.0, abs=1e-9)
    flat = {k: np.full(n, 1 / 6) for k in ev.CLS6}
    flat["plight"] = flat["ps"] + flat["pud"] + flat["pg"]
    assert ev.ce(flat, fl, True)["ce6"] == pytest.approx(np.log(6))


def test_script_end_to_end_on_files(tmp_path: Path) -> None:
    rng = np.random.default_rng(5)
    n = 20_000
    fl = rng.choice(6, n, p=[0.3, 0.1, 0.1, 0.2, 0.2, 0.1])
    lab = np.zeros(n, [("flavour_label", "i4"), ("pt", "f4"), ("eta", "f4")])
    lab["flavour_label"], lab["pt"], lab["eta"] = fl, rng.uniform(20e3, 300e3, n), rng.uniform(-2.5, 2.5, n)
    logits = rng.normal(0, 1, (n, 6)) + 2.0 * np.eye(6)[fl]
    p = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
    pred = np.zeros(n, [(f"m_{k}", "f4") for k in ev.CLS6])
    for i, k in enumerate(ev.CLS6):
        pred[f"m_{k}"] = p[:, i]
    with h5py.File(tmp_path / "labels.h5", "w") as f:
        f["jets"] = lab
    with h5py.File(tmp_path / "pred.h5", "w") as f:
        f["jets"] = pred
    out = tmp_path / "out.json"
    subprocess.run([sys.executable, str(REPO / "tools/evaluate.py"), "--labels", str(tmp_path / "labels.h5"),
                    "--tagger", f"m=file:{tmp_path / 'pred.h5'}:m", "--boot", "20", "--ptmin", "20", "--ptmax", "250",
                    "--out", str(out)], check=True, capture_output=True)
    res = json.loads(out.read_text())["taggers"]["m"]
    assert res["six_class"] and res["n_jets"] == int(((lab["pt"] / 1e3 > 20) & (lab["pt"] / 1e3 < 250)).sum())
    assert set(res["rej"]) == {f"{b}@{e}" for b in ("light", "c", "tau") for e in (70, 77, 85)}
    assert len(res["roc"]["b_eff"]) == len(res["roc"]["light"]) == 60
    assert res["rej"]["light@77"]["R"] > 1 and res["rej"]["light@77"]["boot_std"] > 0
