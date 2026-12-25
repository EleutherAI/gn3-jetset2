import json
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest
import yaml

from tagger.convert import JETSET2
from tagger.resample import ResampleConfig, accept, class_weights

REPO = Path(__file__).resolve().parents[1]
PT_SCALE = (40.0, 45.0, 55.0, 60.0, 70.0, 80.0)  # Per-flavor exponential pT scales in GeV above 20 GeV.
ETA_TILT = (-0.6, -0.3, 0.0, 0.2, 0.4, 0.6)  # Per-flavor slope a in the |eta| density 1 + a * (2 * |eta| / 2.5 - 1) on [0, 2.5].
TARGET_SCALE = 50.0  # Target distribution has exponential pT with scale 50.0 GeV and uniform |eta|.
CLASS_FACTOR = (0.7, 1.7, 3.4, 0.8, 0.4, 4.5)  # Synthetic class-balancing factors that the sampler must divide out, as with JetSet2's weights.


def _jets(n_per: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    fl = np.repeat(np.arange(6), n_per)
    s, a = np.array(PT_SCALE)[fl], np.array(ETA_TILT)[fl]
    pt = 20 + rng.exponential(s)
    u = rng.random(len(fl))  # Sample x via the inverse CDF of 1 + a * (2 * x - 1) on [0, 1].
    x = np.where(np.abs(a) < 1e-9, u, ((a - 1) + np.sqrt((1 - a) ** 2 + 4 * a * u)) / (2 * a))
    eta = 2.5 * x
    w_kin = (np.exp(-(pt - 20) / TARGET_SCALE) / TARGET_SCALE) / (np.exp(-(pt - 20) / s) / s) / (1 + a * (2 * x - 1))
    return fl, pt, eta, w_kin * np.array(CLASS_FACTOR)[fl]


def _chi2_ndf(values: np.ndarray, edges: np.ndarray, probs: np.ndarray) -> float:
    obs = np.histogram(values, edges)[0]
    exp = probs / probs.sum() * obs.sum()
    return float(((obs - exp) ** 2 / exp).sum() / (len(obs) - 1))


def test_resampled_flavours_match_the_target_in_pt_and_eta() -> None:
    rng = np.random.default_rng(0)
    fl, pt, eta, w = _jets(150_000, rng)
    mean_w = tuple(float(w[fl == k].mean()) for k in range(6))
    cfg = ResampleConfig(clip=3.0, flavour_mean_weight=mean_w, jet_class_weights=(1.0,) * 6, origin_class_weights=(1.0,) * 8)
    keep = accept(w, fl, cfg, seed=1)
    pt_edges = np.linspace(20, 120, 11)  # Restrict the chi-squared check to pT < 120 GeV where every flavor's kinematic weight is below the clip.
    pt_probs = np.diff(-np.exp(-(pt_edges - 20) / TARGET_SCALE))
    eta_edges = np.linspace(0, 2.5, 6)
    eta_probs = np.diff(eta_edges)
    for k in range(6):
        sel = keep & (fl == k)
        in_pt = sel & (pt < 120)
        assert _chi2_ndf(pt[in_pt], pt_edges, pt_probs) < 3, f"flavour {k} pT"
        assert _chi2_ndf(eta[in_pt], eta_edges, eta_probs) < 3, f"flavour {k} |eta|"
    raw = (fl == 0) & (pt < 120)  # Confirm test power by checking that unresampled flavor 0 fails the target chi-squared threshold.
    assert _chi2_ndf(pt[raw], pt_edges, pt_probs) > 50 and _chi2_ndf(eta[raw], eta_edges, eta_probs) > 50
    frac = np.array([(keep & (fl == k)).sum() for k in range(6)]) / (fl >= 0).sum()
    assert np.allclose(frac / frac.mean(), 1, atol=0.05)  # Verify that removing class-balancing factors keeps equal flavor counts equal.


def test_class_weights_use_gn3s_formula() -> None:
    assert class_weights(np.array([0.5, 0.25, 0.125, 0.125])) == [1.0, 2.0, 4.0, 4.0]


def _config(path: Path, clip: float = 2.0) -> Path:
    cd = yaml.safe_load(open(JETSET2 / "training/class_dict.yaml"))
    path.write_text(yaml.safe_dump({"clip": clip, "flavour_mean_weight": [1.0] * 6, "jet_class_weights": cd["jets"]["flavour_label"],
                                    "origin_class_weights": cd["tracks"]["ftagTruthOriginLabel"]}))
    return path


def _convert(src: Path, out: Path, seed: int, cfg: Path) -> None:
    subprocess.run([sys.executable, "-m", "tagger.convert", str(src), str(out), "--permute", "--seed", str(seed), "--nproc", "2",
                    "--resample", str(cfg)], check=True, capture_output=True, cwd=REPO)


def test_convert_keeps_exactly_the_accepted_jets_and_is_deterministic(tmp_path: Path) -> None:
    subprocess.run([sys.executable, str(REPO / "tools/make_synth_h5.py"), str(tmp_path / "s.h5"), "3000", "4"], check=True, capture_output=True)
    cfg = _config(tmp_path / "rs.yaml")
    for name, seed in (("a", 7), ("b", 7), ("c", 8)):
        _convert(tmp_path / "s.h5", tmp_path / name, seed, cfg)
    with h5py.File(tmp_path / "s.h5") as f:
        j = f["jets"].fields(["weight_jets_pt_btagJes_absEta_btagJes_target_mean_flavour_label", "flavour_label"])[:]
    want = np.flatnonzero(accept(j["weight_jets_pt_btagJes_absEta_btagJes_target_mean_flavour_label"], j["flavour_label"],
                                 ResampleConfig.load(cfg), 7))
    got = np.load(tmp_path / "a/src_idx.npy")
    assert np.array_equal(np.sort(got), want) and len(got) < 3000
    for f in (tmp_path / "a").glob("*.npy"):
        x, y = np.load(f), np.load(tmp_path / "b" / f.name)
        assert np.array_equal(x, y, equal_nan=np.issubdtype(x.dtype, np.floating)), f.name
    assert not np.array_equal(np.sort(np.load(tmp_path / "c/src_idx.npy")), want)
    meta = json.loads((tmp_path / "a/meta.json").read_text())
    assert meta["n_jets"] == len(want) and meta["resample"]["accepted"] == len(want)
    off = np.load(tmp_path / "a/trk_off.npy")
    assert off[-1] == len(np.load(tmp_path / "a/trk.npy")) == meta["n_tokens"]["trk"]


def test_resampling_refuses_test_files(tmp_path: Path) -> None:
    subprocess.run([sys.executable, str(REPO / "tools/make_synth_h5.py"), str(tmp_path / "s.h5"), "100", "4"], check=True, capture_output=True)
    r = subprocess.run([sys.executable, "-m", "tagger.convert", str(tmp_path / "s.h5"), str(tmp_path / "o"), "--test", "--resample",
                        str(_config(tmp_path / "rs.yaml"))], capture_output=True, text=True, cwd=REPO)
    assert r.returncode != 0 and "training weight" in r.stderr


def test_extra_inputs_append_columns_without_changing_the_rest(tmp_path: Path) -> None:
    subprocess.run([sys.executable, str(REPO / "tools/make_synth_h5.py"), str(tmp_path / "s.h5"), "2000", "6"], check=True, capture_output=True)
    subprocess.run([sys.executable, "-m", "tools.norm_extra", str(tmp_path / "s.h5"), "2000", str(REPO / "configs/inputs_extra.yaml"),
                    str(tmp_path / "norm.yaml")], check=True, capture_output=True, cwd=REPO)
    for name, extra in (("plain", []), ("extra", ["--extra", str(REPO / "configs/inputs_extra.yaml"), "--norm_extra", str(tmp_path / "norm.yaml")])):
        subprocess.run([sys.executable, "-m", "tagger.convert", str(tmp_path / "s.h5"), str(tmp_path / name), "--permute", "--seed", "3",
                        "--nproc", "2", *extra], check=True, capture_output=True, cwd=REPO)
    p, x = tmp_path / "plain", tmp_path / "extra"
    assert np.array_equal(np.load(p / "src_idx.npy"), np.load(x / "src_idx.npy"))
    tp, tx = np.load(p / "trk.npy"), np.load(x / "trk.npy")
    jp, jx = np.load(p / "jet_x.npy"), np.load(x / "jet_x.npy")
    assert tx.shape[1] == tp.shape[1] + 5 and jx.shape[1] == jp.shape[1] + 1
    assert np.array_equal(tx[:, :tp.shape[1]], tp) and np.array_equal(jx[:, :jp.shape[1]], jp)
    meta = json.loads((x / "meta.json").read_text())
    assert meta["variables"]["jets"][-1] == "mass" and meta["variables"]["tracks"][-1] == "d0RelativeToBeamspotUncertainty"
