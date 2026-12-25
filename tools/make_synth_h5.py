import os
import sys
from pathlib import Path

import h5py
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
CFG = ROOT / "configs/salt/GN3EPCLV01_jetset2.yaml"
NORM = Path(os.environ.get("JETSET2_DIR", ROOT / "ext/jetset2-open-data")) / "training/norm_dict.yaml"
CAPS = {"tracks": 40, "flows": 50, "electrons": 10}
MEAN_COUNT = {"tracks": 10.7, "flows": 20.8, "electrons": 1.6}
U1 = {"numberOfInnermostPixelLayerHits", "numberOfNextToInnermostPixelLayerHits", "numberOfInnermostPixelLayerSharedHits",
      "numberOfInnermostPixelLayerSplitHits", "numberOfPixelHits", "numberOfPixelSharedHits", "numberOfPixelSplitHits",
      "numberOfSCTHits", "numberOfSCTSharedHits"}
I1 = {"leptonID", "muon_quality"}
BOOL = {"isCharged"}
FLAVOURS = ["ghostbjets", "ghostcjets", "ghostsjets", "ghostudjets", "ghostgjets", "ghosttaujets"]


def _dtype(stream: str, variables: list[str]) -> np.dtype:
    fields = []
    for v in variables:
        kind = "u1" if v in U1 and not (stream == "electrons" and v != "numberOfPixelHits") else "i1" if v in I1 else "?" if v in BOOL else "f4"
        fields.append((v, kind))
    if stream == "tracks":
        fields += [("ftagTruthOriginLabel", "i4"), ("ftagTruthVertexIndex", "i4")]
    return np.dtype(fields + [("valid", "?")])


def _constituents(rng: np.random.Generator, xrng: np.random.Generator, stream: str, variables: list[str], norm: dict, n: int) -> np.ndarray:
    cap = CAPS[stream]
    counts = np.clip(rng.poisson(MEAN_COUNT[stream], n), 0 if stream != "flows" else 1, cap)
    counts[: min(3, n)] = [cap, 0 if stream != "flows" else 1, 1][: min(3, n)]  # Force full, empty (or single-flow), and single-entry rows to exercise edge cases.
    dt = _dtype(stream, variables)
    a = np.zeros((n, cap), dt)
    valid = np.arange(cap)[None, :] < counts[:, None]
    for v, (kind, _) in dt.fields.items():
        if v == "valid":
            a[v] = valid
        elif v == "ftagTruthOriginLabel":
            a[v] = np.where(valid, rng.integers(0, 8, (n, cap)), -1)
        elif v == "ftagTruthVertexIndex":
            a[v] = np.where(valid, rng.integers(-2, 6, (n, cap)), -1)
        elif kind == np.dtype("u1"):
            a[v] = np.where(valid, rng.integers(0, 12, (n, cap)), 0)
        elif kind == np.dtype("i1"):
            a[v] = np.where(valid, rng.choice([-1, 0, 1, 2], (n, cap)), -1)
        elif kind == np.dtype("?"):
            a[v] = valid & (rng.random((n, cap)) < 0.6)
        elif v not in norm:  # Draw extra inputs from xrng so base input fields keep the same random values for a given seed.
            a[v] = np.where(valid, xrng.standard_normal((n, cap)), np.nan).astype("f4")
        else:
            m, s = norm[v]["mean"], norm[v]["std"]
            a[v] = np.where(valid, m + s * rng.standard_normal((n, cap)), np.nan).astype("f4")
    if stream == "tracks":
        rows, cols = np.nonzero(valid)
        pick = rng.choice(len(rows), size=min(5, len(rows)), replace=False)
        a["muon_qOverPratio"][rows[pick], cols[pick]] = np.array([np.inf, -np.inf, np.inf, -np.inf, np.inf][: len(pick)], "f4")
    return a


def _jets(rng: np.random.Generator, xrng: np.random.Generator, norm: dict, n: int) -> np.ndarray:
    dt = np.dtype([("pt", "f4"), ("eta", "f4"), ("mass", "f4"), ("pt_btagJes", "f4"), ("eta_btagJes", "f4"), ("absEta_btagJes", "f4"),
                   ("ptFromTruthJet", "f4"), ("matchedToTruthJet", "i4"), ("flavour_label", "i4"), ("DSID", "i4"),
                   ("eventNumber", "i8"), ("weight_jets_pt_btagJes_absEta_btagJes_target_mean_flavour_label", "f4")])
    j = np.zeros(n, dt)
    j["pt_btagJes"] = np.exp(rng.normal(np.log(60e3), 0.8, n)).astype("f4")
    j["eta_btagJes"] = rng.uniform(-2.5, 2.5, n).astype("f4")
    j["absEta_btagJes"] = np.abs(j["eta_btagJes"])
    j["pt"], j["eta"] = j["pt_btagJes"] * rng.uniform(0.9, 1.1, n), j["eta_btagJes"]
    matched = rng.random(n) > 0.015
    j["matchedToTruthJet"] = matched
    j["ptFromTruthJet"] = np.where(matched, j["pt_btagJes"] * rng.normal(1.0, 0.15, n), np.nan)
    j["flavour_label"] = rng.integers(0, 6, n)
    j["DSID"] = rng.choice([410470, 601229, 601237, 800030], n)
    j["eventNumber"] = rng.integers(0, 2**40, n) * 10 + rng.integers(0, 8, n)
    j["weight_jets_pt_btagJes_absEta_btagJes_target_mean_flavour_label"] = rng.exponential(1.0, n).astype("f4")
    j["mass"] = j["pt_btagJes"] * xrng.uniform(0.05, 0.3, n)
    return j


def main() -> None:
    out, n = Path(sys.argv[1]), int(sys.argv[2])
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    rng, xrng = np.random.default_rng(seed), np.random.default_rng([seed, 1])
    variables = yaml.safe_load(open(CFG))["data"]["variables"]
    for k, more in yaml.safe_load(open(ROOT / "configs/inputs_extra.yaml")).items():  # Include extra constituent columns so tests can exercise --extra conversions.
        if k != "jets":
            variables[k] = list(variables[k]) + [x for x in more if x not in variables[k]]
    norm = yaml.safe_load(open(NORM))
    out.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(out, "w") as f:
        jets = f.create_dataset("jets", data=_jets(rng, xrng, norm["jets"], n), chunks=(64,), compression="gzip", compression_opts=4)
        jets.attrs["flavour_label"] = FLAVOURS
        for s in CAPS:
            f.create_dataset(s, data=_constituents(rng, xrng, s, variables[s], norm[s], n), chunks=(100, CAPS[s]),
                             compression="gzip", compression_opts=4)
    print(f"wrote {out} with {n} jets")


if __name__ == "__main__":
    main()
