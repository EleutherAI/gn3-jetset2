import json
import os
import sys
from pathlib import Path

import h5py
import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[1]
CFG = REPO / "configs/salt/GN3EPCLV01_jetset2.yaml"
NORM = Path(os.environ.get("JETSET2_DIR", REPO / "ext/jetset2-open-data")) / "training/norm_dict.yaml"
STREAMS = {"tracks": ("trk", 40), "flows": ("flow", 50), "electrons": ("el", 10)}
FLAVOURS = ["ghostbjets", "ghostcjets", "ghostsjets", "ghostudjets", "ghostgjets", "ghosttaujets"]
W = "weight_jets_pt_btagJes_absEta_btagJes_target_mean_flavour_label"
CHUNK = 100_000


def _jets(a: dict, i0: int, i1: int, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    dt = np.dtype([("pt", "f4"), ("eta", "f4"), ("pt_btagJes", "f4"), ("eta_btagJes", "f4"), ("absEta_btagJes", "f4"),
                   ("ptFromTruthJet", "f4"), ("matchedToTruthJet", "i4"), ("flavour_label", "i4"), ("DSID", "i4"),
                   ("eventNumber", "i8"), (W, "f4")])
    raw = np.asarray(a["jet_x"][i0:i1], np.float32) * std + mean
    pt_t = np.asarray(a["pt_target"][i0:i1], np.float32)
    j = np.zeros(i1 - i0, dt)
    j["pt_btagJes"], j["eta_btagJes"] = raw[:, 0], raw[:, 1]
    j["absEta_btagJes"] = np.abs(raw[:, 1])
    j["ptFromTruthJet"] = pt_t * raw[:, 0]
    j["matchedToTruthJet"] = np.isfinite(pt_t)
    j["flavour_label"] = a["flavour"][i0:i1]
    j["DSID"], j["eventNumber"] = a["dsid"][i0:i1], a["event"][i0:i1]
    j["pt"], j["eta"], j[W] = a["pt"][i0:i1], a["eta"][i0:i1], a["weight"][i0:i1]
    return j


def _stream(a: dict, s: str, i0: int, i1: int, names: list[str], mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    short, cap = STREAMS[s]
    n = np.asarray(a["counts"][i0:i1, list(STREAMS).index(s)]).astype(np.int64)
    if n.max(initial=0) > cap:
        raise ValueError(f"{s}: a jet has {n.max()} objects, more than the h5 cap {cap}")
    fields = [(v, "f4") for v in names] + ([("ftagTruthOriginLabel", "i4"), ("ftagTruthVertexIndex", "i4")] if s == "tracks" else [])
    x = np.zeros((i1 - i0, cap), np.dtype(fields + [("valid", "?")]))
    for v in names:
        x[v] = np.nan
    if s == "tracks":
        x["ftagTruthOriginLabel"] = x["ftagTruthVertexIndex"] = -1
    valid = np.arange(cap)[None, :] < n[:, None]
    o0, o1 = int(a[f"{short}_off"][i0]), int(a[f"{short}_off"][i1])
    raw = np.asarray(a[short][o0:o1], np.float32) * std + mean
    rows, cols = np.nonzero(valid)  # np.nonzero iterates in row-major order, which matches the packed token order.
    for k, v in enumerate(names):
        x[v][rows, cols] = raw[:, k]
    x["valid"] = valid
    if s == "tracks":
        x["ftagTruthOriginLabel"][rows, cols] = a["trk_origin"][o0:o1]
        x["ftagTruthVertexIndex"][rows, cols] = a["trk_vtx"][o0:o1]
    return x


def main() -> None:
    packed, out, n, view = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]), Path(sys.argv[4])
    meta = json.load(open(packed / "meta.json"))
    vs = meta["variables"]
    cfg_vs = yaml.safe_load(open(CFG))["data"]["variables"]
    if any(vs[k] != cfg_vs[k] for k in vs):
        raise ValueError("packed variable order differs from the salt config")
    nd = yaml.safe_load(open(NORM))
    par = {k: (np.array([nd[k][v]["mean"] for v in vs[k]], np.float32), np.array([nd[k][v]["std"] for v in vs[k]], np.float32))
           for k in vs}
    keys = ["jet_x", "pt_target", "flavour", "dsid", "event", "pt", "eta", "weight", "counts", "trk_origin", "trk_vtx",
            *[f"{sh}{suf}" for sh, _ in STREAMS.values() for suf in ("", "_off")]]
    a = {k: np.load(packed / f"{k}.npy", mmap_mode="r") for k in keys}
    with h5py.File(out, "w") as f:
        jd = f.create_dataset("jets", shape=(n,), dtype=_jets(a, 0, 1, *par["jets"]).dtype, chunks=(1000,))
        jd.attrs["flavour_label"] = FLAVOURS
        sd = {s: f.create_dataset(s, shape=(n, cap), dtype=_stream(a, s, 0, 1, vs[s], *par[s]).dtype, chunks=(1000, cap))
              for s, (_, cap) in STREAMS.items()}
        for i0 in range(0, n, CHUNK):
            i1 = min(n, i0 + CHUNK)
            jd[i0:i1] = _jets(a, i0, i1, *par["jets"])
            for s in STREAMS:
                sd[s][i0:i1] = _stream(a, s, i0, i1, vs[s], *par[s])
            print(f"{i1}/{n} jets", flush=True)
    view.mkdir(parents=True, exist_ok=True)
    for p in packed.iterdir():
        if p.name not in ("src_idx.npy", "meta.json") and not (view / p.name).exists():
            os.symlink(p.resolve(), view / p.name)
    np.save(view / "src_idx.npy", np.arange(meta["n_jets"], dtype=np.int64))
    (view / "meta.json").write_text(json.dumps({**meta, "note": f"view of {packed} with src_idx = 0..N-1 (h5 jet i = packed jet i)"}, indent=1))
    print(f"wrote {out} and {view}")


if __name__ == "__main__":
    main()
