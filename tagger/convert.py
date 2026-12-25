import argparse, json, os, shutil, time
from multiprocessing import Pool
from pathlib import Path
import h5py, numpy as np, yaml
from numpy.lib.recfunctions import structured_to_unstructured as s2u

from tagger.resample import ResampleConfig, accept

ROOT = Path(__file__).resolve().parents[1]
JETSET2 = Path(os.environ.get("JETSET2_DIR", ROOT / "ext/jetset2-open-data"))
CFG = ROOT / "configs/salt/GN3EPCLV01_jetset2.yaml"
NORM = JETSET2 / "training/norm_dict.yaml"
STREAMS = {"tracks": "trk", "flows": "flow", "electrons": "el"}
W = "weight_jets_pt_btagJes_absEta_btagJes_target_mean_flavour_label"
SCORES = ["GN2v01_pb", "GN2v01_pc", "GN2v01_pu", "GN2v01_ptau",
          "GN3EPCLV01_pb", "GN3EPCLV01_pc", "GN3EPCLV01_ps", "GN3EPCLV01_pud", "GN3EPCLV01_pg", "GN3EPCLV01_ptau", "GN3EPCLV01_pu"]
TN25 = ["TN25-86M_pb", "TN25-86M_pc", "TN25-86M_pu", "TN25-86M_ptau"]
CHUNK = 64000


def variables(extra=""):
    v = yaml.safe_load(open(CFG))["data"]["variables"]
    v = {k: list(v[k]) for k in ["jets", "tracks", "flows", "electrons"]}
    for k, more in (yaml.safe_load(open(extra)) if extra else {}).items():
        v[k] += [x for x in more if x not in v[k]]
    return v


def norm_params(vs, norm_extra=""):
    nd = yaml.safe_load(open(NORM))
    for k, d in (yaml.safe_load(open(norm_extra)) if norm_extra else {}).items():
        nd.setdefault(k, {}).update(d)
    return {k: (np.array([nd[k][x]["mean"] for x in v], np.float32), np.array([nd[k][x]["std"] for x in v], np.float32)) for k, v in vs.items()}


def zscore(x, mean, std):
    x = np.nan_to_num(x.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    return (x - mean) / std


def decode(args):
    src, a, b, tmp, test, keep_path, extra, norm_extra = args
    vs = variables(extra)
    npar = norm_params(vs, norm_extra)
    out, stats = {}, {}
    # Apply the resampling mask during chunk decoding so rejected jets are neither normalized nor written to disk.
    m = np.ones(b - a, bool) if keep_path is None else np.load(keep_path, mmap_mode="r")[a:b].astype(bool)
    out["src_idx"] = np.arange(a, b, dtype=np.int64)[m]
    with h5py.File(src, "r") as f:
        jf = list(dict.fromkeys(vs["jets"] + ["flavour_label", "ptFromTruthJet", "DSID", "eventNumber", "pt", "eta"] + ([] if test else [W])))
        if test:
            jf += SCORES
        j = f["jets"].fields(jf)[a:b][m]
        out["jet_x"] = zscore(s2u(j[vs["jets"]], dtype=np.float32), *npar["jets"])
        out["flavour"] = j["flavour_label"].astype(np.int8)
        out["pt_target"] = j["ptFromTruthJet"].astype(np.float32) / j["pt_btagJes"].astype(np.float32)
        out["dsid"] = j["DSID"].astype(np.int32)
        out["event"] = j["eventNumber"].astype(np.int64)
        out["pt"] = j["pt"].astype(np.float32)
        out["eta"] = j["eta"].astype(np.float32)
        out["weight"] = (np.ones(b - a, np.float32) if test else j[W].astype(np.float32))
        if test:
            sc = [s2u(j[SCORES], dtype=np.float32)]
            sc += [f[n][a:b][m].astype(np.float32)[:, None] for n in TN25]
            out["scores"] = np.concatenate(sc, 1)
        counts = []
        for s, short in STREAMS.items():
            fields = vs[s] + ["valid"] + (["ftagTruthOriginLabel", "ftagTruthVertexIndex"] if s == "tracks" else [])
            x = f[s].fields(fields)[a:b][m]
            v = x["valid"]
            n = v.sum(1)
            assert (v == (np.arange(v.shape[1])[None] < n[:, None])).all(), f"{s} not left-packed in [{a},{b})"
            counts.append(n.astype(np.uint8))
            xv = x[v]
            raw = s2u(xv[vs[s]], dtype=np.float32)
            stats[f"{short}_nonfinite"] = int((~np.isfinite(raw)).sum())
            z = zscore(raw, *npar[s])
            stats[f"{short}_absmax"] = float(np.abs(z).max()) if len(z) else 0.0
            out[short] = z.astype(np.float16)
            if s == "tracks":
                o, vi = xv["ftagTruthOriginLabel"], xv["ftagTruthVertexIndex"]
                stats["origin_min"], stats["origin_max"] = int(o.min()), int(o.max())
                stats["vtx_min"], stats["vtx_max"] = int(vi.min()), int(vi.max())
                out["trk_origin"] = o.astype(np.int8)
                out["trk_vtx"] = vi.astype(np.int16)
        out["counts"] = np.stack(counts, 1)
    stats["jet_x_absmax"] = float(np.abs(out["jet_x"]).max())
    d = Path(tmp) / f"{a:012d}"
    d.mkdir(parents=True, exist_ok=True)
    for k, v in out.items():
        np.save(d / f"{k}.npy", v)
    return a, b, stats


def gather(args):
    out, src, lo, hi, perm_path, keys_jet, keys_tok = args
    perm = np.load(perm_path, mmap_mode="r")[lo:hi]
    sidx = np.asarray(perm)
    for k in keys_jet:
        s = np.load(Path(src) / f"{k}.npy", mmap_mode="r")
        o = np.load(Path(out) / f"{k}.npy", mmap_mode="r+")
        o[lo:hi] = s[sidx]
        o.flush()
    for short, ks in keys_tok.items():
        soff = np.load(Path(src) / f"{short}_off.npy", mmap_mode="r")
        doff = np.load(Path(out) / f"{short}_off.npy", mmap_mode="r")
        st, en = np.asarray(soff[sidx]), np.asarray(soff[sidx + 1])
        ln = en - st
        idx = np.repeat(st - np.concatenate([[0], np.cumsum(ln)[:-1]]), ln) + np.arange(ln.sum())
        d0, d1 = int(doff[lo]), int(doff[hi])
        assert d1 - d0 == len(idx)
        for k in ks:
            s = np.load(Path(src) / f"{k}.npy", mmap_mode="r")
            o = np.load(Path(out) / f"{k}.npy", mmap_mode="r+")
            o[d0:d1] = s[idx]
            o.flush()
    return lo, hi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--stop", type=int, default=-1)
    ap.add_argument("--permute", action="store_true")
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--nproc", type=int, default=24)
    ap.add_argument("--resample", default="", help="resampling config (tagger.resample): keep only the accepted jets")
    ap.add_argument("--extra", default="", help="YAML of extra input variables per stream, appended after the config's")
    ap.add_argument("--norm_extra", default="", help="norm_dict-style YAML for variables the release's norm_dict lacks")
    a = ap.parse_args()
    if a.resample and a.test:
        raise ValueError("--resample needs the training weight, which test files do not carry")
    t0 = time.time()
    out = Path(a.out)
    tmp = Path(str(out) + ".tmp")
    for d in (out, tmp):
        if d.exists():
            shutil.rmtree(d)
    tmp.mkdir(parents=True)
    with h5py.File(a.src, "r") as f:
        n_src = f["jets"].shape[0]
        stop = n_src if a.stop < 0 else a.stop
        keep_path = None
        if a.resample:
            rcfg = ResampleConfig.load(a.resample)
            jw = f["jets"].fields([W, "flavour_label"])[a.start:stop]
            keep = np.zeros(stop, bool)
            keep[a.start:stop] = accept(jw[W], jw["flavour_label"], rcfg, a.seed)
            keep_path = tmp / "keep.npy"
            np.save(keep_path, keep)
    bounds = list(range(a.start, stop, CHUNK)) + [stop]
    jobs = [(a.src, lo, hi, str(tmp), a.test, keep_path and str(keep_path), a.extra, a.norm_extra) for lo, hi in zip(bounds[:-1], bounds[1:])]
    stats = []
    with Pool(a.nproc) as p:
        for i, (lo, hi, st) in enumerate(p.imap(decode, jobs)):
            stats.append(st)
    t1 = time.time()
    chunks = sorted(c for c in tmp.iterdir() if c.is_dir())
    keys = [x.stem for x in chunks[0].iterdir()]
    tok_keys = {"trk": ["trk", "trk_origin", "trk_vtx"], "flow": ["flow"], "el": ["el"]}
    tok_all = sum(tok_keys.values(), [])
    jet_keys = [k for k in keys if k not in tok_all]
    srcd = tmp / "src"
    srcd.mkdir()
    vlo, vhi = min(s["vtx_min"] for s in stats), max(s["vtx_max"] for s in stats)
    for k in keys:
        parts = [np.load(c / f"{k}.npy", mmap_mode="r") for c in chunks]
        shape = (sum(len(x) for x in parts), *parts[0].shape[1:])
        dt = (np.int8 if -128 <= vlo and vhi <= 127 else np.int16) if k == "trk_vtx" else parts[0].dtype
        o = np.lib.format.open_memmap(srcd / f"{k}.npy", mode="w+", dtype=dt, shape=shape)
        i = 0
        for x in parts:
            o[i:i + len(x)] = x
            i += len(x)
        o.flush()
        del o
    for c in chunks:
        shutil.rmtree(c)
    counts = np.load(srcd / "counts.npy")
    for si, short in enumerate(["trk", "flow", "el"]):
        np.save(srcd / f"{short}_off.npy", np.concatenate([[0], np.cumsum(counts[:, si], dtype=np.int64)]))
    n = len(counts)
    t2 = time.time()
    out.mkdir(parents=True)
    perm = np.random.default_rng(a.seed).permutation(n).astype(np.int64) if a.permute else np.arange(n, dtype=np.int64)
    n_out = n
    np.save(tmp / "perm.npy", perm)
    pc = counts[perm]
    n_tok_out = {short: int(pc[:, si].sum()) for si, short in enumerate(["trk", "flow", "el"])}
    for si, short in enumerate(["trk", "flow", "el"]):
        np.save(out / f"{short}_off.npy", np.concatenate([[0], np.cumsum(pc[:, si], dtype=np.int64)]))
    del pc
    for k in jet_keys:
        s = np.load(srcd / f"{k}.npy", mmap_mode="r")
        np.lib.format.open_memmap(out / f"{k}.npy", mode="w+", dtype=s.dtype, shape=(n_out, *s.shape[1:])).flush()
    for short, ks in tok_keys.items():
        for k in ks:
            s = np.load(srcd / f"{k}.npy", mmap_mode="r")
            np.lib.format.open_memmap(out / f"{k}.npy", mode="w+", dtype=s.dtype, shape=(n_tok_out[short], *s.shape[1:])).flush()
    blk = 250000
    gj = [(str(out), str(srcd), lo, min(lo + blk, n_out), str(tmp / "perm.npy"), jet_keys, tok_keys) for lo in range(0, n_out, blk)]
    with Pool(min(a.nproc, 16)) as p:
        list(p.imap_unordered(gather, gj))
    t3 = time.time()
    vs = variables(a.extra)
    agg = {k: (max(s[k] for s in stats) if "max" in k else min(s[k] for s in stats) if "min" in k else sum(s[k] for s in stats)) for k in stats[0]}
    meta = {"source": a.src, "start": a.start, "stop": stop, "n_jets": n_out, "permuted": a.permute, "seed": a.seed if a.permute else None,
            "n_tokens": n_tok_out,
            "resample": ({"config": str(a.resample), "clip": rcfg.clip, "seed": a.seed, "n_source": stop - a.start, "accepted": n_out}
                         if a.resample else None),
            "variables": vs, "norm_dict": str(NORM), "scores": SCORES + TN25 if a.test else [], "stats": agg,
            "bytes": sum(f.stat().st_size for f in out.iterdir()),
            "time_s": {"decode": t1 - t0, "concat": t2 - t1, "permute_gather": t3 - t2, "total": t3 - t0}}
    meta["bytes_per_jet"] = meta["bytes"] / n_out
    meta["jets_per_s"] = (stop - a.start) / (t3 - t0)
    meta["decode_jets_per_s"] = (stop - a.start) / (t1 - t0)
    json.dump(meta, open(out / "meta.json", "w"), indent=1)
    shutil.rmtree(tmp)
    print(json.dumps({k: meta[k] for k in ["n_jets", "n_tokens", "bytes", "bytes_per_jet", "jets_per_s", "decode_jets_per_s", "time_s", "stats"]}))


if __name__ == "__main__":
    main()
