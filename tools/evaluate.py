import argparse, json, sys, time
import h5py, numpy as np

CLS6 = ["pb", "pc", "ps", "pud", "pg", "ptau"]
WPS = (0.70, 0.77, 0.85)
BKG = {"light": (2, 3, 4), "c": (1,), "tau": (5,)}


def read_labels(files):
    cols = ["flavour_label", "pt", "eta"]
    parts = []
    for f in files:
        with h5py.File(f, "r") as h:
            parts.append(h["jets"].fields(cols)[:])
    j = np.concatenate(parts)
    return {c: j[c] for c in cols}


def read_probs(files, spec, labels_files):
    kind, rest = spec.split(":", 1)
    out = {}
    if kind == "jets":
        srcs, prefix, ds = labels_files, rest, None
    elif kind == "flat":
        srcs, prefix, ds = labels_files, rest, "flat"
    elif kind == "file":
        paths, prefix = rest.rsplit(":", 1)
        srcs, ds = paths.split(","), None
    for f in srcs:
        with h5py.File(f, "r") as h:
            if ds == "flat":
                names = [n for n in CLS6 + ["pu"] if f"{prefix}_{n}" in h]
                d = {n: h[f"{prefix}_{n}"][:] for n in names}
            else:
                avail = set(h["jets"].dtype.names)
                names = [n for n in CLS6 + ["pu"] if f"{prefix}_{n}" in avail]
                arr = h["jets"].fields([f"{prefix}_{n}" for n in names])[:]
                d = {n: arr[f"{prefix}_{n}"] for n in names}
        for n, v in d.items():
            out.setdefault(n, []).append(v.astype(np.float64))
    p = {n: np.concatenate(v) for n, v in out.items()}
    six = all(n in p for n in ["ps", "pud", "pg"])
    if six:
        p["plight"] = p["ps"] + p["pud"] + p["pg"]
    else:
        p["plight"] = p["pu"]
    return p, six


def disc(p, fc, ftau):
    return np.log(p["pb"] / (fc * p["pc"] + ftau * p["ptau"] + (1 - fc - ftau) * p["plight"]))


def wquantile_cut(db_sorted_desc, w, eff):
    c = np.cumsum(w)
    k = np.searchsorted(c, eff * c[-1])
    return db_sorted_desc[min(k, len(db_sorted_desc) - 1)]


def rejections(d, fl, w=None):
    out = {}
    b = fl == 0
    db = d[b]
    o = np.argsort(-db, kind="stable")
    dbs = db[o]
    wb = np.ones(len(dbs)) if w is None else w[b][o]
    cuts = {e: wquantile_cut(dbs, wb, e) for e in WPS}
    for name, cl in BKG.items():
        m = np.isin(fl, cl)
        dk = d[m]
        wk = np.ones(len(dk)) if w is None else w[m]
        for e, cut in cuts.items():
            eff = wk[dk > cut].sum() / wk.sum()
            out[(name, e)] = 1 / eff if eff > 0 else np.inf
    return out, cuts


ROC_EFF = np.round(np.arange(0.40, 1.0, 0.01), 2)


def roc(d, fl, effs=ROC_EFF):
    dbs = np.sort(d[fl == 0])[::-1]
    cuts = np.array([wquantile_cut(dbs, np.ones(len(dbs)), e) for e in effs])
    out = {"b_eff": [float(e) for e in effs]}
    for name, cl in BKG.items():
        dk = np.sort(d[np.isin(fl, cl)])
        n_pass = len(dk) - np.searchsorted(dk, cuts, side="right")
        out[name] = [float(len(dk) / n) if n > 0 else float("inf") for n in n_pass]
    return out


def ce(p, fl, six):
    eps = 1e-7
    if six:
        P = np.stack([p[n] for n in CLS6], 1)
        P = P / P.sum(1, keepdims=True)
        l6 = -np.log(np.clip(P[np.arange(len(fl)), fl], eps, None))
    else:
        l6 = None
    P4 = np.stack([p["pb"], p["pc"], p["plight"], p["ptau"]], 1)
    s = P4.sum(1, keepdims=True)
    P4 = P4 / s
    y4 = np.select([fl == 0, fl == 1, fl == 5], [0, 1, 3], 2)
    pt4 = P4[np.arange(len(fl)), y4]
    l4 = -np.log(np.clip(pt4, eps, None))
    r = {"ce4": l4.mean(), "ce4_se": l4.std() / np.sqrt(len(l4)), "clip_frac4": float(np.mean(pt4 < eps)),
         "prob_sum_min": float(s.min()), "prob_sum_max": float(s.max())}
    if l6 is not None:
        r.update({"ce6": l6.mean(), "ce6_se": l6.std() / np.sqrt(len(l6))})
    return r


def evaluate(p, six, lab, sel, fc, ftau, nboot, seed):
    fl = lab["flavour_label"][sel].astype(np.int64)
    pp = {k: v[sel] for k, v in p.items()}
    d = disc(pp, fc, ftau)
    rej, cuts = rejections(d, fl)
    rng = np.random.default_rng(seed)
    boots = {k: [] for k in rej}
    for _ in range(nboot):
        w = rng.poisson(1.0, len(fl)).astype(np.float64)
        rb, _ = rejections(d, fl, w)
        for k, v in rb.items():
            boots[k].append(v)
    nbk = {name: int(np.isin(fl, cl).sum()) for name, cl in BKG.items()}
    res = {"n_jets": int(len(fl)), "n_b": int((fl == 0).sum()), "n_bkg": nbk, "cuts": {str(e): float(c) for e, c in cuts.items()}, "rej": {}}
    for (name, e), r in rej.items():
        eps_ = 1 / r
        binom = r * np.sqrt((1 - eps_) / (eps_ * nbk[name]))
        res["rej"][f"{name}@{int(e * 100)}"] = {"R": float(r), "boot_std": float(np.std(boots[(name, e)], ddof=1)) if nboot > 1 else None, "binom_std": float(binom)}
    res.update({k: float(v) for k, v in ce(pp, fl, six).items()})
    res["roc"] = roc(d, fl)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", nargs="+", required=True)
    ap.add_argument("--tagger", nargs="+", required=True, help="NAME=jets:PREFIX | NAME=flat:PREFIX | NAME=file:PATH[,PATH]:PREFIX")
    ap.add_argument("--fc", type=float, default=0.2)
    ap.add_argument("--ftau", type=float, default=0.1)
    ap.add_argument("--boot", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ptmin", type=float, default=None, help="GeV, calibrated jet pt")
    ap.add_argument("--ptmax", type=float, default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t0 = time.time()
    lab = read_labels(a.labels)
    pt = lab["pt"] / 1e3
    sel = np.ones(len(pt), bool)
    if a.ptmin is not None:
        sel &= pt > a.ptmin
    if a.ptmax is not None:
        sel &= pt < a.ptmax
    out = {"labels": a.labels, "fc": a.fc, "ftau": a.ftau, "boot": a.boot, "ptmin": a.ptmin, "ptmax": a.ptmax, "taggers": {}}
    for t in a.tagger:
        name, spec = t.split("=", 1)
        p, six = read_probs(None, spec, a.labels)
        assert len(p["pb"]) == len(pt), f"{name}: {len(p['pb'])} preds vs {len(pt)} labels"
        out["taggers"][name] = {"six_class": six, **evaluate(p, six, lab, sel, a.fc, a.ftau, a.boot, a.seed)}
        print(name, json.dumps(out["taggers"][name]["rej"]), f"ce4={out['taggers'][name]['ce4']:.5f}", f"{time.time() - t0:.0f}s", flush=True)
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
