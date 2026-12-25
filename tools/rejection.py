import importlib.util
import json
import math
import statistics as st
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
TTBAR = (410470, 410471, 601229, 601230, 601237, 601589)  # Dataset IDs (DSID) of JetSet2's top-quark pair (ttbar) samples.
MICRO = 2000


def evaluate_module() -> ModuleType:
    spec = importlib.util.spec_from_file_location("evaluate", REPO / "tools/evaluate.py")
    assert spec is not None and spec.loader is not None
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def remapped(cfg: dict, remap: list[tuple[str, ...]]) -> dict:
    out = dict(cfg)
    for k, v in cfg.items():
        for old, new in remap:
            if isinstance(v, str) and v.startswith(old):
                out[k] = new + v[len(old):]
    return out


def _predict(run: Path, split: Path, config: dict) -> np.ndarray:
    f = run / "preds_val.npy"
    if f.exists():
        return np.load(f)
    from tagger.data import exact_batch
    from tagger.train import Cfg, build_net

    summ = json.loads((run / "summary.json").read_text())
    cfg = Cfg(**config)
    net = build_net(cfg)
    net.load_state_dict(torch.load(run / f"ckpt_step{summ['steps']}.pt", map_location="cpu", weights_only=False)["model"])
    net = net.float().eval().cuda()
    n = len(np.load(split / "flavour.npy", mmap_mode="r"))
    p = np.zeros((n, 6), np.float32)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for i0 in range(0, n, MICRO):
            i1 = min(i0 + MICRO, n)
            b, _ = exact_batch(split, i0, i1, R=cfg.registers, device="cuda")
            o, _ = net({k: (v.cuda() if torch.is_tensor(v) else v) for k, v in b.items()}, compute_loss=False)
            p[i0:i1] = torch.softmax(o["jets_classification"].float(), -1).cpu().numpy()
    np.save(f, p)
    return p


def rejections(ev: ModuleType, split: Path, p: np.ndarray) -> dict[str, float]:
    fl = np.load(split / "flavour.npy").astype(np.int64)
    pt = np.load(split / "pt.npy") / 1e3
    sel = np.isin(np.load(split / "dsid.npy"), TTBAR) & (pt > 20) & (pt < 250)
    probs = {c: p[sel, k].astype(np.float64) for k, c in enumerate(ev.CLS6)}
    probs["plight"] = probs["ps"] + probs["pud"] + probs["pg"]
    rej, _ = ev.rejections(ev.disc(probs, 0.2, 0.1), fl[sel])
    return {f"{name}@{int(e * 100)}": float(r) for (name, e), r in rej.items()}


def main() -> None:
    args = sys.argv[1:]
    opts = {"--base": "base", "--remap": ""}
    for o in opts:
        if o in args:
            i = args.index(o)
            opts[o] = args[i + 1]
            del args[i:i + 2]
    ref = opts["--base"]
    remap = [tuple(x.split("=", 1)) for x in filter(None, opts["--remap"].split(","))]
    d, out = Path(args[0]), Path(args[1])
    cands, seeds = [c for c in args[2].split(",") if c], [int(x) for x in args[3].split(":")]
    ev = evaluate_module()
    runs = {}
    for name in [f"{ref}_s{s}" for s in seeds] + [f"{c}_s{s}" for c in cands for s in seeds]:
        cfg = remapped(json.loads((d / name / "summary.json").read_text())["config"], remap)
        split = Path(cfg["data_dir"]) / cfg["val"]
        runs[name] = rejections(ev, split, _predict(d / name, split, cfg))
        print(name, {k: round(v, 1) for k, v in runs[name].items()}, flush=True)
    res: dict = {"reference": ref, "seeds": seeds, "runs": runs, "paired": {}}
    for c in cands:
        res["paired"][c] = {}
        for k in ("light@77", "c@77"):
            diffs = [runs[f"{c}_s{s}"][k] / runs[f"{ref}_s{s}"][k] - 1 for s in seeds]
            m, se = st.mean(diffs), (st.stdev(diffs) / math.sqrt(len(diffs)) if len(diffs) > 1 else float("nan"))
            res["paired"][c][k] = {"mean_rel_gain": m, "se": se, "diffs": diffs}
            print(f"{c} {k}: {m:+.2%} ± {se:.2%} (paired SE)", flush=True)
    out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
