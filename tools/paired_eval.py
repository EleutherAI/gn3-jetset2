import argparse
import json
import math
import statistics as st
from pathlib import Path

import torch

from tagger.data import exact_batch
from tagger.train import Cfg, build_net
from tools.rejection import remapped

BATCH, N_JETS = 2000, 490_000  # 245 batches of 2000 jets cover the 490,000 validation jets that training used.


def _losses(run: Path, remap: list[tuple[str, ...]]) -> tuple[list[dict[str, float]], Path]:
    summ = json.loads((run / "summary.json").read_text())
    cfg = Cfg(**remapped(summ["config"], remap))
    net = build_net(cfg)
    net.load_state_dict(torch.load(run / f"ckpt_step{summ['steps']}.pt", map_location="cpu", weights_only=False)["model"])
    net = net.cuda().eval()
    split = Path(cfg.data_dir) / cfg.val
    out = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for i0 in range(0, N_JETS, BATCH):
            b, _ = exact_batch(split, i0, i0 + BATCH, R=cfg.registers, device="cuda")
            _, L = net({k: (v.cuda() if torch.is_tensor(v) else v) for k, v in b.items()})
            out.append({k: float(L[k]) for k in net.task_names + ["loss"]})
    return out, split


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("ref")
    ap.add_argument("cand")
    ap.add_argument("out")
    ap.add_argument("--remap", default="", help="OLD=NEW,...: path prefixes to rewrite in the runs' saved configs")
    a = ap.parse_args()
    remap = [tuple(x.split("=", 1)) for x in filter(None, a.remap.split(","))]
    ref, s1 = _losses(Path(a.ref), remap)
    cand, s2 = _losses(Path(a.cand), remap)
    if s1 != s2:
        raise ValueError(f"the runs validate on different splits: {s1} and {s2}")
    res = {"ref": a.ref, "cand": a.cand, "batches": len(ref), "jets_per_batch": BATCH, "split": str(s1), "tasks": {}}
    for k in ref[0]:
        d = [r[k] - c[k] for r, c in zip(ref, cand)]
        mean_ref = st.mean(r[k] for r in ref)
        se = st.stdev(d) / math.sqrt(len(d))
        res["tasks"][k] = {"ref": mean_ref, "cand": st.mean(c[k] for c in cand), "gain": st.mean(d), "se": se,
                           "rel_gain": st.mean(d) / mean_ref, "gain_over_se": st.mean(d) / se}
        print(f"{k:22s} ref {mean_ref:.5f}  gain {st.mean(d):+.5f} ({st.mean(d) / mean_ref:+.2%})  SE {se:.5f}  "
              f"gain/SE {st.mean(d) / se:+.1f}", flush=True)
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
