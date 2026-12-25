import argparse
import json
from pathlib import Path

import numpy as np
import torch

from tagger.data import exact_batch
from tagger.train import Cfg, build_net
from tools.rejection import evaluate_module, rejections, remapped

REPO = Path(__file__).resolve().parents[1]
SPLIT = REPO / "data/packed/val_197_1M_rs"
EMA = "0.999"  # Evaluate only the report's 0.999 EMA decay, as 0.9999 differs by about 0.01% in total loss.
BATCH = 2000


def _predict(net: torch.nn.Module, registers: int, split: Path) -> np.ndarray:
    n = len(np.load(split / "flavour.npy", mmap_mode="r"))
    p = np.zeros((n, 6), np.float32)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for i0 in range(0, n, BATCH):
            b, _ = exact_batch(split, i0, min(i0 + BATCH, n), R=registers, device="cuda")
            o, _ = net({kk: (v.cuda() if torch.is_tensor(v) else v) for kk, v in b.items()}, compute_loss=False)
            p[i0 : i0 + BATCH] = torch.softmax(o["jets_classification"].float(), -1).cpu().numpy()
    return p


def _ema_losses(run: Path) -> dict[str, float]:
    out = {}
    for line in (run / "log.jsonl").read_text().splitlines():
        if '"val_ema/loss"' in line:
            r = json.loads(line)
            out[str(r["ema_decay"])] = r["val_ema/loss"]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("cache")
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--split", default=str(SPLIT))
    ap.add_argument("--runs_dir", default=str(REPO / "runs"))
    ap.add_argument("--remap", default="", help="OLD=NEW,...: path prefixes to rewrite in the runs' saved configs")
    ap.add_argument("--mem_frac", type=float, default=0.0, help="cap this process at this fraction of the GPU memory")
    a = ap.parse_args()
    remap = [tuple(x.split("=", 1)) for x in filter(None, a.remap.split(","))]
    split = Path(a.split)
    if a.mem_frac:
        torch.cuda.set_per_process_memory_fraction(a.mem_frac)
    cache = Path(a.cache)
    cache.mkdir(parents=True, exist_ok=True)
    plan = json.loads((REPO / "configs/suite_plan.json").read_text())["runs"]
    ev = evaluate_module()
    rows = []
    for name in a.runs:
        run = Path(a.runs_dir) / name
        summ = json.loads((run / "summary.json").read_text())
        # Point cfg to the evaluated split so build_net reads input widths even when the run's saved validation split is absent.
        # Any run trained with different input columns fails in load_state_dict.
        cfg = Cfg(**{**remapped(summ["config"], remap), "data_dir": str(split.parent), "val": split.name})
        ck = torch.load(run / f"ckpt_step{summ['steps']}.pt", map_location="cpu", weights_only=False)
        jets = summ["steps"] * cfg.micro * cfg.accum
        base = {
            "run": name,
            "params": summ["params"],
            "jets": jets,
            "flop": jets * plan[name]["gflop_per_jet"] * 1e9,
            "layers": cfg.layers,
            "width": cfg.dim,
            "optimizer": cfg.optimizer,
        }
        variants = [("final", ck["model"], summ["final_val"]["loss"])]
        emas = _ema_losses(run)
        for d, tensors in ck.get("ema", {}).items():
            if d != EMA:
                continue
            net = build_net(cfg)
            sd = dict(zip([k for k, _ in net.named_parameters()], tensors, strict=True))
            full = {**ck["model"], **{k: v.to(ck["model"][k].dtype) for k, v in sd.items()}}
            variants.append((f"ema{d.split('.')[1]}", full, emas.get(d, float("nan"))))
        for tag, state, loss in variants:
            f = cache / f"{name}_{tag}.npy"
            if f.exists():
                p = np.load(f)
            else:
                net = build_net(cfg)
                net.load_state_dict(state)
                p = _predict(net.float().eval().cuda(), cfg.registers, split)
                np.save(f, p)
                del net
                torch.cuda.empty_cache()
            rej = rejections(ev, split, p)
            rows.append(
                {
                    **base,
                    "weights": tag,
                    "loss": loss,
                    **{k: rej[k] for k in ("light@70", "light@77", "c@70", "c@77")},
                }
            )
            print(
                f"{name:15s} {tag:8s} loss {loss:.5f}  light@70 {rej['light@70']:7.1f} light@77 {rej['light@77']:6.1f}  "
                f"c@70 {rej['c@70']:5.2f} c@77 {rej['c@77']:5.2f}",
                flush=True,
            )
            Path(a.out).write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
