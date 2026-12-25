import argparse
import copy
import importlib.util
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

TASKS = ("jets_classification", "track_origin", "track_vertexing", "jet_pt_regression", "loss")
LRS = {"initial": 2e-8, "max": 1e-4, "end": 2e-6, "pct_start": 0.01, "weight_decay": 1e-5}  # Learning-rate schedule and weight decay from salt's GN3EPCLV01 config.


def _skip(reason: str) -> None:
    print(f"skipped: {reason}", file=sys.stderr)
    sys.exit(0)


def _optimizer(params: Any, total: int) -> tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.OneCycleLR]:
    opt = torch.optim.AdamW(params, lr=LRS["initial"], weight_decay=LRS["weight_decay"])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LRS["max"], total_steps=total, div_factor=LRS["max"] / LRS["initial"],
                                                final_div_factor=LRS["initial"] / LRS["end"], pct_start=LRS["pct_start"], cycle_momentum=True)
    return opt, sched


def _param_rel(a: torch.nn.Module, b: torch.nn.Module, prefix_a: str = "", prefix_b: str = "") -> float:
    pa = {n[len(prefix_a):]: p for n, p in a.named_parameters() if n.startswith(prefix_a)}
    pb = {n[len(prefix_b):]: p for n, p in b.named_parameters() if n.startswith(prefix_b)}
    num = sum(((pa[k].double() - pb[k].double()) ** 2).sum() for k in pb)
    den = sum((pb[k].double() ** 2).sum() for k in pb)
    return float((num / den).sqrt())


def _salt_losses(mw: Any, x: dict, m: dict, l: dict) -> dict:
    with torch.autocast("cuda", dtype=torch.bfloat16):
        _, loss = mw({k: v.clone() for k, v in x.items()}, m, l)
        loss["loss"] = mw.total_loss(loss)
    return loss


def _to(dev: str, x: dict, m: dict, l: dict) -> tuple[dict, dict, dict]:
    return ({k: v.to(dev) for k, v in x.items()}, {k: v.to(dev) for k, v in m.items()},
            {k: {kk: vv.to(dev) for kk, vv in v.items()} for k, v in l.items()})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("train_h5")
    ap.add_argument("train_packed")
    ap.add_argument("val_h5")
    ap.add_argument("val_packed")
    ap.add_argument("out")
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--micro", type=int, default=1000)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--val_jets", type=int, default=200_000)
    a = ap.parse_args()
    if importlib.util.find_spec("salt") is None:
        _skip("salt is not installed (README, Environment, gives the commands that install it)")
    for p in (a.train_h5, a.train_packed, a.val_h5, a.val_packed):
        if not Path(p).exists():
            _skip(f"{p} does not exist (README, Parity with Salt, gives the commands that build it from JetSet2)")
    if not torch.cuda.is_available():
        _skip("no CUDA GPU: salt and the port train under bf16 autocast on a GPU")
    os.environ.setdefault("COMET_API_KEY", "")
    from tagger.convert import JETSET2
    from tagger.data import Loader, Shard, assemble, pad_block, to_torch
    from tagger.model import Tagger
    from tagger.salt_ref import build, dataset

    torch.manual_seed(0)
    dev = "cuda"
    td = JETSET2 / "training"
    cli = build(overrides=[f"--data.norm_dict={td}/norm_dict.yaml", f"--data.class_dict={td}/class_dict.yaml",
                           f"--data.train_file={a.train_h5}", f"--data.val_file={a.train_h5}"])
    salt = cli.model.float().train().to(dev)
    salt.model.encoder.set_backend("flash-varlen")
    cd = yaml.safe_load(open(td / "class_dict.yaml"))
    ours = Tagger(jet_cw=cd["jets"]["flavour_label"], origin_cw=cd["tracks"]["ftagTruthOriginLabel"]).float().train()
    ours.load_state_dict({k[len("model."):]: v for k, v in salt.state_dict().items()
                          if k.startswith("model.") and not k.endswith("loss.weight") and "register_mask" not in k}, strict=False)
    ours.to(dev)
    # Build a perturbed salt copy as the reference for bf16 rounding noise.
    noisy = copy.deepcopy(salt)
    noisy.trainer = cli.trainer  # Reattach the Lightning trainer reference because deepcopy clears it and total_loss reads it.
    g = torch.Generator(device=dev).manual_seed(1)
    with torch.no_grad():
        for p in noisy.parameters():
            p.mul_(1 + 2**-9 * torch.randn(p.shape, generator=g, device=dev))
    models = {"salt": salt, "ours": ours, "salt_perturbed": noisy}
    opts = {k: _optimizer(mdl.parameters(), a.steps) for k, mdl in models.items()}
    caps: dict[str, dict[str, int]] = {}

    def port_batch(pk: str, i0: int) -> dict:
        if pk not in caps:
            caps[pk] = Loader([pk], a.micro, "cpu", shuffle=False).caps
        t = to_torch(pad_block(Shard(pk).read(i0, i0 + a.micro), caps[pk]))
        t["ix"] = assemble(t["counts"], caps[pk], 8, torch.device(dev))
        return {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in t.items()}

    ds = dataset(cli, a.train_h5)
    log: list[dict[str, Any]] = []
    t0 = time.time()
    for step in range(a.steps):
        rec: dict[str, Any] = {k: {t: 0.0 for t in TASKS} for k in models}
        for i in range(a.accum):
            i0 = (step * a.accum + i) * a.micro
            x, m, l = _to(dev, *ds[np.s_[i0:i0 + a.micro]])
            for name in ("salt", "salt_perturbed"):
                loss = _salt_losses(models[name], x, m, l)
                (loss["loss"] / a.accum).backward()
                for t in TASKS:
                    rec[name][t] += loss[t].item() / a.accum
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _, L = ours(port_batch(a.train_packed, i0))
            (L["loss"] / a.accum).backward()
            for t in TASKS:
                rec["ours"][t] += L[t].item() / a.accum
        for opt, sched in opts.values():
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
        rec["step"], rec["lr"] = step, opts["salt"][1].get_last_lr()[0]
        if step % 25 == 0 or step == a.steps - 1:
            rec["param_rel_ours"] = _param_rel(ours, salt, "", "model.")
            rec["param_rel_perturbed"] = _param_rel(noisy, salt, "model.", "model.")
            print(f"step {step:4d} salt {rec['salt']['loss']:.5f} ours {rec['ours']['loss']:.5f} perturbed {rec['salt_perturbed']['loss']:.5f} "
                  f"parameter distance from salt: ours {rec['param_rel_ours']:.2e} perturbed {rec['param_rel_perturbed']:.2e} "
                  f"{time.time() - t0:.0f} s", flush=True)
        log.append(rec)

    vds = dataset(cli, a.val_h5)
    sums = {k: {t: 0.0 for t in TASKS} for k in models}
    nb = 0
    for mdl in models.values():
        mdl.eval()
    with torch.no_grad():
        for i0 in range(0, a.val_jets - a.micro + 1, a.micro):
            x, m, l = _to(dev, *vds[np.s_[i0:i0 + a.micro]])
            for name in ("salt", "salt_perturbed"):
                loss = _salt_losses(models[name], x, m, l)
                for t in TASKS:
                    sums[name][t] += loss[t].item()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _, L = ours(port_batch(a.val_packed, i0))
            for t in TASKS:
                sums["ours"][t] += L[t].item()
            nb += 1
    val = {k: {t: v / nb for t, v in d.items()} for k, d in sums.items()}
    res = {"steps": a.steps, "micro": a.micro, "accum": a.accum, "jets": a.steps * a.accum * a.micro, "gpu": torch.cuda.get_device_name(),
           "seconds": time.time() - t0, "val_jets": nb * a.micro, "val": val, "log": log}
    Path(a.out).write_text(json.dumps(res, indent=1) + "\n")
    print(f"final validation on {nb * a.micro} jets, relative to salt:")
    for t in TASKS:
        print(f"  {t:20s} ours {val['ours'][t] / val['salt'][t] - 1:+.3%}  perturbed salt {val['salt_perturbed'][t] / val['salt'][t] - 1:+.3%}")


if __name__ == "__main__":
    main()
