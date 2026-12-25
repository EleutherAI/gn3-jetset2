import argparse
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
TASKS = ["jets_classification", "track_origin", "track_vertexing", "jet_pt_regression", "loss"]


def _rel(a: torch.Tensor, b: torch.Tensor) -> tuple[float, float, float]:
    d = (a - b).abs().max().item()
    s = b.abs().max().item()
    return d / s if s > 0 else d, d, (a - b).norm().item() / max(b.norm().item(), 1e-30)


def _compare(ours, mw, out, loss_o, preds_s, loss_s, track_mask) -> dict:
    rows = []
    for k in TASKS:
        a, s_ = loss_o[k].detach().double(), loss_s[k].detach().double()
        rows.append({"quantity": k, "salt": s_.item(), "ours": a.item(), "abs": abs(a - s_).item(), "rel": abs(a - s_).item() / abs(s_).item()})
    sp = dict(mw.named_parameters())
    grads = []
    for name, p in ours.named_parameters():
        g_s, g_o = sp["model." + name].grad, p.grad
        assert g_s is not None and g_o is not None, name
        r, d, nr = _rel(g_o.double(), g_s.double())
        grads.append({"param": name, "numel": p.numel(), "max_rel": r, "max_abs": d, "norm_rel": nr, "grad_absmax": g_s.abs().max().item()})
    grads.sort(key=lambda g: -g["max_rel"])
    gmax = max(g["grad_absmax"] for g in grads)
    # Exclude tensors whose true gradient is zero, such as the shift-invariant pooling gate bias, because rounding noise has no valid reference scale.
    gated = [g for g in grads if g["grad_absmax"] >= 1e-7 * gmax]
    preds = {"jets_classification": _rel(out["jets_classification"].detach().double(), preds_s["jets"]["jets_classification"].detach().double())[0],
             "track_origin": _rel(out["track_origin"].detach().double(), preds_s["tracks"]["track_origin"].detach().double()[~track_mask])[0],
             "track_vertexing": _rel(out["track_vertexing"].detach().double(), preds_s["tracks"]["track_vertexing"].detach().double())[0],
             "jet_pt_regression": _rel(out["jet_pt_regression"].detach().double(), preds_s["jets"]["jet_pt_regression"].detach().double())[0]}
    return {"losses": rows, "pred_max_rel": preds, "grad_max_rel_gated": max(g["max_rel"] for g in gated),
            "grad_norm_rel_gated": max(g["norm_rel"] for g in gated), "n_param_tensors": len(grads), "n_gated": len(gated),
            "worst_grads": gated[:6], "all_grads": grads}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jets", type=int, default=512)
    ap.add_argument("--seed", type=int, default=1, help="seed of the synthetic jets")
    ap.add_argument("--out", default="", help="JSON file for every loss, prediction, and gradient comparison")
    a = ap.parse_args()
    if importlib.util.find_spec("salt") is None:
        print("skipped: salt is not installed (README, Environment, gives the commands that install it)", file=sys.stderr)
        sys.exit(0)
    os.environ.setdefault("COMET_API_KEY", "")
    from tagger.convert import JETSET2
    from tagger.data import exact_batch
    from tagger.model import Tagger
    from tagger.salt_ref import build, dataset

    td = JETSET2 / "training"
    with tempfile.TemporaryDirectory() as tmp:
        h5, packed = Path(tmp) / "synth.h5", Path(tmp) / "synth"
        subprocess.run([sys.executable, str(ROOT / "tools/make_synth_h5.py"), str(h5), str(a.jets), str(a.seed)], check=True,
                       stdout=subprocess.DEVNULL)
        subprocess.run([sys.executable, "-m", "tagger.convert", str(h5), str(packed), "--nproc", "2"], check=True,
                       stdout=subprocess.DEVNULL, cwd=ROOT)
        torch.manual_seed(0)
        cli = build(overrides=[f"--data.norm_dict={td}/norm_dict.yaml", f"--data.class_dict={td}/class_dict.yaml",
                               f"--data.train_file={h5}", f"--data.val_file={h5}"])
        mw = cli.model.float().train()
        cd = yaml.safe_load(open(td / "class_dict.yaml"))
        ours = Tagger(jet_cw=cd["jets"]["flavour_label"], origin_cw=cd["tracks"]["ftagTruthOriginLabel"]).float().train()
        sd = {k[len("model."):]: v for k, v in mw.state_dict().items()
              if k.startswith("model.") and not k.endswith("loss.weight") and "register_mask" not in k}
        missing, unexpected = ours.load_state_dict(sd, strict=False)
        assert not unexpected and set(missing) <= {"jet_cw", "origin_cw"}, (missing, unexpected)
        assert torch.equal(ours.jet_cw, mw.model.tasks[0].loss.weight.float())

        x, m, l = dataset(cli, str(h5))[np.s_[0:a.jets]]
        x = {k: v.clone() for k, v in x.items()}
        l = {k: {kk: vv.clone() for kk, vv in v.items()} for k, v in l.items()}
        m = {k: v.clone() for k, v in m.items()}
        normed = mw.norm({k: v.clone() for k, v in x.items()})
        preds_s, loss_s = mw(x, m, l)
        loss_s["loss"] = mw.total_loss(loss_s)
        loss_s["loss"].backward()

        b, src = exact_batch(packed, 0, a.jets)
        assert np.array_equal(src, np.arange(a.jets))
        strict = dict(b)
        strict["jet_x"] = normed["jets"].float()
        for s_, k_ in [("trk", "tracks"), ("flow", "flows"), ("el", "electrons")]:
            strict[s_] = normed[k_][~m[k_]].float()
            assert strict[s_].shape == b[s_].shape
        res = {"n_jets": a.jets, "seed": a.seed, "params_ours": sum(p.numel() for p in ours.parameters()),
               "params_salt": sum(p.numel() for p in mw.parameters())}
        for mode, batch in [("strict_fp32_inputs", strict), ("packed_fp16_inputs", b)]:
            ours.zero_grad(set_to_none=True)
            out, loss_o = ours(batch)
            loss_o["loss"].backward()
            res[mode] = _compare(ours, mw, out, loss_o, preds_s, loss_s, m["tracks"])
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1) + "\n")
    for mode in ("strict_fp32_inputs", "packed_fp16_inputs"):
        r = res[mode]
        print(f"{mode}: largest gradient error {r['grad_max_rel_gated']:.2e} of the tensor's largest entry "
              f"({r['n_gated']} of {r['n_param_tensors']} tensors); total loss differs by {r['losses'][-1]['rel']:.1e}")


if __name__ == "__main__":
    main()
