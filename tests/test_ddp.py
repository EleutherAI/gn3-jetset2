import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml

from tagger.convert import JETSET2
from tagger.data import Loader
from tagger.model import Tagger
from tagger.train import Cfg, Run

REPO = Path(__file__).resolve().parents[1]
CLASS_DICT = JETSET2 / "training/class_dict.yaml"
MICRO, STEPS = 64, 4


@pytest.fixture(scope="module")
def packed(tmp_path_factory: pytest.TempPathFactory) -> Path:
    tmp = tmp_path_factory.mktemp("ddp")
    subprocess.run([sys.executable, str(REPO / "tools/make_synth_h5.py"), str(tmp / "s.h5"), "2048", "3"], check=True, capture_output=True)
    env = {**os.environ, "PYTHONPATH": str(REPO)}
    subprocess.run([sys.executable, "-m", "tagger.convert", str(tmp / "s.h5"), str(tmp / "data/synth"), "--nproc", "2"],
                   check=True, capture_output=True, env=env)
    return tmp / "data"


def _train_args(data: Path, out: Path, name: str, *extra: str) -> list[str]:
    return ["-m", "tagger.train", "--device", "cpu", "--bf16", "false", "--deterministic", "true", "--data_dir", str(data),
            "--train", "synth", "--val", "synth", "--num_val", "256", "--micro", str(MICRO), "--class_dict", str(CLASS_DICT),
            "--out", str(out), "--name", name, "--log_every", "1", *extra]


def _params(ckpt: Path) -> dict[str, torch.Tensor]:
    return torch.load(ckpt, map_location="cpu", weights_only=False)["model"]


def test_rank_shards_are_disjoint_and_cover_the_blocks(packed: Path) -> None:
    ranks = [Loader([packed / "synth"], MICRO, "cpu", shuffle=True, seed=42, rank=r, world=2) for r in range(2)]
    n_blocks = len(ranks[0].blocks)
    for ep in range(3):
        orders = [set(ld.order(ep).tolist()) for ld in ranks]
        assert not orders[0] & orders[1]
        assert len(orders[0] | orders[1]) == n_blocks // 2 * 2


def test_ddp_two_ranks_match_single_process_reference(packed: Path, tmp_path: Path) -> None:
    env = {**os.environ, "PYTHONPATH": str(REPO), "OMP_NUM_THREADS": "1"}
    torchrun = shutil.which("torchrun", path=str(Path(sys.executable).parent))
    subprocess.run([torchrun, "--standalone", "--nproc_per_node", "2", *_train_args(packed, tmp_path, "ddp", "--accum", "1",
                    "--max_steps", str(STEPS), "--sched_steps", str(STEPS), "--val_every", "100")],
                   check=True, capture_output=True, env=env, cwd=REPO)
    ddp = _params(tmp_path / "ddp" / f"ckpt_step{STEPS}.pt")

    # Reference: one process computes both ranks' micro-batches with DDP's semantics: per-rank task losses,
    # GLS weights from their mean (the all-reduce), gradient = mean of the per-rank gradients.
    torch.manual_seed(42)
    cd = yaml.safe_load(open(CLASS_DICT))
    net = Tagger(jet_cw=cd["jets"]["flavour_label"], origin_cw=cd["tracks"]["ftagTruthOriginLabel"])
    opt, sched = Run.make_opt(SimpleNamespace(net=net, total=STEPS, cfg=Cfg(optimizer="adamw_parity")))
    loaders = [iter(Loader([packed / "synth"], MICRO, "cpu", shuffle=True, seed=42, rank=r, world=2)) for r in range(2)]
    ref_rank0_loss = []
    for _ in range(STEPS):
        batches = [next(it) for it in loaders]
        outs = [net(b, compute_loss=False)[0] for b in batches]
        subs = [torch.stack([net.losses(o, b)[k] for k in net.task_names]).detach() for o, b in zip(outs, batches)]
        mean = (subs[0] + subs[1]) / 2
        per_rank = [net.losses(o, b, reduce=lambda gl: mean)["loss"] for o, b in zip(outs, batches)]
        ref_rank0_loss.append(per_rank[0].item())
        (sum(per_rank) / 2).backward()
        opt.step(), sched.step(), opt.zero_grad(set_to_none=True)
    logged = [json.loads(x) for x in (tmp_path / "ddp/log.jsonl").read_text().splitlines()]
    ddp_rank0_loss = [r["train/loss"] for r in logged if "train/loss" in r]
    np.testing.assert_allclose(ddp_rank0_loss, ref_rank0_loss, rtol=1e-6)  # before each update: same batches, same weights
    # gloo sums the gradients in another order than the reference. AdamW turns rounding-level differences on
    # near-zero gradients into update differences of up to one learning-rate step (1e-4), so the parameter
    # check is normwise per tensor (5e-6: rounding reached 1.01e-6 on a small bias), with a max-abs bound of 1e-6.
    for k, v in net.state_dict().items():
        if k == "pool_net.gate_nn.bias":  # true gradient is 0 (softmax is shift-invariant): Adam steps on pure noise
            continue
        d = (ddp[k].double() - v.double())
        assert d.norm() <= 5e-6 * max(v.double().norm(), 1e-12), f"{k}: normwise rel {d.norm() / v.double().norm():.2e}"
        assert d.abs().max() < 1e-6, f"{k}: max abs {d.abs().max():.2e}"


def test_resume_reproduces_an_uninterrupted_run(packed: Path, tmp_path: Path) -> None:
    env = {**os.environ, "PYTHONPATH": str(REPO), "OMP_NUM_THREADS": "1"}
    common = ["--accum", "2", "--sched_steps", "6", "--val_every", "3"]
    run = lambda *a: subprocess.run([sys.executable, *a], check=True, capture_output=True, env=env, cwd=REPO)
    run(*_train_args(packed, tmp_path, "full", *common, "--max_steps", "6"))
    run(*_train_args(packed, tmp_path, "part", *common, "--max_steps", "3"))
    run(*_train_args(packed, tmp_path, "part", *common, "--max_steps", "6", "--resume", str(tmp_path / "part/ckpt_step3.pt")))
    full, part = (torch.load(tmp_path / n / "ckpt_step6.pt", map_location="cpu", weights_only=False) for n in ("full", "part"))
    for k in full["model"]:
        assert torch.equal(full["model"][k], part["model"][k]), k
    for a, b in zip(full["opt"]["state"].values(), part["opt"]["state"].values()):
        assert all(torch.equal(a[s], b[s]) for s in a)
    logs = {n: [json.loads(x) for x in (tmp_path / n / "log.jsonl").read_text().splitlines()] for n in ("full", "part")}
    loss = {n: {r["step"]: r["train/loss"] for r in v if "train/loss" in r} for n, v in logs.items()}
    assert loss["full"] == loss["part"]  # every step's training loss, before and after the resume
    assert np.isclose(full["val"]["loss"], part["val"]["loss"], rtol=0, atol=0)


def test_ema_runs_are_written_as_runs_of_their_own(packed: Path, tmp_path: Path) -> None:
    env = {**os.environ, "PYTHONPATH": str(REPO), "OMP_NUM_THREADS": "2"}
    subprocess.run([sys.executable, *_train_args(packed, tmp_path, "e_s11", "--max_steps", "6", "--sched_steps", "6", "--val_every", "6",
                    "--param", "completep", "--optimizer", "muon", "--muon_mu", "0.9", "--ema", "0.5,0.999")],
                   check=True, capture_output=True, env=env, cwd=REPO)
    final = json.loads((tmp_path / "e_s11" / "summary.json").read_text())["final_val"]
    w = _params(tmp_path / "e_s11" / "ckpt_step6.pt")
    for tag in ("ema5", "ema999"):
        s = json.loads((tmp_path / f"e_{tag}_s11" / "summary.json").read_text())
        assert s["steps"] == 6 and s["ema_of"] == "e_s11" and all(math.isfinite(v) for v in s["final_val"].values())
        assert s["final_val"]["loss"] != final["loss"]
        e = _params(tmp_path / f"e_{tag}_s11" / "ckpt_step6.pt")
        assert e.keys() == w.keys() and any(not torch.equal(e[k], w[k]) for k in w)


def test_ckpt_every_writes_checkpoints_between_validations(packed: Path, tmp_path: Path) -> None:
    env = {**os.environ, "PYTHONPATH": str(REPO), "OMP_NUM_THREADS": "2"}
    subprocess.run([sys.executable, *_train_args(packed, tmp_path, "c", "--max_steps", "6", "--sched_steps", "6", "--val_every", "6",
                    "--ckpt_every", "2", "--ckpt_keep", "10")], check=True, capture_output=True, env=env, cwd=REPO)
    assert sorted(p.name for p in (tmp_path / "c").glob("ckpt_step*.pt")) == ["ckpt_step2.pt", "ckpt_step4.pt", "ckpt_step6.pt"]
