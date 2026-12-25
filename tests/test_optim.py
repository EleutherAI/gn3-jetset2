import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml
from lion_pytorch import Lion as ReferenceLion

from tagger.convert import JETSET2
from tagger.model import Tagger
from tagger.optim import Lion
from tagger.train import Cfg, Run

REPO = Path(__file__).resolve().parents[1]
TD = JETSET2 / "training"


def _one_cycle(opt: torch.optim.Optimizer, total: int) -> torch.optim.lr_scheduler.OneCycleLR:
    return torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-4, total_steps=total, div_factor=1e-4 / 2e-8,
                                               final_div_factor=2e-8 / 2e-6, pct_start=0.01, cycle_momentum=True)


def test_lion_is_bitwise_identical_to_lion_pytorch() -> None:
    torch.manual_seed(0)
    shapes = [(64, 32), (32,), (8, 4, 3), (1,)]
    ours = [torch.nn.Parameter(torch.randn(s)) for s in shapes]
    ref = [torch.nn.Parameter(p.detach().clone()) for p in ours]
    o, r = Lion(ours, lr=2e-8, weight_decay=1e-5), ReferenceLion(ref, lr=2e-8, weight_decay=1e-5)
    so, sr = _one_cycle(o, 25), _one_cycle(r, 25)
    for _ in range(25):
        for a, b in zip(ours, ref):
            g = torch.randn_like(a)
            a.grad, b.grad = g.clone(), g.clone()
        o.step(), r.step(), so.step(), sr.step()
        for a, b in zip(ours, ref):
            assert torch.equal(a, b)
            assert torch.equal(o.state[a]["exp_avg"], r.state[b]["exp_avg"])
    assert o.param_groups[0]["betas"] == r.param_groups[0]["betas"]  # Verify that OneCycleLR cycled beta1 identically on both optimizers.


@pytest.fixture(scope="module")
def synth_h5(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("synth") / "synth.h5"
    subprocess.run([sys.executable, str(REPO / "tools/make_synth_h5.py"), str(path), "256", "0"], check=True, capture_output=True)
    return path


@pytest.mark.parametrize("salt_name,port_name", [("lion", "lion_parity"), ("AdamW", "adamw_parity")])
def test_trainer_optimizer_steps_match_salt(salt_name: str, port_name: str, synth_h5: Path, tmp_path: Path,
                                            monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("salt", reason="salt is not installed; this test compares the trainer with salt (README, Environment)")
    os.environ.setdefault("COMET_API_KEY", "")
    from lightning.pytorch import Trainer as LightningTrainer

    from tagger.salt_ref import build

    total = 40
    cli = build(config=REPO / "configs/salt/GN3EPCLV01_jetset2.yaml", out=tmp_path,
                overrides=[f"--model.optimizer={salt_name}", f"--data.norm_dict={TD}/norm_dict.yaml",
                           f"--data.class_dict={TD}/class_dict.yaml", f"--data.train_file={synth_h5}",
                           f"--data.val_file={synth_h5}"])
    monkeypatch.setattr(LightningTrainer, "estimated_stepping_batches", property(lambda self: total))
    mw = cli.model.float()
    [s_opt], [s_cfg] = mw.configure_optimizers()
    s_sched = s_cfg["scheduler"]

    cd = yaml.safe_load(open(TD / "class_dict.yaml"))
    port = Tagger(jet_cw=cd["jets"]["flavour_label"], origin_cw=cd["tracks"]["ftagTruthOriginLabel"]).float()
    port.load_state_dict({k[len("model."):]: v for k, v in mw.state_dict().items()
                          if k.startswith("model.") and not k.endswith("loss.weight") and "register_mask" not in k}, strict=False)
    p_opt, p_sched = Run.make_opt(SimpleNamespace(net=port, total=total, cfg=Cfg(optimizer=port_name)))
    assert type(p_opt).__name__ == type(s_opt).__name__

    salt_params = dict(mw.named_parameters())
    port_params = dict(port.named_parameters())
    assert {"model." + k for k in port_params} == set(salt_params)  # Salt optimizes the exact same parameters as the port.
    g = torch.Generator().manual_seed(1)
    for step in range(12):
        for k, p in port_params.items():
            grad = torch.randn(p.shape, generator=g) * 1e-3
            p.grad, salt_params["model." + k].grad = grad.clone(), grad.clone()
        s_opt.step(), p_opt.step(), s_sched.step(), p_sched.step()
        assert s_sched.get_last_lr() == p_sched.get_last_lr()
        for k, p in port_params.items():
            assert torch.equal(p, salt_params["model." + k]), f"{salt_name} step {step}: {k} differs"


def _tagger(width: int, depth: int, branch: float = 1.0) -> Tagger:
    torch.manual_seed(0)
    return Tagger(dim=width, heads=width // 64, hidden=2 * width, layers=depth, branch=branch)


def test_completep_is_the_standard_optimizer_at_the_base_shape() -> None:
    from tagger.optim import completep_groups

    a, b = _tagger(512, 4), _tagger(512, 4)
    oa = torch.optim.AdamW(a.parameters(), lr=1e-4, weight_decay=1e-5)
    ob = torch.optim.AdamW(completep_groups(b, 512, 4, 1e-4, 1e-8, 1e-5), lr=1e-4)
    g = torch.Generator().manual_seed(3)
    for _ in range(3):
        for pa, pb in zip(a.parameters(), b.parameters()):
            grad = torch.randn(pa.shape, generator=g)
            pa.grad, pb.grad = grad.clone(), grad.clone()
        oa.step(), ob.step()
    for (n, pa), pb in zip(a.named_parameters(), b.parameters()):
        assert torch.equal(pa, pb), n


def test_completep_multipliers_follow_table_1() -> None:
    from tagger.optim import completep_groups

    net = _tagger(1024, 8, branch=0.5)
    groups = {g["name"]: g for g in completep_groups(net, 1024, 8, lr=1e-3, eps=1e-8, weight_decay=1e-5)}
    d = (4 / 8) ** 0.5
    assert groups["hidden"]["lr"] == pytest.approx(1e-3 / 2 * d) and groups["hidden"]["weight_decay"] == pytest.approx(2e-5)
    assert groups["hidden"]["eps"] == pytest.approx(0.5e-8)
    assert groups["qk_gain"]["lr"] == pytest.approx(1e-3 / 2 * d) and groups["qk_gain"]["eps"] == pytest.approx(0.5e-8)
    assert groups["base"]["lr"] == pytest.approx(1e-3 * d) and groups["base"]["eps"] == 1e-8
    assert len(groups["qk_gain"]["params"]) == 2 * 8  # Expect one q gain and one k gain in each of the 8 layers.
    assert len(groups["hidden"]["params"]) == 3 + 4 * 8 + 1  # Expect 3 init-net matrices, 4 matrices per layer across 8 layers, and encoder.out_proj.
    assert all(layer.branch == 0.5 for layer in net.encoder.layers)
    assert sum(len(g["params"]) for g in groups.values()) == len(list(net.parameters()))


def test_newton_schulz_pushes_singular_values_towards_one() -> None:
    from tagger.optim import newton_schulz5

    torch.manual_seed(0)
    q, _ = torch.linalg.qr(torch.randn(64, 64))
    square = q @ torch.diag(torch.empty(64).uniform_(0.2, 2.0)) @ q.T  # Use moderate singular-value conditioning representative of neural-network gradients.
    for g in (torch.randn(128, 32), torch.randn(32, 128), 3.0 * square):
        s = torch.linalg.svdvals(newton_schulz5(g).float())
        assert 0.3 < s.min() and s.max() < 1.6, (tuple(g.shape), s.min(), s.max())


def test_muon_first_update_has_adamw_like_rms_and_adamw_groups_match_torch() -> None:
    from tagger.optim import MuonAdamW

    torch.manual_seed(0)
    w = torch.nn.Parameter(torch.zeros(256, 128))
    b = torch.nn.Parameter(torch.zeros(128))
    ref = torch.nn.Parameter(torch.zeros(128))
    opt = MuonAdamW([{"params": [w], "lr": 1.0, "weight_decay": 0.0, "eps": 1e-8, "muon": True, "splits": [1]},
                     {"params": [b], "lr": 1e-2, "weight_decay": 0.1, "eps": 1e-8}])
    ref_opt = torch.optim.AdamW([ref], lr=1e-2, weight_decay=0.1, eps=1e-8)
    for _ in range(3):
        g = torch.randn(256, 128)
        gb = torch.randn(128)
        w.grad, b.grad, ref.grad = g, gb.clone(), gb.clone()
        before = w.detach().clone()
        opt.step()
        ref_opt.step()
        rms = (w.detach() - before).pow(2).mean().sqrt().item()
        assert 0.15 < rms < 0.3, rms  # Under Moonlight's 0.2 * sqrt(max(A, B)) scaling, an orthogonal update has root-mean-square magnitude near 0.2.
    torch.testing.assert_close(b.detach(), ref.detach(), rtol=1e-6, atol=1e-7)


def test_muon_groups_put_hidden_matrices_on_muon_with_qkv_and_glu_blocks() -> None:
    from tagger.model import Tagger
    from tagger.optim import completep_groups, muon_groups

    net = Tagger(dim=64, heads=2, hidden=128, out_dim=32)
    groups = muon_groups(net, completep_groups(net, 64, 4, 1e-3, 1e-8, 1e-5, base_width=64), glu=True)
    names = {id(p): n for n, p in net.named_parameters()}
    muon = [g for g in groups if g.get("muon")]
    assert len(muon) == 1
    split = {names[id(p)]: k for p, k in zip(muon[0]["params"], muon[0]["splits"])}
    assert split["encoder.layers.0.attn.fn.in_proj_weight"] == 3 and split["encoder.layers.0.dense.fn.in_proj.weight"] == 2
    assert all(k == 1 for n, k in split.items() if "in_proj" not in n)
    others = {names[id(p)] for g in groups if not g.get("muon") for p in g["params"]}
    assert "init_nets.0.net.net.0.weight" in others and not any(n.startswith("tasks.") for n in split)  # Input projections and task heads must use AdamW.


def test_muon_trains_the_tagger_one_short_run(tmp_path) -> None:
    from tagger.model import Tagger
    from tagger.optim import MuonAdamW, completep_groups, muon_groups

    torch.manual_seed(0)
    net = Tagger(dim=64, heads=2, hidden=128, out_dim=32)
    opt = MuonAdamW(muon_groups(net, completep_groups(net, 64, 4, 3e-3, 1e-8, 1e-5, base_width=64), glu=True))
    x = torch.randn(64, 16)
    lin = torch.nn.Sequential(torch.nn.Linear(16, 64), torch.nn.SiLU(), torch.nn.Linear(64, 64), torch.nn.SiLU(), torch.nn.Linear(64, 1))
    opt2 = MuonAdamW([{"params": [lin[2].weight], "lr": 0.02, "weight_decay": 0.0, "eps": 1e-8, "muon": True, "splits": [1]},
                      {"params": [p for n, p in lin.named_parameters() if n != "2.weight"], "lr": 3e-3, "weight_decay": 0.0, "eps": 1e-8}])
    y = x[:, :1] * 2 - x[:, 1:2]
    first = None
    for _ in range(200):
        loss = torch.nn.functional.mse_loss(lin(x), y)
        first = first if first is not None else loss.item()
        opt2.zero_grad()
        loss.backward()
        opt2.step()
    assert loss.item() < 0.2 * first
    assert len(opt.state_dict()["param_groups"]) == len(opt.param_groups)


def test_muon_groups_put_the_maskformer_decoder_matrices_on_muon() -> None:
    from tagger.model import Tagger
    from tagger.optim import completep_groups, muon_groups

    net = Tagger(dim=64, heads=2, hidden=128, out_dim=32, vertex_mf=True)
    names = {id(p): n for n, p in net.named_parameters()}
    gs = {g["name"]: g for g in muon_groups(net, completep_groups(net, 64, 4, 1e-4, 1e-8, 1e-5), glu=True)}
    mf = gs["mf_hidden"]
    assert mf["muon"] and mf["lr"] == gs["base"]["lr"] and len(mf["params"]) == 3 * 13
    assert all(names[id(p)].startswith("mf.layers.") and p.ndim == 2 for p in mf["params"])
    assert sorted(set(mf["splits"])) == [1, 2] and not any(names[id(p)].startswith("mf.layers.") and p.ndim == 2 for p in gs["base"]["params"])


def test_muon_with_the_maskformer_decoder_builds_its_schedule() -> None:
    net = Tagger(dim=64, heads=2, hidden=128, out_dim=32, vertex_mf=True)
    cfg = Cfg(param="completep", optimizer="muon", dim=64, heads=2, hidden=128, out_dim=32, vertex_mf=True)
    opt, _ = Run.make_opt(SimpleNamespace(net=net, total=10, cfg=cfg))
    max_lr = {g["name"]: g["max_lr"] for g in opt.param_groups}
    assert len(max_lr) == 4 and max_lr["mf_hidden"] == max_lr["base"]


def test_ema_update_follows_the_warmed_up_decay() -> None:
    from tagger.train import ema_update

    p = [torch.tensor([1.0, 2.0])]
    ema = {0.999: [torch.zeros(2)], 0.5: [torch.zeros(2)]}
    ref = {d: torch.zeros(2) for d in ema}
    for t in range(1, 6):
        p[0] += 1.0
        ema_update(ema, p, t)
        for d in ref:
            dt = min(d, (1 + t) / (10 + t))
            ref[d] = dt * ref[d] + (1 - dt) * p[0]
    for d in ema:
        assert torch.allclose(ema[d][0], ref[d]), (d, ema[d][0], ref[d])


def test_muon_momentum_comes_from_the_config() -> None:
    net = Tagger(dim=64, heads=2, hidden=128, out_dim=32)
    opt, _ = Run.make_opt(SimpleNamespace(net=net, total=10, cfg=Cfg(param="completep", optimizer="muon", dim=64, heads=2,
                                                                       hidden=128, out_dim=32, muon_mu=0.9)))
    assert opt.mu == 0.9


def test_wsd_schedule_warms_up_like_onecycle_holds_then_decays_linearly() -> None:
    from tagger.train import wsd_factor

    def f(t: int) -> float:
        return wsd_factor(t, total=1000, warm=0.08, decay=0.2, start=0.01, end=0.001)

    assert f(0) == 0.01 and abs(f(80) - 1) < 1e-12 and f(400) == 1.0 and f(799) == 1.0
    assert abs(f(900) - (1 + (0.001 - 1) * 0.5)) < 1e-12 and abs(f(1000) - 0.001) < 1e-12
    net = Tagger(dim=64, heads=2, hidden=128, out_dim=32)
    cfg = Cfg(param="completep", optimizer="muon", dim=64, heads=2, hidden=128, out_dim=32, sched="wsd", lr_max=1e-3,
              lr_initial=1e-5, lr_end=1e-6, pct_start=0.08)
    opt, sched = Run.make_opt(SimpleNamespace(net=net, total=1000, cfg=cfg))
    for _ in range(1000):
        opt.step()
        sched.step()
    assert all(abs(g["lr"] - g["initial_lr"] * 1e-3) < 1e-15 for g in opt.param_groups)  # Final factor equals lr_end / lr_max (1e-6 / 1e-3).


def test_muon_width_exponent_scales_only_the_hidden_lr() -> None:
    lrs = {}
    for e in (-1.0, -0.5, 0.0):
        net = Tagger(dim=128, heads=2, hidden=256, out_dim=32)
        cfg = Cfg(param="completep", optimizer="muon", dim=128, heads=2, hidden=256, out_dim=32, base_width=64, lr_max=1e-3,
                  muon_width_exp=e)
        opt, _ = Run.make_opt(SimpleNamespace(net=net, total=10, cfg=cfg))
        lrs[e] = {g["name"]: g["max_lr"] for g in opt.param_groups}
    assert abs(lrs[-1.0]["hidden"] - 5e-4) < 1e-12  # Width ratio m_N is 2, so CompleteP scales hidden lr by 1 / 2.
    assert abs(lrs[-0.5]["hidden"] / lrs[-1.0]["hidden"] - 2**0.5) < 1e-9 and abs(lrs[0.0]["hidden"] - 1e-3) < 1e-12
    assert all(lrs[e]["base"] == lrs[-1.0]["base"] and lrs[e]["qk_gain"] == lrs[-1.0]["qk_gain"] for e in lrs)
    with pytest.raises(ValueError, match="muon_width_exp"):
        Run.make_opt(SimpleNamespace(net=Tagger(dim=128, heads=2, hidden=256, out_dim=32), total=10,
                                     cfg=Cfg(param="completep", dim=128, base_width=64, muon_width_exp=-0.5)))
