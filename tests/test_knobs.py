import subprocess
import sys
from pathlib import Path

import pytest
import torch

from tagger.convert import JETSET2
from tagger.data import exact_batch
from tagger.model import Tagger

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def batch(tmp_path_factory: pytest.TempPathFactory) -> dict:
    tmp = tmp_path_factory.mktemp("knobs")
    subprocess.run([sys.executable, str(REPO / "tools/make_synth_h5.py"), str(tmp / "s.h5"), "256", "5"], check=True, capture_output=True)
    subprocess.run([sys.executable, "-m", "tagger.convert", str(tmp / "s.h5"), str(tmp / "p"), "--nproc", "1"], check=True, capture_output=True, cwd=REPO)
    return {"R8": exact_batch(tmp / "p", 0, 128)[0], "R0": exact_batch(tmp / "p", 0, 128, R=0)[0]}


@pytest.mark.parametrize("knobs", [{}, {"mlp": "gelu"}, {"pool": "mean"}, {"fourier": 4}, {"registers": 0},
                                   {"mlp": "gelu", "pool": "mean", "fourier": 2, "registers": 0}])
def test_knob_trains_one_step(knobs: dict, batch: dict) -> None:
    torch.manual_seed(0)
    net = Tagger(dim=64, heads=2, hidden=128, out_dim=32, **knobs)
    b = batch["R0" if knobs.get("registers") == 0 else "R8"]
    _, L = net(b)
    assert all(torch.isfinite(L[k]) for k in net.task_names + ["loss"]), {k: float(L[k]) for k in net.task_names}
    L["loss"].backward()
    assert all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None)


def test_unknown_knob_value_is_an_error() -> None:
    with pytest.raises(ValueError):
        Tagger(dim=64, heads=2, hidden=128, out_dim=32, pool="max")


def _pair_norm() -> dict:
    import yaml

    nd = yaml.safe_load(open(JETSET2 / "training/norm_dict.yaml"))
    v = ["d0", "z0SinTheta", "dphi", "deta", "qOverP"]
    return {"trk_mean": [nd["tracks"][x]["mean"] for x in v], "trk_std": [nd["tracks"][x]["std"] for x in v],
            "eta_mean": nd["jets"]["eta_btagJes"]["mean"], "eta_std": nd["jets"]["eta_btagJes"]["std"]}


def test_pair_bias_starts_as_the_baseline_and_then_learns(batch: dict) -> None:
    torch.manual_seed(0)
    base = Tagger(dim=64, heads=2, hidden=128, out_dim=32)
    pair = Tagger(dim=64, heads=2, hidden=128, out_dim=32, pair_bias=True, pair_norm=_pair_norm())
    missing, unexpected = pair.load_state_dict(base.state_dict(), strict=False)
    assert not unexpected and all(k.startswith("pair.") for k in missing)
    b = batch["R8"]
    ob, lb = base(b)
    op, lp = pair(b)  # Pair bias starts at zero, so initial outputs match the baseline.
    for k in ob:
        torch.testing.assert_close(op[k], ob[k], rtol=1e-5, atol=1e-6)
    lp["loss"].backward()
    g = pair.pair.net.net[-1].weight.grad
    assert torch.isfinite(g).all() and g.abs().sum() > 0
    with torch.no_grad():
        pair.pair.net.net[-1].bias.fill_(0.5)
    assert not torch.allclose(pair(b)[0]["jets_classification"], ob["jets_classification"])


def test_pair_cap_bounds_every_bias(batch: dict) -> None:
    torch.manual_seed(0)
    net = Tagger(dim=64, heads=2, hidden=128, out_dim=32, pair_bias=True, pair_norm=_pair_norm(), pair_cap=5.0)
    b = batch["R8"]
    assert net.pair(b["trk"], b["jet_x"][:, 1], b["ix"], 128).abs().max() == 0  # Zero initialization keeps the initial bias at zero even when pair_cap is active.
    with torch.no_grad():
        net.pair.net.net[-1].weight.fill_(100.0)
    t = net.pair(b["trk"], b["jet_x"][:, 1], b["ix"], 128)
    assert 4.9 < t.abs().max() <= 5.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the padded SDPA path runs on CUDA")
def test_pair_bias_gpu_path_matches_the_cpu_path(batch: dict) -> None:
    torch.manual_seed(0)
    cpu = Tagger(dim=64, heads=2, hidden=128, out_dim=32, pair_bias=True, pair_norm=_pair_norm())
    with torch.no_grad():
        cpu.pair.net.net[-1].weight.normal_(0, 0.3)
        cpu.pair.net.net[-1].bias.normal_(0, 0.3)
    gpu = Tagger(dim=64, heads=2, hidden=128, out_dim=32, pair_bias=True, pair_norm=_pair_norm()).cuda()
    gpu.load_state_dict(cpu.state_dict())
    b = batch["R8"]
    bg = {k: (v.cuda() if torch.is_tensor(v) else {kk: vv.cuda() if torch.is_tensor(vv) else vv for kk, vv in v.items()}
              if isinstance(v, dict) else v) for k, v in b.items()}
    oc, _ = cpu(b, compute_loss=False)
    og, _ = gpu(bg, compute_loss=False)  # Compare eager fp32 padded SDPA against the CPU per-jet path before testing compiled bf16.
    for k in oc:
        torch.testing.assert_close(og[k].cpu(), oc[k], rtol=2e-4, atol=2e-5)
    comp = torch.compile(gpu)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        _, L = comp(bg)
    L["loss"].backward()
    assert torch.isfinite(L["loss"]) and torch.isfinite(gpu.pair.net.net[-1].weight.grad).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the padded SDPA path runs on CUDA")
@pytest.mark.parametrize("compiled", [False, True])
def test_pair_bias_gradients_on_gpu_match_the_cpu_path(batch: dict, compiled: bool) -> None:
    torch.manual_seed(0)
    cpu = Tagger(dim=64, heads=2, hidden=128, out_dim=32, pair_bias=True, pair_norm=_pair_norm())
    with torch.no_grad():
        cpu.pair.net.net[-1].weight.normal_(0, 0.3)
        cpu.pair.net.net[-1].bias.normal_(0, 0.3)
    gpu = Tagger(dim=64, heads=2, hidden=128, out_dim=32, pair_bias=True, pair_norm=_pair_norm()).cuda()
    gpu.load_state_dict(cpu.state_dict())
    b = batch["R8"]
    bg = {k: (v.cuda() if torch.is_tensor(v) else {kk: vv.cuda() if torch.is_tensor(vv) else vv for kk, vv in v.items()}
              if isinstance(v, dict) else v) for k, v in b.items()}
    cpu(b)[1]["loss"].backward()
    (torch.compile(gpu) if compiled else gpu)(bg)[1]["loss"].backward()  # Run in fp32 on both devices to compare gradients without autocast rounding.
    bad = {}
    gmax = max(p.grad.norm().item() for p in cpu.parameters() if p.grad is not None)
    for (n, pc), (_, pg) in zip(cpu.named_parameters(), gpu.named_parameters()):
        # Skip near-zero-gradient tensors, such as the shift-invariant pooling gate bias, where only rounding noise remains.
        if pc.grad is None or pc.grad.norm().item() < 1e-6 * gmax:
            continue
        rel = ((pg.grad.cpu() - pc.grad).norm() / pc.grad.norm().clamp(min=1e-12)).item()
        if rel > 1e-3:
            bad[n] = rel
    assert not bad, bad


def test_mf_match_finds_the_minimum_cost_assignment() -> None:
    from scipy.optimize import linear_sum_assignment

    from tagger.model import mf_match

    C = torch.rand(64, 5, 5, dtype=torch.float64)
    q_of_t = mf_match(C)
    for c, q in zip(C, q_of_t):
        r, t = linear_sum_assignment(c.numpy())
        assert sorted(q.tolist()) == list(range(5))
        assert abs(c[q, torch.arange(5)].sum().item() - c.numpy()[r, t].sum()) < 1e-12


def test_mf_targets_on_a_hand_made_jet() -> None:
    from tagger.model import mf_targets

    vtx = torch.tensor([[-2, 0, 7, 7, 12, 7, 12, 3, -1, -1]])
    org = torch.tensor([[0, 2, 3, 3, 5, 4, 5, 7, -1, -1]])
    valid = vtx != -1
    cls, masks, ok = mf_targets(vtx, org, valid)
    assert cls.tolist() == [[0, 1, 2, 2, 2]] and ok.tolist() == [[True, True, False, False, False]]
    assert masks[0, 0].nonzero().flatten().tolist() == [2, 3, 5] and masks[0, 1].nonzero().flatten().tolist() == [4, 6]
    assert not masks[0, 2:].any()


def test_vertex_mf_keeps_the_base_init_and_learns(batch: dict) -> None:
    torch.manual_seed(0)
    base = Tagger(dim=64, heads=2, hidden=128, out_dim=32)
    torch.manual_seed(0)
    net = Tagger(dim=64, heads=2, hidden=128, out_dim=32, vertex_mf=True)
    sb = base.state_dict()
    assert all(torch.equal(v, sb[k]) for k, v in net.state_dict().items() if k in sb)
    assert net.task_names[2] == "vertex_mf"
    b = batch["R8"]
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    first = None
    for _ in range(30):
        _, L = net(b)
        assert all(torch.isfinite(L[k]) for k in net.task_names + ["loss"])
        first = first if first is not None else L["vertex_mf"].item()
        opt.zero_grad()
        L["loss"].backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.mf.parameters())
        opt.step()
    assert L["vertex_mf"].item() < 0.85 * first, (first, L["vertex_mf"].item())  # Use a modest 0.85 drop threshold because the synthetic labels are random.


def test_loss_mix_and_task_boost_set_the_task_weights(batch: dict) -> None:
    torch.manual_seed(0)
    net = Tagger(dim=64, heads=2, hidden=128, out_dim=32)
    out, gls = net(batch["R8"])
    names = net.task_names
    net.loss_mix = "sum"
    L = net.losses(out, batch["R8"])
    assert torch.allclose(L["loss"], sum(L[k] for k in names)) and torch.equal(L["gls_weights"], torch.ones(len(names)))
    net.loss_mix, net.task_boost = "gls", {"jets_classification": 2.0}
    B = net.losses(out, batch["R8"])
    assert torch.allclose(B["gls_weights"], gls["gls_weights"] * torch.tensor([2.0, 1.0, 1.0, 1.0]))
    with pytest.raises(ValueError, match="not tasks"):
        Tagger(dim=64, heads=2, hidden=128, out_dim=32, task_boost={"nope": 2.0})
