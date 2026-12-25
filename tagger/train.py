import argparse, dataclasses, functools, json, math, os, random, re, time
from dataclasses import dataclass, asdict
from pathlib import Path
import numpy as np, torch, yaml
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from tagger import model as M
from tagger.data import Loader, STREAMS
from tagger.optim import Lion, MuonAdamW, completep_groups, muon_groups
from tagger.resample import ResampleConfig
from tagger import stream as S
from tagger.convert import JETSET2

ROOT = Path(__file__).resolve().parents[1]
PEAK = 165e12


@dataclass
class Cfg:
    name: str = "dev"
    out: str = str(ROOT / "runs/tagger")
    train: str = "train_0"
    val: str = "val_0_hold2M"
    num_val: int = 1_000_000
    micro: int = 2000
    accum: int = 2
    epochs: int = 1
    max_steps: int = -1
    sched_steps: int = -1
    optimizer: str = "adamw_parity"
    muon_mu: float = 0.95
    muon_width_exp: float = -1.0
    ema: str = ""
    lr_initial: float = 2e-8
    lr_max: float = 1e-4
    lr_end: float = 2e-6
    pct_start: float = 0.01
    wd: float = 1e-5
    val_every: int = 1000
    log_every: int = 50
    bf16: bool = True
    compile: bool = True
    compile_mode: str = "default"
    deterministic: bool = False
    seed: int = 42
    prefetch: int = 6
    dim: int = 512
    out_dim: int = 256
    layers: int = 4
    heads: int = 8
    hidden: int = 1024
    registers: int = 8
    class_dict: str = str(JETSET2 / "training/class_dict.yaml")
    resample: str = ""
    ckpt_keep: int = 2
    sched: str = "onecycle"
    decay_frac: float = 0.2
    ckpt_every: int = 0
    data_dir: str = str(ROOT / "data/packed")
    resume: str = ""
    stream_dir: str = str(ROOT / "data/stream")
    stream_first: int = 0
    stream_count: int = 0
    stream_fetch: str = "xrootd"
    stream_cap_margin: float = 1.05
    stream_pack_nproc: int = 12
    param: str = "standard"
    base_width: int = 512
    base_depth: int = 4
    depth_lr_exp: float = 0.5
    mlp: str = "glu"  # Matches GN3's gated MLP.
    pool: str = "attn"  # Matches GN3's attention pooling.
    fourier: int = 0
    pair_bias: bool = False
    pair_cap: float = 0.0
    vertex_mf: bool = False
    loss_mix: str = "gls"  # Matches salt's GLS loss mode.
    task_boost: str = ""
    stream_extra: str = ""
    stream_norm_extra: str = ""
    norm_dict: str = str(JETSET2 / "training/norm_dict.yaml")
    completep_branch: bool = False
    eps: float = 1e-8
    bf16_reduced_reduction: bool = True
    device: str = "cuda"


def parse():
    ap = argparse.ArgumentParser()
    for f in dataclasses.fields(Cfg):
        t = f.type if isinstance(f.type, type) else eval(f.type)
        if t is bool:
            ap.add_argument(f"--{f.name}", type=lambda v: v.lower() in ("1", "true", "yes"), default=f.default)
        else:
            ap.add_argument(f"--{f.name}", type=t, default=f.default)
    return Cfg(**vars(ap.parse_args()))


def _check_resampled(split: Path, resample: str) -> None:
    got = json.loads((split / "meta.json").read_text()).get("resample")
    if bool(got) != bool(resample) or (got and got["clip"] != ResampleConfig.load(resample).clip):
        raise ValueError(f"{split} is {'resampled with ' + str(got) if got else 'not resampled'}, but the run uses "
                         f"--resample {resample or '(none)'}: train and validate on data resampled with the run's config")


def pair_norm(path):
    nd = yaml.safe_load(open(path))
    v = ["d0", "z0SinTheta", "dphi", "deta", "qOverP"]
    return {"trk_mean": [nd["tracks"][x]["mean"] for x in v], "trk_std": [nd["tracks"][x]["std"] for x in v],
            "eta_mean": nd["jets"]["eta_btagJes"]["mean"], "eta_std": nd["jets"]["eta_btagJes"]["std"]}


def build_net(cfg: Cfg) -> M.Tagger:
    if cfg.resample:
        rc = ResampleConfig.load(cfg.resample)
        jet_cw, origin_cw = list(rc.jet_class_weights), list(rc.origin_class_weights)
    else:
        cd = yaml.safe_load(open(cfg.class_dict))
        jet_cw, origin_cw = cd["jets"]["flavour_label"], cd["tracks"]["ftagTruthOriginLabel"]
    branch = cfg.base_depth / cfg.layers if cfg.param == "completep" and cfg.completep_branch else 1.0
    vs = json.loads((Path(cfg.data_dir) / cfg.val / "meta.json").read_text())["variables"]
    return M.Tagger(n_in=(len(vs["tracks"]), len(vs["flows"]), len(vs["electrons"])), n_jet=len(vs["jets"]),
                    dim=cfg.dim, out_dim=cfg.out_dim, layers=cfg.layers, heads=cfg.heads, hidden=cfg.hidden, registers=cfg.registers,
                    jet_cw=jet_cw, origin_cw=origin_cw, branch=branch,
                    mlp=cfg.mlp, pool=cfg.pool, fourier=cfg.fourier, pair_bias=cfg.pair_bias,
                    pair_norm=pair_norm(cfg.norm_dict) if cfg.pair_bias else None, pair_cap=cfg.pair_cap,
                    vertex_mf=cfg.vertex_mf, loss_mix=cfg.loss_mix,
                    task_boost={k: float(v) for k, v in (x.split("=") for x in cfg.task_boost.split(",") if x)})


def train_flops(counts, R, cfg, pairs):
    d, od, hid = cfg.dim, cfg.out_dim, cfg.hidden
    n = counts.sum(0).double()
    B = counts.shape[0]
    L = (counts.sum(1) + R).double()
    T = L.sum()
    f = 0.0
    for i, F_ in enumerate((24, 5, 28)):
        f = f + 2 * n[i] * ((F_ + 2) * d + d * d)
    per_tok = 2 * (d * 3 * d + d * d + d * 2 * hid + hid * d)
    f = f + cfg.layers * (T * per_tok + 4 * (L ** 2).sum() * d)
    f = f + T * 2 * (d * od + od)
    g = od + 2
    head = 128 * 64 + 64 * 32
    f = f + 2 * B * (g * 128 + head + 32 * 6) + 2 * B * (g * 128 + head + 32)
    f = f + 2 * n[0] * ((g + od) * 128 + head + 32 * 8)
    f = f + 2 * n[0] * od * 128 * 2 + 2 * B * g * 128 + 2 * pairs * (head + 32)
    return 3 * f


def wsd_factor(step: int, total: int, warm: float, decay: float, start: float, end: float) -> float:
    w, d0 = warm * total, (1 - decay) * total
    if step < w:
        return start + (1 - start) * (1 - math.cos(math.pi * step / w)) / 2
    if step < d0:
        return 1.0
    return 1 + (end - 1) * min(1.0, (step - d0) / (total - d0))


def ema_update(ema: dict[float, list[torch.Tensor]], params: list[torch.Tensor], step: int) -> None:
    cur = [p.detach().float() for p in params]
    for d, e in ema.items():
        torch._foreach_lerp_(e, cur, 1 - min(d, (1 + step) / (10 + step)))


class Run:
    def __init__(self, cfg):
        self.cfg = cfg
        self.ddp = "WORLD_SIZE" in os.environ and int(os.environ["WORLD_SIZE"]) > 1
        if self.ddp:
            cuda = cfg.device == "cuda" and torch.cuda.is_available()
            dist.init_process_group("nccl" if cuda else "gloo")
            self.rank, self.world, lr_ = dist.get_rank(), dist.get_world_size(), int(os.environ["LOCAL_RANK"])
            if cuda:
                torch.cuda.set_device(lr_)
            self.dev = torch.device("cuda", lr_) if cuda else torch.device("cpu")
        else:
            self.rank, self.world = 0, 1
            self.dev = torch.device(cfg.device if torch.cuda.is_available() or cfg.device == "cpu" else "cpu")
        self.dir = Path(cfg.out) / cfg.name
        if self.rank == 0:
            self.dir.mkdir(parents=True, exist_ok=True)
            json.dump(asdict(cfg), open(self.dir / "config.json", "w"), indent=1)
        seed = cfg.seed + self.rank
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        if cfg.deterministic:
            torch.use_deterministic_algorithms(True, warn_only=True)
            torch.backends.cudnn.benchmark = False
            M.FLASH["deterministic"] = True
        torch.set_float32_matmul_precision("medium")
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = cfg.bf16_reduced_reduction
        torch.manual_seed(cfg.seed)
        self.net = build_net(cfg).to(self.dev)
        if cfg.vertex_mf and self.world > 1:  # DDP requires find_unused_parameters when the pairwise vertexing head is unused.
            raise NotImplementedError("vertex_mf runs use one process")
        self.n_params = sum(p.numel() for p in self.net.parameters())
        self.model = DDP(self.net, device_ids=[self.dev.index] if self.dev.type == "cuda" else None) if self.ddp else self.net
        self.fwd = torch.compile(self.model, mode=cfg.compile_mode) if cfg.compile and self.dev.type == "cuda" else self.model
        P = Path(cfg.data_dir)
        self.streaming = cfg.train.startswith("stream:")
        if self.streaming:
            if self.world > 1:
                raise NotImplementedError("streaming runs use one process; for DDP, pre-stage packed shards and pass --train a,b,c")
            if cfg.sched_steps <= 0:
                raise ValueError("a streaming run has no epoch length: set --sched_steps to the total optimizer steps")
            specs = S.index_from_record(Path(cfg.train[len("stream:"):]))
            specs = specs[cfg.stream_first:cfg.stream_first + cfg.stream_count] if cfg.stream_count else specs[cfg.stream_first:]
            fetch = S.fetch_local(Path(cfg.stream_fetch[len("local:"):])) if cfg.stream_fetch.startswith("local:") else S.fetch_xrootd
            pack = functools.partial(S.pack_convert, resample=cfg.resample, nproc=cfg.stream_pack_nproc,
                                     extra_vars=cfg.stream_extra, norm_extra=cfg.stream_norm_extra)
            self.train = S.StreamLoader(S.ShardStream(specs, Path(cfg.stream_dir), fetch=fetch, pack=pack), cfg.micro, self.dev,
                                        R=cfg.registers, seed=cfg.seed, prefetch=cfg.prefetch, margin=cfg.stream_cap_margin)
        else:
            for t in cfg.train.split(","):
                _check_resampled(P / t, cfg.resample)
            self.train = Loader([P / t for t in cfg.train.split(",")], cfg.micro, self.dev, R=cfg.registers, shuffle=True, seed=cfg.seed,
                                rank=self.rank, world=self.world, prefetch=cfg.prefetch, epochs=cfg.epochs)
        _check_resampled(P / cfg.val, cfg.resample)
        nvb = cfg.num_val // cfg.micro
        self.val = Loader([P / cfg.val], cfg.micro, self.dev, R=cfg.registers, shuffle=False, rank=self.rank, world=self.world,
                          max_batches=nvb // self.world, prefetch=cfg.prefetch)
        self.steps_per_epoch = math.ceil(len(self.train) / cfg.accum)
        total = self.steps_per_epoch * cfg.epochs
        self.total = cfg.sched_steps if cfg.sched_steps > 0 else total
        self.max_steps = cfg.max_steps if cfg.max_steps > 0 else total
        if not self.streaming and self.max_steps > total:
            raise ValueError(f"max_steps {self.max_steps} exceeds the data: {total} steps in {cfg.epochs} epoch(s); raise --epochs")
        self.opt, self.sched = self.make_opt()
        self.step, self.best = 0, math.inf
        self.ema = {float(d): [p.detach().float().clone() for p in self.net.parameters()] for d in cfg.ema.split(",") if d}
        if self.ema and self.ddp:
            raise NotImplementedError("--ema runs use one process")
        if cfg.resume:
            ck = torch.load(cfg.resume, map_location=self.dev, weights_only=False)
            self.net.load_state_dict(ck["model"])
            self.opt.load_state_dict(ck["opt"])
            self.sched.load_state_dict(ck["sched"])
            self.step, self.best = ck["step"], ck.get("best", math.inf)
            torch.set_rng_state(ck["torch_rng"].cpu())  # Move the RNG state back to CPU because map_location placed it on the GPU.
            np.random.set_state(ck["np_rng"])
            if self.ema:
                if "ema" not in ck:
                    raise ValueError(f"{cfg.resume} has no EMA weights, so --ema {cfg.ema} cannot resume from it")
                for d, e in self.ema.items():
                    torch._foreach_copy_(e, ck["ema"][str(d)])
            if self.streaming:
                self.train.stream.start, self.train.start_offset = ck["stream"]["shard"], ck["stream"]["offset"]
                self.train.caps = ck["stream"]["caps"]
            else:
                self.train.start = self.step * cfg.accum  # Skip already consumed micro-batches so a resumed run preserves the data order.
        self.log = open(self.dir / "log.jsonl", "a") if self.rank == 0 else None

    def make_opt(self):
        # adamw_parity and lion_parity construct the optimizer and OneCycleLR to match salt's configure_optimizers.
        c = self.cfg
        if c.param == "completep":
            if c.optimizer not in ("adamw_parity", "muon"):
                raise ValueError("completep transfer rules are derived for AdamW (Muon reuses them through Moonlight's RMS match); "
                                 "use --optimizer adamw_parity or muon")
            groups = completep_groups(self.net, c.dim, c.layers, c.lr_max, c.eps, c.wd, c.base_width, c.base_depth, c.depth_lr_exp)
            if c.muon_width_exp != -1.0:
                if c.optimizer != "muon":
                    raise ValueError("--muon_width_exp applies to Muon's hidden layers; use it with --optimizer muon")
                for g in groups:
                    if g["name"] == "hidden":
                        g["lr"] *= (c.dim / c.base_width) ** (c.muon_width_exp + 1)
            if c.optimizer == "muon":
                opt = MuonAdamW(muon_groups(self.net, groups, glu=c.mlp == "glu"), mu=c.muon_mu)
            else:
                opt = torch.optim.AdamW(groups, lr=c.lr_max)
            if c.sched == "wsd":
                f = functools.partial(wsd_factor, total=self.total, warm=c.pct_start, decay=c.decay_frac,
                                      start=c.lr_initial / c.lr_max, end=c.lr_end / c.lr_max)
                return opt, torch.optim.lr_scheduler.LambdaLR(opt, f)
            if c.sched != "onecycle":
                raise ValueError(f"unknown schedule {c.sched!r}; expected onecycle or wsd")
            # Read max_lr from opt.param_groups because muon_groups can split the MaskFormer decoder's matrices into an extra group.
            sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[g["lr"] for g in opt.param_groups], total_steps=self.total,
                                                        div_factor=c.lr_max / c.lr_initial, final_div_factor=c.lr_initial / c.lr_end,
                                                        pct_start=c.pct_start, cycle_momentum=True)
            return opt, sched
        if c.param != "standard":
            raise ValueError(f"unknown parametrization {c.param!r}; expected standard or completep")
        if c.optimizer == "adamw_parity":
            opt = torch.optim.AdamW(self.net.parameters(), lr=c.lr_initial, weight_decay=c.wd)
        elif c.optimizer == "lion_parity":
            opt = Lion(self.net.parameters(), lr=c.lr_initial, weight_decay=c.wd)
        else:
            raise ValueError(f"unknown optimizer {c.optimizer!r}; expected adamw_parity or lion_parity")
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=c.lr_max, total_steps=self.total, div_factor=c.lr_max / c.lr_initial,
                                                    final_div_factor=c.lr_initial / c.lr_end, pct_start=c.pct_start, cycle_momentum=True)
        return opt, sched

    def reduce_mean(self, x):
        if self.ddp:
            x = x.clone()
            dist.all_reduce(x)
            x /= self.world
        return x

    def write(self, rec):
        if self.log is not None:
            self.log.write(json.dumps(rec) + "\n")
            self.log.flush()

    def forward(self, b):
        with torch.autocast(self.dev.type, dtype=torch.bfloat16, enabled=self.cfg.bf16 and self.dev.type == "cuda"):
            out, L = self.fwd(b, reduce=self.reduce_mean if self.ddp else None)
        return out, L

    @torch.no_grad()
    def validate(self):
        self.net.eval()
        tot, n = None, 0
        for b in self.val:
            _, L = self.forward(b)
            v = torch.stack([L[k].float() for k in self.net.task_names + ["loss"]])
            tot = v if tot is None else tot + v
            n += 1
        tot = self.reduce_mean(tot / n)
        self.net.train()
        return dict(zip(self.net.task_names + ["loss"], tot.tolist()))

    def save(self, tag, val):
        if self.rank != 0:
            return
        ck = {"model": self.net.state_dict(), "opt": self.opt.state_dict(), "sched": self.sched.state_dict(), "step": self.step,
              "best": self.best, "cfg": asdict(self.cfg), "val": val, "torch_rng": torch.get_rng_state(), "np_rng": np.random.get_state()}
        if self.streaming:
            ck["stream"] = {"shard": self.train.shard, "offset": self.train.offset, "caps": self.train.caps}
        if self.ema:
            ck["ema"] = {str(d): e for d, e in self.ema.items()}
        torch.save(ck, self.dir / f"ckpt_{tag}.pt")
        if tag.startswith("step"):
            old = sorted(self.dir.glob("ckpt_step*.pt"), key=lambda p: int(p.stem.split("step")[1]))
            for p in old[:-self.cfg.ckpt_keep]:
                p.unlink()

    def write_ema_run(self, d, e):
        live = [p.detach().clone() for p in self.net.parameters()]
        torch._foreach_copy_([p.data for p in self.net.parameters()], e)
        val = self.validate()
        m = re.fullmatch(r"(.*)_s(\d+)", self.cfg.name)
        tag = "ema" + str(d).split(".")[1]
        name = f"{m[1]}_{tag}_s{m[2]}" if m else f"{self.cfg.name}_{tag}"
        cfg = {**asdict(self.cfg), "name": name}
        out = Path(self.cfg.out) / name
        out.mkdir(parents=True, exist_ok=True)
        json.dump(cfg, open(out / "config.json", "w"), indent=1)
        torch.save({"model": self.net.state_dict(), "step": self.step, "ema_of": self.cfg.name, "ema_decay": d}, out / f"ckpt_step{self.step}.pt")
        json.dump({"name": name, "steps": self.step, "params": self.n_params, "final_val": val, "ema_of": self.cfg.name, "ema_decay": d,
                   "config": cfg}, open(out / "summary.json", "w"), indent=1)
        self.write({"step": self.step, "ema_decay": d, **{f"val_ema/{k}": v for k, v in val.items()}})
        torch._foreach_copy_([p.data for p in self.net.parameters()], live)

    def fit(self):
        c = self.cfg
        self.write({"event": "start", "params": self.n_params, "steps_total": self.total, "max_steps": self.max_steps, "caps": self.train.caps,
                    "world": self.world, "micro": c.micro, "accum": c.accum})
        acc = {k: torch.zeros((), device=self.dev) for k in self.net.task_names + ["loss"]}
        cnt = torch.zeros(3, device=self.dev, dtype=torch.float64)
        flops = torch.zeros((), device=self.dev, dtype=torch.float64)
        nb, t0, micro_i = 0, time.time(), self.step * c.accum
        self.opt.zero_grad(set_to_none=True)
        val = None
        for b in self.train:
            pos = micro_i % len(self.train)
            last = (pos + 1) % c.accum == 0 or pos == len(self.train) - 1
            ctx = self.model.no_sync() if self.ddp and not last else torch.enable_grad()
            with ctx:
                _, L = self.forward(b)
                (L["loss"] / c.accum).backward()
            for k in acc:
                acc[k] += L[k].detach().float()
            cnt += b["counts"].sum(0).double()
            nt = b["counts"][:, 0].long()
            flops += train_flops(b["counts"].long(), c.registers, c, (nt * (nt - 1)).sum())
            nb += 1
            micro_i += 1
            if not last:
                continue
            self.opt.step()
            self.sched.step()
            self.opt.zero_grad(set_to_none=True)
            self.step += 1
            if self.ema:
                ema_update(self.ema, list(self.net.parameters()), self.step)
            if self.step % c.log_every == 0 or self.step == self.max_steps:
                if self.dev.type == "cuda":
                    torch.cuda.synchronize(self.dev)
                dt = time.time() - t0
                jets = nb * c.micro * self.world
                rec = {"step": self.step, "lr": self.sched.get_last_lr()[0], "beta1": self.opt.param_groups[0]["betas"][0],
                       **{f"train/{k}": (v / nb).item() for k, v in acc.items()},
                       "gls_w": L["gls_weights"].tolist(), "jets_per_s": jets / dt,
                       "tokens_per_s": (cnt.sum().item() * self.world + c.registers * jets) / dt,
                       "constituents_per_s": cnt.sum().item() * self.world / dt,
                       "mfu": flops.item() * self.world / dt / (PEAK * self.world), "time": time.time()}
                if self.dev.type == "cuda":
                    rec["mem_GiB"] = torch.cuda.max_memory_allocated(self.dev) / 2**30
                self.write(rec)
                for k in acc:
                    acc[k].zero_()
                cnt.zero_(); flops.zero_()
                nb, t0 = 0, time.time()
            if self.step % c.val_every == 0 or self.step == self.max_steps:
                tv = time.time()
                val = self.validate()
                self.write({"step": self.step, **{f"val/{k}": v for k, v in val.items()}, "val_time_s": time.time() - tv})
                is_best = val["jets_classification"] < self.best
                self.best = min(self.best, val["jets_classification"])  # Update self.best before saving so resuming from this checkpoint restores the updated best loss.
                self.save(f"step{self.step}", val)
                if is_best:
                    self.save("best", val)
                t0 = time.time()
            elif c.ckpt_every and self.step % c.ckpt_every == 0:
                self.save(f"step{self.step}", None)
            if self.step >= self.max_steps:
                break
        if self.rank == 0:
            summ = {"name": c.name, "steps": self.step, "params": self.n_params, "best_val_jets_classification": self.best, "final_val": val,
                    "config": asdict(c)}
            json.dump(summ, open(self.dir / "summary.json", "w"), indent=1)
            for d, e in self.ema.items():
                self.write_ema_run(d, e)
        if self.ddp:
            dist.destroy_process_group()


if __name__ == "__main__":
    Run(parse()).fit()
