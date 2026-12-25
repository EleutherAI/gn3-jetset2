import re
from collections.abc import Callable, Iterable

import torch
from torch.optim import Optimizer


# Implements the Lion update from lion-pytorch 0.2.5, which salt uses for GN3.
class Lion(Optimizer):
    def __init__(self, params: Iterable, lr: float = 1e-4, betas: tuple[float, float] = (0.9, 0.99),
                 weight_decay: float = 0.0) -> None:
        if lr <= 0 or not all(0 <= b <= 1 for b in betas):
            raise ValueError(f"invalid Lion settings: lr={lr}, betas={betas}")
        # Store momentum coefficients under "betas" so OneCycleLR cycles beta1 as in salt.
        super().__init__(params, {"lr": lr, "betas": betas, "weight_decay": weight_decay})

    @torch.no_grad()
    def step(self, closure: Callable[[], torch.Tensor] | None = None) -> torch.Tensor | None:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr, wd, (b1, b2) = group["lr"], group["weight_decay"], group["betas"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                if not state:
                    state["exp_avg"] = torch.zeros_like(p)
                m = state["exp_avg"]
                p.mul_(1.0 - lr * wd)
                p.add_(m.mul(b1).add(p.grad, alpha=1.0 - b1).sgn_(), alpha=-lr)
                m.mul_(b2).add_(p.grad, alpha=1.0 - b2)
        return loss


_HIDDEN = re.compile(r"^(init_nets\.\d+\.net\.net\.2\.weight|encoder\.layers\.\d+\.(attn\.fn\.(in_proj_weight|out_proj\.weight)"
                     r"|dense\.fn\.(in_proj|out_proj)\.weight)|encoder\.out_proj\.weight)$")
_QK_GAIN = re.compile(r"^encoder\.layers\.\d+\.attn\.fn\.[qk]_norm\.weight$")


# Applies the CompleteP parameter-group multipliers from arXiv 2610.06784, Table 1 and Eq. 10.
def completep_groups(net: torch.nn.Module, width: int, depth: int, lr: float, eps: float, weight_decay: float,
                     base_width: int = 512, base_depth: int = 4, depth_lr_exp: float = 0.5) -> list[dict]:
    m_n, m_l = width / base_width, depth / base_depth
    d = (base_depth / depth) ** depth_lr_exp
    groups: dict[str, list[torch.nn.Parameter]] = {"hidden": [], "qk_gain": [], "base": []}
    for name, p in net.named_parameters():
        if _HIDDEN.match(name):
            if p.shape[1] % width:
                raise ValueError(f"{name} has fan-in {p.shape[1]}, expected a multiple of the width {width}")
            groups["hidden"].append(p)
        elif _QK_GAIN.match(name):
            groups["qk_gain"].append(p)
        else:
            groups["base"].append(p)
    if not groups["hidden"] or not groups["qk_gain"]:
        raise ValueError("no width-scaled matrices or QK gains found: parameter names changed?")
    return [{"params": groups["hidden"], "lr": lr / m_n * d, "eps": eps / m_l, "weight_decay": weight_decay * m_n, "name": "hidden"},
            {"params": groups["qk_gain"], "lr": lr / m_l * d, "eps": eps / m_l, "weight_decay": weight_decay, "name": "qk_gain"},
            {"params": groups["base"], "lr": lr * d, "eps": eps, "weight_decay": weight_decay, "name": "base"}]


_NS_COEF = (3.4445, -4.7750, 2.0315)  # Quintic Newton-Schulz coefficients from Keller Jordan's Muon and Moonlight.


def newton_schulz5(G: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    a, b, c = _NS_COEF
    X = G.bfloat16()
    tall = X.size(-2) > X.size(-1)
    if tall:
        X = X.mT
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + eps)
    for _ in range(steps):
        A = X @ X.mT
        X = a * X + (b * A + c * A @ A) @ X
    return X.mT if tall else X


class MuonAdamW(Optimizer):
    def __init__(self, groups: list[dict], mu: float = 0.95, betas: tuple[float, float] = (0.9, 0.999)) -> None:
        for g in groups:
            g.setdefault("betas", betas)
            g.setdefault("muon", False)
        super().__init__(groups, {"lr": 1e-3, "weight_decay": 0.0, "eps": 1e-8, "betas": betas})
        self.mu = mu

    @torch.no_grad()
    def step(self, closure: Callable[[], float] | None = None) -> float | None:
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            lr, wd = group["lr"], group["weight_decay"]
            for i, p in enumerate(group["params"]):
                if p.grad is None:
                    continue
                g, st = p.grad, self.state[p]
                if group["muon"]:
                    m = st.setdefault("m", torch.zeros_like(g))
                    m.lerp_(g, 1 - self.mu)
                    u = g.lerp(m, self.mu)  # Apply Nesterov momentum as in Keller Jordan's Muon.
                    k = group["splits"][i]
                    blocks = u.view(k, u.shape[0] // k, *u.shape[1:])
                    o = newton_schulz5(blocks).reshape(p.shape).to(p.dtype)
                    scale = 0.2 * max(blocks.shape[-2], blocks.shape[-1]) ** 0.5  # Moonlight's update scale (arXiv 2502.16982) gives about the root-mean-square magnitude of an AdamW update.
                    p.mul_(1 - lr * wd).add_(o, alpha=-lr * scale)
                else:
                    b1, b2 = group["betas"]
                    t = st["t"] = st.get("t", 0) + 1
                    m = st.setdefault("m", torch.zeros_like(p))
                    v = st.setdefault("v", torch.zeros_like(p))
                    m.lerp_(g, 1 - b1)
                    v.mul_(b2).addcmul_(g, g, value=1 - b2)
                    denom = (v / (1 - b2 ** t)).sqrt_().add_(group["eps"])
                    p.mul_(1 - lr * wd).addcdiv_(m, denom, value=-lr / (1 - b1 ** t))
        return loss


_MF_HIDDEN = re.compile(r"^mf\.layers\.\d+\.((q_ca|q_sa|kv_ca)\.(q|kv|o)|(q_dense|kv_dense)\.(in_proj|out_proj))\.weight$")


def muon_groups(net: torch.nn.Module, groups: list[dict], glu: bool) -> list[dict]:
    names = {id(p): n for n, p in net.named_parameters()}
    out = []
    for g in groups:
        g = dict(g)
        if g.get("name") == "base":
            mf = [p for p in g["params"] if _MF_HIDDEN.match(names[id(p)])]
            if mf:
                g["params"] = [p for p in g["params"] if not _MF_HIDDEN.match(names[id(p)])]
                out.append({**g, "params": mf, "name": "mf_hidden", "muon": True,
                            "splits": [2 if names[id(p)].endswith(".kv.weight") else 1 for p in mf]})
        if g.get("name") == "hidden":
            g["muon"] = True
            g["splits"] = [3 if names[id(p)].endswith("attn.fn.in_proj_weight") else
                           2 if glu and names[id(p)].endswith("dense.fn.in_proj.weight") else 1 for p in g["params"]]
            for p, k in zip(g["params"], g["splits"]):
                if p.ndim != 2 or p.shape[0] % k:
                    raise ValueError(f"{names[id(p)]}: shape {tuple(p.shape)} cannot be split into {k} Muon blocks")
        out.append(g)
    return out


# Computes the peak AdamW learning rate from arXiv 2610.06784, Eq. 11, fitted on that paper's salt GN3 variant.
def lr_law(batch_jets: float, tokens: float, eta_base: float = 6.05e-4, b_ref: float = 500, kappa: float = 0.429,
           t_ref: float = 2e7, lam: float = 0.098) -> float:
    return eta_base * (batch_jets / b_ref) ** kappa * (t_ref / tokens) ** lam
