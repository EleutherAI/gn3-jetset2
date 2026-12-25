import itertools
import math
import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.attention import SDPBackend, sdpa_kernel

try:
    from flash_attn import flash_attn_varlen_qkvpacked_func
except ImportError:
    flash_attn_varlen_qkvpacked_func = None

MAX_TRK = 40  # JetSet2 stores at most 40 tracks per jet.

STREAMS = ("trk", "flow", "el")
FLASH = {"deterministic": False}


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)).type_as(x) * self.weight


class Dense(nn.Module):
    def __init__(self, sizes):
        super().__init__()
        layers = []
        for i in range(len(sizes) - 1):
            layers.append(nn.Linear(sizes[i], sizes[i + 1]))
            if i != len(sizes) - 2:
                layers.append(nn.SiLU())
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class InitNet(nn.Module):
    def __init__(self, n_in, dim):
        super().__init__()
        self.net = Dense([n_in, dim, dim])


class Attention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.dim, self.heads, self.hd = dim, heads, dim // heads
        self.scale = 1 / math.sqrt(self.hd)
        self.q_norm, self.k_norm, self.v_norm = RMSNorm(self.hd), RMSNorm(self.hd), RMSNorm(self.hd)
        self.in_proj_weight = nn.Parameter(torch.empty(3 * dim, dim))
        self.in_proj_bias = nn.Parameter(torch.empty(3 * dim))
        self.out_proj = nn.Linear(dim, dim)
        nn.init.xavier_uniform_(self.in_proj_weight)
        nn.init.zeros_(self.in_proj_bias)

    def forward(self, x, cu, maxlen, bias=None):
        qkv = F.linear(x, self.in_proj_weight, self.in_proj_bias).view(-1, 3, self.heads, self.hd)
        dtype = qkv.dtype
        q, k, v = qkv.unbind(1)
        qkv = torch.stack([self.q_norm(q), self.k_norm(k), self.v_norm(v)], 1).to(dtype)
        if bias is not None:
            return self.out_proj(self._biased(qkv, cu, bias).reshape(-1, self.dim))
        if x.is_cuda:
            o = flash_attn_varlen_qkvpacked_func(qkv, cu, maxlen, 0.0, softmax_scale=self.scale, deterministic=FLASH["deterministic"])
        else:
            o = torch.zeros(qkv.shape[0], self.heads, self.hd, dtype=qkv.dtype)
            bounds = cu.tolist()
            with sdpa_kernel(backends=[SDPBackend.MATH]):
                for a, b in zip(bounds[:-1], bounds[1:]):
                    if b > a:
                        qq, kk, vv = (t.transpose(0, 1).unsqueeze(0) for t in qkv[a:b].unbind(1))
                        o[a:b] = F.scaled_dot_product_attention(qq, kk, vv, scale=self.scale)[0].transpose(0, 1)
        return self.out_proj(o.reshape(-1, self.dim))

    # Use scaled_dot_product_attention with a float mask because compiled FlexAttention in PyTorch 2.12 produces wrong gradients for a captured bias table.
    def _biased(self, qkv, cu, bias):
        table, tl = bias["table"], bias["tl"]
        if qkv.is_cuda:
            idx, inv, mask = bias["pad_idx"], bias["pad_inv"], bias["mask"]
            B, Lp = mask.shape[0], mask.shape[-1]
            T, w = qkv.shape[0], 3 * self.heads * self.hd
            x = _Remap.apply(qkv.reshape(T, w), idx, inv).view(B, Lp, 3, self.heads, self.hd)
            q, k, v = (t.transpose(1, 2) for t in x.unbind(2))
            o = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=self.scale).transpose(1, 2)
            return _Remap.apply(o.reshape(B * Lp, self.heads * self.hd), inv, idx).view(T, self.heads, self.hd)
        o = torch.zeros(qkv.shape[0], self.heads, self.hd, dtype=qkv.dtype)
        bounds = cu.tolist()
        with sdpa_kernel(backends=[SDPBackend.MATH]):
            for j, (a, b) in enumerate(zip(bounds[:-1], bounds[1:])):
                if b <= a:
                    continue
                mask = torch.zeros(1, self.heads, b - a, b - a, dtype=qkv.dtype)
                if j < table.shape[0]:
                    nt = int((tl[a:b] >= 0).sum())  # Tracks precede flows, electrons, and register tokens in each jet's sequence.
                    mask[0, :, :nt, :nt] = table[j, :, :nt, :nt].to(qkv.dtype)
                qq, kk, vv = (t.transpose(0, 1).unsqueeze(0) for t in qkv[a:b].unbind(1))
                o[a:b] = F.scaled_dot_product_attention(qq, kk, vv, attn_mask=mask, scale=self.scale)[0].transpose(0, 1)
        return o


class PairBias(nn.Module):
    def __init__(self, heads, hidden, trk_mean, trk_std, eta_mean, eta_std, cap=0.0):
        super().__init__()
        self.cap = cap
        self.net = Dense([5, hidden, hidden, heads])
        nn.init.zeros_(self.net.net[-1].weight)
        nn.init.zeros_(self.net.net[-1].bias)
        self.register_buffer("trk_mean", torch.as_tensor(trk_mean, dtype=torch.float32))
        self.register_buffer("trk_std", torch.as_tensor(trk_std, dtype=torch.float32))
        self.eta_mean, self.eta_std = eta_mean, eta_std

    def forward(self, trk, jet_eta, ix, B):
        raw = trk[:, :5].float() * self.trk_std + self.trk_mean  # Salt's first five track inputs: d0, z0SinTheta, dphi, deta, and qOverP.
        eta = jet_eta.float()[ix["trk_jet_c"]] * self.eta_std + self.eta_mean + raw[:, 3]
        pt = 1.0 / raw[:, 4].abs().clamp(min=1e-9) / torch.cosh(eta)  # Track pT is in MeV because qOverP is in 1/MeV.
        i, j = ix["pair_i"], ix["pair_j"]
        deta, dphi = eta[i] - eta[j], torch.remainder(raw[i, 2] - raw[j, 2] + math.pi, 2 * math.pi) - math.pi
        dr = torch.sqrt(deta**2 + dphi**2)
        m2 = 2 * pt[i] * pt[j] * (torch.cosh(deta) - torch.cos(dphi))
        kt = torch.minimum(pt[i], pt[j]) * dr
        f = torch.stack([torch.log(dr + 1e-4), torch.log1p(m2 / 1e6), torch.log1p(kt / 1e3),
                         torch.asinh(raw[i, 0] - raw[j, 0]), torch.asinh(raw[i, 1] - raw[j, 1])], -1)
        val = self.net(f).float()
        if self.cap:
            val = self.cap * torch.tanh(val / self.cap)
        val = val * ix["pair_valid"].unsqueeze(-1)
        heads = val.shape[-1]
        li, lj = ix["trk_local"][i].clamp(min=0), ix["trk_local"][j].clamp(min=0)
        idx = (ix["pair_jet"] * MAX_TRK + li) * MAX_TRK + lj
        # Padded pairs have zero value after masking, so index_add into clamped slot 0 does not alter valid entries.
        flat = torch.zeros(B * MAX_TRK * MAX_TRK, heads, device=trk.device, dtype=torch.float32).index_add(0, idx, val)
        return flat.view(B, MAX_TRK, MAX_TRK, heads).permute(0, 3, 1, 2)


class GLU(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.in_proj = nn.Linear(dim, 2 * hidden)
        self.out_proj = nn.Linear(hidden, dim)
        self.activation = nn.SiLU()

    def forward(self, x):
        x1, x2 = self.in_proj(x).chunk(2, dim=-1)
        return self.out_proj(self.activation(x1) * x2)


class MLP(nn.Module):
    def __init__(self, dim, hidden, activation=nn.GELU):
        super().__init__()
        self.in_proj = nn.Linear(dim, hidden)
        self.out_proj = nn.Linear(hidden, dim)
        self.activation = activation()

    def forward(self, x):
        return self.out_proj(self.activation(self.in_proj(x)))


MAX_TOK = 40 + 50 + 10  # JetSet2 pads each jet to 40 tracks, 50 flows, and 10 electrons.


# Because idx is injective on real rows, gathering through its inverse map inv gives the exact backward pass.
# Gathering through inv avoids the slow atomic index_add in index_select's default backward pass.
class _Remap(torch.autograd.Function):
    @staticmethod
    def forward(ctx, src, idx, inv):
        ctx.save_for_backward(inv)
        return torch.cat([src, src.new_zeros(1, src.shape[1])]).index_select(0, idx)

    @staticmethod
    def backward(ctx, g):
        (inv,) = ctx.saved_tensors
        return torch.cat([g, g.new_zeros(1, g.shape[1])]).index_select(0, inv), None, None


def _padded_layout(table, cu, B, R, T):
    Lp = -(-(MAX_TOK + R) // 16) * 16  # Round up to a multiple of 16 so the memory-efficient scaled_dot_product_attention kernel can run.
    L = cu[1:B + 1] - cu[:B]
    ar = torch.arange(Lp, device=cu.device)
    valid = ar[None, :] < L[:, None]
    idx = torch.where(valid, cu[:B, None] + ar[None, :], torch.full_like(cu[:B, None], T)).reshape(-1)
    slots = torch.arange(B * Lp, device=cu.device)
    inv = torch.full((T + 1,), B * Lp, device=cu.device, dtype=torch.long).scatter(0, idx, slots)[:T]
    mask = F.pad(table, (0, Lp - MAX_TRK, 0, Lp - MAX_TRK)).masked_fill(~valid[:, None, None, :], float("-inf"))
    return {"pad_idx": idx, "pad_inv": inv, "mask": mask.to(torch.bfloat16 if torch.is_autocast_enabled("cuda") else table.dtype)}


def fourier_features(x, k):
    u = torch.sign(x) * torch.log1p(x.abs())
    f = u.unsqueeze(-1) * (2.0 ** torch.arange(k, device=x.device, dtype=x.dtype))
    return torch.cat([torch.sin(f), torch.cos(f)], -1).flatten(-2)


class Residual(nn.Module):
    def __init__(self, fn, dim, pre):
        super().__init__()
        self.fn = fn
        if pre:
            self.norm = RMSNorm(dim)


class Layer(nn.Module):
    def __init__(self, dim, heads, hidden, depth, branch=1.0, mlp="glu"):
        super().__init__()
        self.depth = depth
        self.branch = branch
        self.attn = Residual(Attention(dim, heads), dim, depth == 0)
        self.dense = Residual(GLU(dim, hidden) if mlp == "glu" else MLP(dim, hidden), dim, depth == 0)
        if depth > 0:
            self.norm = RMSNorm(dim)

    def forward(self, x, cu, maxlen, bias=None):
        a = self.branch
        if self.depth == 0:
            x = x + a * self.attn.fn(self.attn.norm(x), cu, maxlen, bias)
            return x + a * self.dense.fn(self.dense.norm(x))
        x = x + a * self.attn.fn(x, cu, maxlen, bias)
        h = self.norm(x)
        return h + a * self.dense.fn(h)


class Encoder(nn.Module):
    def __init__(self, dim, out_dim, layers, heads, hidden, registers, branch=1.0, mlp="glu"):
        super().__init__()
        self.layers = nn.ModuleList([Layer(dim, heads, hidden, i, branch, mlp) for i in range(layers)])
        self.registers = nn.Parameter(torch.normal(torch.zeros((registers, dim)), std=1e-4))
        self.out_proj = nn.Linear(dim, out_dim)
        self.out_norm = RMSNorm(out_dim)


class Pool(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.gate_nn = nn.Linear(dim, 1)


class Task(nn.Module):
    def __init__(self, sizes):
        super().__init__()
        self.net = Dense(sizes)


def h_device(b):
    return b["jet_x"].device


def segment_softmax_pool(g, x, lengths):
    m = torch.segment_reduce(g, "max", lengths=lengths, axis=0, unsafe=True)
    e = torch.exp(g - torch.repeat_interleave(m, lengths, dim=0, output_size=g.shape[0]))
    s = torch.segment_reduce(e, "sum", lengths=lengths, axis=0, unsafe=True)
    w = e / torch.repeat_interleave(s, lengths, dim=0, output_size=g.shape[0])
    return torch.segment_reduce(w * x, "sum", lengths=lengths, axis=0, unsafe=True)


MF_QUERIES, MF_CLASSES = 5, 2  # Salt's MaskFormer.yaml uses 5 object queries and 2 object classes (b and c), with index 2 for no object.
MF_W = {"class": 2.0, "mask_ce": 10.0, "dice": 2.0}  # Loss and matching-cost weights from salt's MaskFormer.yaml.
MF_NULL_WEIGHT = 0.5  # Salt's null_class_weight for the no-object class.


class _MHA(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.h, self.hd = heads, dim // heads
        self.q, self.kv, self.o = nn.Linear(dim, dim), nn.Linear(dim, 2 * dim), nn.Linear(dim, dim)
        a = (6 / (dim + 3 * dim)) ** 0.5  # Match salt's xavier_uniform initialization and zero bias on its joint [3 * dim, dim] in-projection.
        for lin in (self.q, self.kv):
            nn.init.uniform_(lin.weight, -a, a)
            nn.init.zeros_(lin.bias)

    def forward(self, xq, xkv, allow=None):
        B, Lq, D = xq.shape
        q = self.q(xq).view(B, Lq, self.h, self.hd).transpose(1, 2)
        k, v = (t.transpose(1, 2) for t in self.kv(xkv).view(B, xkv.shape[1], 2, self.h, self.hd).unbind(2))
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=None if allow is None else allow[:, None])
        return self.o(o.transpose(1, 2).reshape(B, Lq, D))


def _mf_masks(x, q, mask_net):
    return torch.einsum("bqe,ble->bql", mask_net(q), x)


# Matches salt's MaskDecoderLayer.
class MaskDecoderLayer(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.q_ca, self.q_sa, self.kv_ca = _MHA(dim, heads), _MHA(dim, heads), _MHA(dim, heads)
        self.q_dense, self.kv_dense = MLP(dim, 2 * dim, nn.SiLU), MLP(dim, 2 * dim, nn.SiLU)
        self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)

    def forward(self, q, kv, kv_valid, mask_net):
        allow = (_mf_masks(kv, q, mask_net).sigmoid() > 0.9).detach() & kv_valid[:, None, :]
        allow = allow | (~allow.any(-1, keepdim=True) & kv_valid[:, None, :])  # Match salt by letting any query with no track above p = 0.9 attend to all valid tracks.
        q = q + self.q_ca(q, kv, allow)
        q = q + self.q_sa(q, q)
        q = q + self.q_dense(q)
        kv = kv + self.kv_ca(kv, q)  # Omit the mask because salt's transposed mask allows every query.
        kv = kv + self.kv_dense(kv)
        return self.norm1(q), self.norm2(kv)


class MaskDecoder(nn.Module):
    def __init__(self, dim, heads=8, layers=3, queries=MF_QUERIES):
        super().__init__()
        self.q0 = nn.Parameter(torch.randn(queries, dim))
        self.layers = nn.ModuleList([MaskDecoderLayer(dim, heads) for _ in range(layers)])
        # Match salt's default Dense module, which uses one hidden layer of size 2 * dim with ReLU when hidden_layers is omitted.
        self.class_net = nn.Sequential(nn.Linear(dim, 2 * dim), nn.ReLU(), nn.Linear(2 * dim, MF_CLASSES + 1))
        self.mask_net = nn.Sequential(nn.Linear(dim, 2 * dim), nn.ReLU(), nn.Linear(2 * dim, dim))
        self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)

    def forward(self, x, valid):
        B, L, D = x.shape
        q, x = self.norm1(self.q0.expand(B, -1, -1).to(x.dtype)), self.norm2(x)
        x = torch.cat([x, x.new_zeros(B, 1, x.shape[-1])], 1)  # Match salt by appending a zero token after LayerNorm so a jet with no tracks still has an attention key.
        valid = torch.cat([valid, valid.new_ones(B, 1)], 1)
        for layer in self.layers:
            q, x = layer(q, x, valid, self.mask_net)
        return self.class_net(q), _mf_masks(x, q, self.mask_net)[:, :, :L]


_PERMS = torch.tensor(list(itertools.permutations(range(MF_QUERIES))))  # Enumerate all 120 query permutations so the GPU computes the exact minimum-cost matching without a CPU solver.


def mf_targets(vtx, org, valid):
    L = vtx.shape[1]
    sv = (vtx >= 1) & valid
    same = (vtx[:, :, None] == vtx[:, None, :]) & sv[:, :, None] & sv[:, None, :]
    first = sv & ~torch.tril(same, diagonal=-1).any(-1)
    n = same.sum(-1)
    nb = (same & (org == 3)[:, None, :]).sum(-1)
    nc = (same & ((org == 4) | (org == 5))[:, None, :]).sum(-1)
    hf = torch.maximum(nb, nc)
    is_obj = first & (hf > 0) & (hf >= n - nb - nc)
    score = n * is_obj - torch.arange(L, device=vtx.device) / (2 * L)
    top = score.topk(MF_QUERIES, dim=1).indices
    ok = is_obj.gather(1, top)
    cls = torch.where(ok, torch.where(nb.gather(1, top) >= nc.gather(1, top), 0, 1), MF_CLASSES)
    masks = same.gather(1, top[..., None].expand(-1, -1, L)) & ok[..., None]
    return cls, masks, ok


def mf_match(C):
    perms = _PERMS.to(C.device)
    tot = C.transpose(1, 2)[:, torch.arange(C.shape[2], device=C.device)[None, :], perms].sum(-1)
    return perms[tot.argmin(1)]


def mf_loss(logits, mask_logits, cls, masks, ok, valid):
    m = mask_logits.float()
    vf = valid.float()[:, None, :]
    t = masks.float()
    L = m.shape[-1]
    with torch.no_grad():
        prob = logits.float().softmax(-1)
        c_cls = -prob.gather(2, cls[:, None, :].expand(-1, prob.shape[1], -1).clamp(max=MF_CLASSES))
        pos, neg = F.softplus(-m) * vf, F.softplus(m) * vf
        c_bce = (torch.einsum("bql,btl->bqt", pos, t) + torch.einsum("bql,btl->bqt", neg, 1 - t)) / L
        sg = m.sigmoid() * vf
        c_dice = 1 - (2 * torch.einsum("bql,btl->bqt", sg, t) + 1) / (sg.sum(-1)[..., None] + t.sum(-1)[:, None, :] + 1)
        C = (MF_W["class"] * c_cls + MF_W["mask_ce"] * c_bce + MF_W["dice"] * c_dice) * ok[:, None, :]
        q_of_t = mf_match(C)
    qcls = torch.full_like(cls, MF_CLASSES).scatter(1, q_of_t, cls)
    qok = torch.zeros_like(ok).scatter(1, q_of_t, ok)
    qt = torch.zeros_like(t).scatter(1, q_of_t[..., None].expand_as(t), t)
    w = torch.ones(MF_CLASSES + 1, device=m.device)
    w[-1] = MF_NULL_WEIGHT
    l_cls = F.cross_entropy(logits.float().reshape(-1, MF_CLASSES + 1), qcls.reshape(-1), weight=w)
    nq = qok.sum().clamp(min=1)
    bce = (F.binary_cross_entropy_with_logits(m, qt, reduction="none") * vf).sum(-1) / L
    sg = m.sigmoid() * vf
    dice = 1 - (2 * (sg * qt).sum(-1) + 1) / (sg.sum(-1) + qt.sum(-1) + 1)
    return MF_W["class"] * l_cls + MF_W["mask_ce"] * (bce * qok).sum() / nq + MF_W["dice"] * (dice * qok).sum() / nq


class Tagger(nn.Module):
    def __init__(self, n_in=(24, 5, 28), n_jet=2, dim=512, out_dim=256, layers=4, heads=8, hidden=1024, registers=8,
                 head=(128, 64, 32), n_cls=6, n_origin=8, jet_cw=None, origin_cw=None, branch=1.0, mlp="glu", pool="attn",
                 fourier=0, fourier_cols=(0, 1, 5, 6), pair_bias=False, pair_norm=None, pair_hidden=64, pair_cap=0.0,
                 vertex_mf=False, loss_mix="gls", task_boost=None):
        super().__init__()
        if loss_mix not in ("gls", "sum"):
            raise ValueError(f"unknown loss_mix {loss_mix!r}; expected gls or sum")
        self.loss_mix, self.task_boost = loss_mix, dict(task_boost or {})
        if pair_bias and pair_norm is None:
            raise ValueError("pair_bias needs pair_norm: the norm_dict mean/std of the first five track inputs and of jet eta")
        if mlp not in ("glu", "gelu") or pool not in ("attn", "mean"):
            raise ValueError(f"unknown knob value: mlp={mlp!r}, pool={pool!r}")
        self.R, self.n_jet, self.pool, self.fourier, self.fourier_cols = registers, n_jet, pool, fourier, list(fourier_cols)
        n_in = (n_in[0] + 2 * fourier * len(fourier_cols), *n_in[1:])
        self.init_nets = nn.ModuleList([InitNet(n + n_jet, dim) for n in n_in])
        self.encoder = Encoder(dim, out_dim, layers, heads, hidden, registers, branch, mlp)
        self.pair = PairBias(heads, pair_hidden, cap=pair_cap, **pair_norm) if pair_bias else None
        self.pool_net = Pool(out_dim)
        g = out_dim + n_jet
        self.tasks = nn.ModuleList([Task([g, *head, n_cls]), Task([g + out_dim, *head, n_origin]),
                                    Task([g + 2 * out_dim, *head, 1]), Task([g, *head, 1])])
        self.register_buffer("jet_cw", torch.as_tensor(jet_cw if jet_cw is not None else [1.0] * n_cls, dtype=torch.float32))
        self.register_buffer("origin_cw", torch.as_tensor(origin_cw if origin_cw is not None else [1.0] * n_origin, dtype=torch.float32))
        self.task_names = ["jets_classification", "track_origin", "track_vertexing", "jet_pt_regression"]
        # Construct self.mf last so shared modules consume the same RNG draws as the base model for a given seed.
        # Retain the unused pairwise vertexing head in self.tasks for the same reason.
        self.mf = MaskDecoder(out_dim) if vertex_mf else None
        if vertex_mf:
            self.task_names[2] = "vertex_mf"
        if set(self.task_boost) - set(self.task_names):
            raise ValueError(f"task_boost names {sorted(set(self.task_boost) - set(self.task_names))} are not tasks: {self.task_names}")

    def forward(self, b, compute_loss=True, reduce=None):
        ix = b["ix"]
        jx = b["jet_x"].float()
        B = jx.shape[0]
        hs = []
        for net, s in zip(self.init_nets, STREAMS):
            x = b[s].float()
            if s == "trk" and self.fourier:
                x = torch.cat([x, fourier_features(x[:, self.fourier_cols], self.fourier)], -1)
            ctx = jx.index_select(0, ix[f"{s}_jet_c"])
            hs.append(net.net(torch.cat([ctx, x], -1)))
        reg = self.encoder.registers.unsqueeze(0).expand(B, -1, -1).reshape(B * self.R, self.encoder.registers.shape[-1])
        # Match salt, where appending fp32 learned register tokens promotes the concatenated stream to fp32 under bf16 autocast.
        h = torch.cat([*hs, reg], 0).index_select(0, ix["gather"])
        bias = self._pair_bias(b, ix, B, h.shape[0]) if self.pair is not None else None
        for layer in self.encoder.layers:
            h = layer(h, ix["cu"], ix["maxlen"], bias)
        h = self.encoder.out_norm(self.encoder.out_proj(h))
        if self.pool == "attn":
            g = self.pool_net.gate_nn(h).float()
            pooled = segment_softmax_pool(g, h, ix["seg_len"])[:B]
        else:
            pooled = torch.segment_reduce(h.float(), "mean", lengths=ix["seg_len"], axis=0, unsafe=True)[:B].to(h.dtype)
        grep = torch.cat([pooled, jx], -1)
        t_jet, t_org, t_vtx, t_reg = self.tasks
        out = {"jets_classification": t_jet.net(grep), "jet_pt_regression": t_reg.net(grep)}
        ht = h.index_select(0, ix["trk_pos"])
        tctx = grep.index_select(0, ix["trk_jet_c"])
        out["track_origin"] = t_org.net(torch.cat([tctx, ht], -1))
        if self.mf is not None:
            loc = ix["trk_local"]
            real = loc >= 0
            slot = torch.where(real, ix["trk_jet_c"] * MAX_TRK + loc, torch.full_like(loc, B * MAX_TRK))
            xt = ht.new_zeros(B * MAX_TRK + 1, ht.shape[1]).index_copy(0, slot, ht)[:-1].view(B, MAX_TRK, -1)
            tvalid = torch.zeros(B * MAX_TRK + 1, dtype=torch.bool, device=ht.device).index_copy(0, slot, real)[:-1].view(B, MAX_TRK)
            out["mf_logits"], out["mf_masks"] = self.mf(xt, tvalid)
            out["mf_slot"], out["mf_valid"] = slot, tvalid
            if not compute_loss:
                return out, None
            return out, self.losses(out, b, reduce)
        l0 = t_vtx.net.net[0]
        gd, od = grep.shape[1], ht.shape[1]
        wc, wi, wj = l0.weight[:, :gd], l0.weight[:, gd:gd + od], l0.weight[:, gd + od:]
        a, c = F.linear(ht, wi), F.linear(ht, wj)
        cj = F.linear(grep, wc, l0.bias)
        # Gather in fp32 so the backward index_add over about 180 pairs per jet accumulates in fp32, as salt's per-pair matmul does.
        # Keep the projections a, c, and cj in the autocast dtype, as salt does.
        z = (a.float().index_select(0, ix["pair_i"]) + c.float().index_select(0, ix["pair_j"])
             + cj.float().index_select(0, ix["pair_jet"]))
        out["track_vertexing"] = t_vtx.net.net[1:](z)
        if not compute_loss:
            return out, None
        return out, self.losses(out, b, reduce)

    def _pair_bias(self, b, ix, B, T):
        dev = h_device(b)
        tl = torch.full((T,), -1, device=dev, dtype=torch.long).scatter(0, ix["trk_pos"], ix["trk_local"])
        bias = {"table": self.pair(b["trk"], b["jet_x"][:, 1], ix, B), "tl": tl}
        if dev.type == "cuda":
            bias.update(_padded_layout(bias["table"], ix["cu"].long(), B, self.R, T))
        return bias

    @staticmethod
    def _pair_vertexing_loss(out, b, ix):
        vtx = b["trk_vtx"].long()
        vi, vj = vtx.index_select(0, ix["pair_i"]), vtx.index_select(0, ix["pair_j"])
        match = ((vi == vj) & (vi >= 0) & (vj >= 0) & ix["pair_valid"]).float()
        o = b["trk_origin"].long()
        wt = torch.clip(sum((o == k).long() for k in (3, 4, 5)), 0, 1) - (o == 1).long()
        pw = (1 + (wt.index_select(0, ix["pair_i"]) & wt.index_select(0, ix["pair_j"]))) * ix["pair_valid"].long()
        bce = F.binary_cross_entropy_with_logits(out["track_vertexing"].squeeze(-1), match, reduction="none")
        return (bce * pw).sum() / match.sum()

    def losses(self, out, b, reduce=None):
        ix = b["ix"]
        L = {}
        L["jets_classification"] = F.cross_entropy(out["jets_classification"], b["flavour"].long(), weight=self.jet_cw)
        org = b["trk_origin"].long()
        org = torch.where(org == -2, torch.full_like(org, -1), org)
        L["track_origin"] = F.cross_entropy(out["track_origin"], org, weight=self.origin_cw, ignore_index=-1)
        if self.mf is not None:
            B = out["mf_valid"].shape[0]
            pad = lambda a: a.new_full((B * MAX_TRK + 1,), -1).index_copy(0, out["mf_slot"], a)[:-1].view(B, MAX_TRK)
            cls, masks, ok = mf_targets(pad(b["trk_vtx"].long()), pad(b["trk_origin"].long()), out["mf_valid"])
            L["vertex_mf"] = mf_loss(out["mf_logits"], out["mf_masks"], cls, masks, ok, out["mf_valid"])
        else:
            L["track_vertexing"] = self._pair_vertexing_loss(out, b, ix)
        tgt = b["pt_target"].float().unsqueeze(1)
        sw = torch.isfinite(tgt).to(tgt.dtype)
        tgt = torch.nan_to_num(tgt, nan=0.0, posinf=0.0, neginf=0.0)
        L["jet_pt_regression"] = torch.nanmean(F.l1_loss(out["jet_pt_regression"], tgt, reduction="none") * sw)
        sub = torch.stack([L[k] for k in self.task_names])
        with torch.no_grad():
            gl = sub.to(torch.promote_types(sub.dtype, torch.float32))
            if reduce is not None:
                gl = reduce(gl)
            # In salt's GLS loss mode, task t receives weight G / (n L_t), where G is the geometric mean of the n task losses L_t.
            w = torch.exp(torch.log(gl).mean()) / (len(self.task_names) * gl) if self.loss_mix == "gls" else torch.ones_like(gl)
            w = w * gl.new_tensor([self.task_boost.get(k, 1.0) for k in self.task_names])
        L["loss"] = (w * sub).sum()
        L["gls_weights"] = w.detach()
        return L
