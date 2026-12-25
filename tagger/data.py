import json, queue, threading, time
from pathlib import Path
import numpy as np
import torch

STREAMS = ("trk", "flow", "el")
NFEAT = {"trk": 24, "flow": 5, "el": 28}  # Input feature counts from salt's GN3 config, before any columns added with --extra.
JET_KEYS = ("jet_x", "flavour", "pt_target", "weight", "counts")
PAD_GROUP = 16  # Split padding into 16-token segments to avoid quadratic attention cost on one large padding block.


class Shard:
    def __init__(self, path):
        self.path = Path(path)
        self.meta = json.load(open(self.path / "meta.json"))
        self.n = self.meta["n_jets"]
        keys = list(JET_KEYS) + list(STREAMS) + [f"{s}_off" for s in STREAMS] + ["trk_origin", "trk_vtx", "src_idx"]
        self.a = {k: np.load(self.path / f"{k}.npy", mmap_mode="r") for k in keys}

    def read(self, i0, i1):
        a = self.a
        out = {k: np.asarray(a[k][i0:i1]) for k in JET_KEYS}
        for s in STREAMS:
            o0, o1 = int(a[f"{s}_off"][i0]), int(a[f"{s}_off"][i1])
            out[s] = np.asarray(a[s][o0:o1])
            if s == "trk":
                out["trk_origin"] = np.asarray(a["trk_origin"][o0:o1])
                out["trk_vtx"] = np.asarray(a["trk_vtx"][o0:o1])
        return out

    def capacities(self, B, starts):
        c = self.a["counts"]
        caps = {}
        for si, s in enumerate(STREAMS):
            off = np.asarray(self.a[f"{s}_off"])
            caps[s] = int((off[starts + B] - off[starts]).max())
        nt = np.asarray(c[:, 0]).astype(np.int64)
        pc = np.concatenate([[0], np.cumsum(nt * (nt - 1))])
        caps["pairs"] = int((pc[starts + B] - pc[starts]).max())
        return caps


def assemble(counts, caps, R, device):
    counts = counts.to(device=device, dtype=torch.int64)
    B = counts.shape[0]
    n = {s: counts[:, i] for i, s in enumerate(STREAMS)}
    tot = {s: n[s].sum() for s in STREAMS}
    ar = torch.arange(B + 1, device=device)
    jet, local = {}, {}
    for s in STREAMS:
        rep = torch.cat([n[s], (caps[s] - tot[s]).view(1)])
        jet[s] = torch.repeat_interleave(ar, rep, output_size=caps[s])
        start = torch.cat([torch.zeros(1, dtype=torch.int64, device=device), torch.cumsum(n[s], 0)])
        local[s] = torch.arange(caps[s], device=device) - start[jet[s]]
    L = n["trk"] + n["flow"] + n["el"] + R
    T = L.sum()
    S = torch.cumsum(L, 0) - L
    cap_tok = sum(caps[s] for s in STREAMS)
    Tcap = cap_tok + R * B
    within = {"trk": torch.zeros_like(L), "flow": n["trk"], "el": n["trk"] + n["flow"]}
    pad_base = {"trk": T, "flow": T + caps["trk"] - tot["trk"], "el": T + caps["trk"] - tot["trk"] + caps["flow"] - tot["flow"]}
    dest = []
    for s in STREAMS:
        real = jet[s] < B
        jc = jet[s].clamp(max=B - 1)
        d_real = S[jc] + within[s][jc] + local[s]
        d_pad = pad_base[s] + local[s]
        dest.append(torch.where(real, d_real, d_pad))
    r = torch.arange(R, device=device)
    dest.append((S + n["trk"] + n["flow"] + n["el"]).repeat_interleave(R) + r.repeat(B))
    dest = torch.cat(dest)
    gather = torch.empty_like(dest)
    gather[dest] = torch.arange(Tcap, device=device)
    k_pad = (cap_tok + PAD_GROUP - 1) // PAD_GROUP
    cu_real = torch.cat([torch.zeros(1, dtype=torch.int64, device=device), torch.cumsum(L, 0)])
    cu_pad = torch.clamp(T + PAD_GROUP * torch.arange(1, k_pad + 1, device=device), max=Tcap)
    cu = torch.cat([cu_real, cu_pad]).to(torch.int32)
    seg_len = torch.cat([L, (Tcap - T).view(1)])
    nt = n["trk"]
    real_t = jet["trk"] < B
    jt = jet["trk"].clamp(max=B - 1)
    rep_t = torch.where(real_t, nt[jt] - 1, torch.zeros_like(jt))
    P = rep_t.sum()
    rep_all = torch.cat([rep_t, (caps["pairs"] - P).view(1)])
    owner = torch.repeat_interleave(torch.arange(caps["trk"] + 1, device=device), rep_all, output_size=caps["pairs"])
    pstart = torch.cat([torch.zeros(1, dtype=torch.int64, device=device), torch.cumsum(rep_all, 0)])
    pvalid = owner < caps["trk"]
    oc = owner.clamp(max=caps["trk"] - 1)
    k = torch.arange(caps["pairs"], device=device) - pstart[owner]
    la = local["trk"][oc]
    partner = k + (k >= la).long()
    tstart = torch.cat([torch.zeros(1, dtype=torch.int64, device=device), torch.cumsum(nt, 0)])
    pj = tstart[jt[oc]] + partner
    pi = torch.where(pvalid, oc, torch.zeros_like(oc))
    pj = torch.where(pvalid, pj, torch.zeros_like(pj))
    return {"gather": gather, "cu": cu, "maxlen": 40 + 50 + 10 + R, "seg_len": seg_len,
            "trk_jet_c": jet["trk"].clamp(max=B - 1), "flow_jet_c": jet["flow"].clamp(max=B - 1), "el_jet_c": jet["el"].clamp(max=B - 1),
            "trk_pos": dest[:caps["trk"]], "trk_local": torch.where(real_t, local["trk"], torch.full_like(local["trk"], -1)),
            "pair_i": pi, "pair_j": pj, "pair_jet": jt[pi], "pair_valid": pvalid}


def pad_block(blk, caps):
    out = {k: blk[k] for k in JET_KEYS}
    for s in STREAMS:
        x = np.zeros((caps[s], blk[s].shape[1]), np.float16)
        x[:len(blk[s])] = blk[s]
        out[s] = x
    for k in ("trk_origin", "trk_vtx"):
        y = np.full(caps["trk"], -1, blk[k].dtype)
        y[:len(blk[k])] = blk[k]
        out[k] = y
    return out


def to_torch(blk):
    return {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in blk.items()}


class Loader:
    def __init__(self, paths, B, device, R=8, shuffle=True, seed=0, rank=0, world=1, prefetch=6, max_batches=None, caps=None, epochs=1):
        self.shards = [Shard(p) for p in paths]
        self.B, self.device, self.R, self.shuffle, self.seed = B, torch.device(device), R, shuffle, seed
        self.rank, self.world, self.prefetch, self.max_batches, self.epochs = rank, world, prefetch, max_batches, epochs
        self.blocks = [(si, st) for si, sh in enumerate(self.shards) for st in range(0, sh.n - B + 1, B)]
        if caps is None:
            caps = {}
            for si, sh in enumerate(self.shards):
                starts = np.array([st for s2, st in self.blocks if s2 == si], np.int64)
                for k, v in sh.capacities(B, starts).items():
                    caps[k] = max(caps.get(k, 0), v)
        self.caps = caps
        self.cuda = self.device.type == "cuda"
        self.start = 0

    def __len__(self):
        n = len(self.blocks) // self.world
        return n if self.max_batches is None else min(n, self.max_batches)

    def order(self, epoch):
        idx = np.arange(len(self.blocks))
        if self.shuffle:
            idx = np.random.default_rng(self.seed + epoch).permutation(idx)
        idx = idx[: len(idx) // self.world * self.world][self.rank::self.world]
        return idx[: len(self)]

    def _worker(self, q, epoch, stop, skip=0):
        stream = torch.cuda.Stream(self.device) if self.cuda else None
        for bi in self.order(epoch)[skip:]:
            if stop.is_set():
                return
            si, st = self.blocks[bi]
            blk = pad_block(self.shards[si].read(st, st + self.B), self.caps)
            t = to_torch(blk)
            if self.cuda:
                with torch.cuda.stream(stream):
                    t = {k: v.pin_memory().to(self.device, non_blocking=True) for k, v in t.items()}
                    t["ix"] = assemble(t["counts"], self.caps, self.R, self.device)
                    ev = torch.cuda.Event()
                    ev.record(stream)
                q.put((t, ev))
            else:
                t["ix"] = assemble(t["counts"], self.caps, self.R, self.device)
                q.put((t, None))
        q.put(None)

    def __iter__(self):
        ep0, skip = divmod(self.start, len(self))
        for ep in range(ep0, self.epochs):
            q, stop = queue.Queue(self.prefetch), threading.Event()
            th = threading.Thread(target=self._worker, args=(q, ep, stop, skip if ep == ep0 else 0), daemon=True)
            th.start()
            try:
                while (item := q.get()) is not None:
                    t, ev = item
                    if ev is not None:
                        torch.cuda.current_stream(self.device).wait_event(ev)
                        for v in t.values():
                            if isinstance(v, torch.Tensor):
                                v.record_stream(torch.cuda.current_stream(self.device))
                        for v in t["ix"].values():
                            if isinstance(v, torch.Tensor):
                                v.record_stream(torch.cuda.current_stream(self.device))
                    yield t
            finally:
                stop.set()
                while th.is_alive():
                    try:
                        q.get_nowait()
                    except queue.Empty:
                        time.sleep(0.01)


def exact_batch(path, i0, i1, R=8, device="cpu"):
    sh = Shard(path)
    blk = sh.read(i0, i1)
    caps = {s: len(blk[s]) for s in STREAMS}
    nt = blk["counts"][:, 0].astype(np.int64)
    caps["pairs"] = int((nt * (nt - 1)).sum())
    t = to_torch(blk)
    t["ix"] = assemble(t["counts"], caps, R, torch.device(device))
    return t, sh.a["src_idx"][i0:i1]
