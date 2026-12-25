import json
import sys
from pathlib import Path

import numpy as np

JET = ("jet_x", "counts", "flavour", "weight", "pt_target", "dsid", "event", "pt", "eta", "src_idx")
TOK = {"trk": ("trk", "trk_origin", "trk_vtx"), "flow": ("flow",), "el": ("el",)}


def write_subset(src: Path, out: Path, sel: np.ndarray, meta_update: dict) -> dict[str, int]:
    out.mkdir(parents=True, exist_ok=False)
    a = {f.stem: np.load(f, mmap_mode="r") for f in src.glob("*.npy")}
    for k in JET:
        np.save(out / f"{k}.npy", np.asarray(a[k][sel]))
    n_tok = {}
    for s, keys in TOK.items():
        off = np.asarray(a[f"{s}_off"])
        lens = off[sel + 1] - off[sel]
        starts = np.repeat(off[sel], lens)
        idx = starts + (np.arange(lens.sum()) - np.repeat(np.cumsum(lens) - lens, lens))
        for k in keys:
            np.save(out / f"{k}.npy", np.asarray(a[k][idx]))
        np.save(out / f"{s}_off.npy", np.concatenate([[0], np.cumsum(lens)]).astype(off.dtype))
        n_tok[s] = int(lens.sum())
    meta = json.loads((src / "meta.json").read_text())
    meta.update({"n_jets": len(sel), "n_tokens": n_tok, "subset_of": str(src), **meta_update})
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    return n_tok


def main() -> None:
    src, out, lo, hi = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    if len(sys.argv) > 5 and sys.argv[5] != "sorted":
        raise ValueError(f"unknown option {sys.argv[5]!r}; the only option is 'sorted'")
    src_idx = np.load(src / "src_idx.npy", mmap_mode="r")
    sel = np.flatnonzero((src_idx >= lo) & (src_idx < hi))
    if len(sel) != hi - lo:
        raise ValueError(f"{src} holds {len(sel)} jets with source index in [{lo}, {hi}), expected {hi - lo}")
    if len(sys.argv) > 5:
        sel = sel[np.argsort(src_idx[sel], kind="stable")]
    n_tok = write_subset(src, out, sel, {"subset_src_idx": [lo, hi], "source_order": len(sys.argv) > 5})
    print(json.dumps({"n_jets": len(sel), "n_tokens": n_tok}))


if __name__ == "__main__":
    main()
