import json
import sys
from pathlib import Path

import numpy as np

from tagger.resample import ResampleConfig, accept
from tools.subset_packed import write_subset


def main() -> None:
    src, out, cfg_path, seed = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], int(sys.argv[4])
    if json.loads((src / "meta.json").read_text()).get("resample"):
        raise ValueError(f"{src} is already resampled")
    cfg = ResampleConfig.load(cfg_path)
    sel = np.flatnonzero(accept(np.load(src / "weight.npy"), np.load(src / "flavour.npy"), cfg, seed))
    n_src = len(np.load(src / "src_idx.npy", mmap_mode="r"))
    n_tok = write_subset(src, out, sel, {"resample": {"config": cfg_path, "clip": cfg.clip, "seed": seed, "n_source": n_src,
                                                      "accepted": int(len(sel))}})
    print(json.dumps({"n_jets": int(len(sel)), "accepted_fraction": round(len(sel) / n_src, 4), "n_tokens": n_tok}))


if __name__ == "__main__":
    main()
