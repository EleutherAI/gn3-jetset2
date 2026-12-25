import sys

import h5py
import numpy as np
import yaml

STREAM = {"jets": None, "tracks": "tracks", "flows": "flows", "electrons": "electrons"}


def main() -> None:
    src, n, extra, out = sys.argv[1], int(sys.argv[2]), yaml.safe_load(open(sys.argv[3])), sys.argv[4]
    res: dict = {}
    with h5py.File(src, "r") as f:
        for k, vs in extra.items():
            x = f[k].fields(vs + ([] if k == "jets" else ["valid"]))[:n]
            if k != "jets":
                x = x[x["valid"]]
            res[k] = {}
            for v in vs:
                a = np.nan_to_num(x[v].astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
                res[k][v] = {"mean": float(a.mean()), "std": float(a.std()) or 1.0}
    yaml.safe_dump(res, open(out, "w"))
    print(yaml.safe_dump(res))


if __name__ == "__main__":
    main()
