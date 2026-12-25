import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from tagger import stream as S
from tagger.convert import JETSET2

REPO = Path(__file__).resolve().parents[1]
CLASS_DICT = JETSET2 / "training/class_dict.yaml"
N_SHARD = 1024


def _record(path: Path, entries: list[tuple[str, str, int, str]]) -> Path:
    files = [{"filename": n, "uri": f"{S.EOS_PREFIX}/eos/opendata/x/{kind}/{n}", "size": size, "checksum": f"adler32:{a}"}
             for n, kind, size, a in entries]
    path.write_text(json.dumps({"metadata": {"_file_indices": [{"files": files}]}}))
    return path


def test_index_keeps_train_shards_in_number_order_without_the_validation_shard(tmp_path: Path) -> None:
    rec = _record(tmp_path / "r.json", [("jetset2-release_v1.pp_output_train-full_10.h5", "train", 1, "0"),
                                        ("jetset2-release_v1.pp_output_train-full_197.h5", "train", 1, "0"),
                                        ("pp_output_test_ttbar_0.h5", "test/ttbar", 1, "0"),
                                        ("jetset2-release_v1.pp_output_train-full_2.h5", "train", 1, "0")])
    assert [s.name.rsplit("_", 1)[1] for s in S.index_from_record(rec)] == ["2.h5", "10.h5"]


@pytest.fixture(scope="module")
def mirror(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path, Path]:
    tmp = tmp_path_factory.mktemp("stream")
    mir = tmp / "mirror"
    mir.mkdir()
    entries = []
    for k in range(3):
        name = f"jetset2-release_v1.pp_output_train-full_{k}.h5"
        subprocess.run([sys.executable, str(REPO / "tools/make_synth_h5.py"), str(mir / name), str(N_SHARD), str(10 + k)],
                       check=True, capture_output=True)
        entries.append((name, "train", (mir / name).stat().st_size, S.adler32_file(mir / name)))
    rec = _record(tmp / "record.json", entries)
    subprocess.run([sys.executable, str(REPO / "tools/make_synth_h5.py"), str(tmp / "val.h5"), "512", "99"], check=True, capture_output=True)
    subprocess.run([sys.executable, "-m", "tagger.convert", str(tmp / "val.h5"), str(tmp / "data/val"), "--nproc", "2"],
                   check=True, capture_output=True, cwd=REPO)
    return mir, rec, tmp / "data"


def test_stream_uses_every_jet_once_and_bounds_disk(mirror: tuple[Path, Path, Path], tmp_path: Path) -> None:
    mir, rec, _ = mirror
    work = tmp_path / "work"
    peak = []

    def pack(raw: Path, out: Path, seed: int) -> None:
        peak.append(len([p for p in work.iterdir()]))  # Count the raw file being packed together with all packed shards currently in work.
        S.pack_convert(raw, out, seed, nproc=2)

    st = S.ShardStream(S.index_from_record(rec), work, fetch=S.fetch_local(mir), pack=pack, ahead=1)
    seen = []
    for i, path in st:
        src = np.load(path / "src_idx.npy")
        assert sorted(src.tolist()) == list(range(N_SHARD))
        seen.append(i)
        assert not list(work.glob("*.h5")) or len(list(work.glob("*.h5"))) <= 1
    assert seen == [0, 1, 2]
    assert max(peak) <= 2, f"more than ahead + 1 shards on disk at once: {peak}"
    assert not list(work.glob("*.h5")) and not list(work.glob("packed_*"))


def test_streamed_training_resumes_exactly(mirror: tuple[Path, Path, Path], tmp_path: Path) -> None:
    mir, rec, data = mirror
    env = {**os.environ, "PYTHONPATH": str(REPO), "OMP_NUM_THREADS": "1"}
    common = ["-m", "tagger.train", "--device", "cpu", "--bf16", "false", "--deterministic", "true", "--train", f"stream:{rec}",
              "--stream_fetch", f"local:{mir}", "--data_dir", str(data), "--val", "val", "--num_val", "256", "--micro", "64",
              "--accum", "2", "--sched_steps", "24", "--val_every", "10", "--log_every", "1", "--class_dict", str(CLASS_DICT),
              "--out", str(tmp_path)]
    run = lambda name, *a: subprocess.run([sys.executable, *common, "--name", name, "--stream_dir", str(tmp_path / f"st_{name}"), *a],
                                          check=True, capture_output=True, env=env, cwd=REPO)
    run("full", "--max_steps", "24")
    run("part", "--max_steps", "10")  # Stop inside shard 1 because each 1024-jet shard takes 8 steps at 2 x 64 jets.
    ck10 = torch.load(tmp_path / "part/ckpt_step10.pt", map_location="cpu", weights_only=False)
    assert ck10["stream"]["shard"] == 1 and ck10["stream"]["offset"] == 4  # Inspect ckpt_step10.pt before resuming because checkpoint pruning deletes it during the resumed run.
    run("part", "--max_steps", "24", "--resume", str(tmp_path / "part/ckpt_step10.pt"))
    full, part = (torch.load(tmp_path / n / "ckpt_step24.pt", map_location="cpu", weights_only=False) for n in ("full", "part"))
    for k in full["model"]:
        assert torch.equal(full["model"][k], part["model"][k]), k
    loss = {n: {r["step"]: r["train/loss"] for r in map(json.loads, (tmp_path / n / "log.jsonl").read_text().splitlines())
                if "train/loss" in r} for n in ("full", "part")}
    assert loss["full"] == loss["part"] and len(loss["full"]) == 24


def test_streamed_training_with_resampling_resumes_exactly(mirror: tuple[Path, Path, Path], tmp_path: Path) -> None:
    mir, rec, data = mirror
    cd = yaml.safe_load(open(CLASS_DICT))
    cfg = tmp_path / "rs.yaml"  # Synthetic weights follow Exp(1) for every flavor, so clip 2 keeps about 43% of the jets.
    cfg.write_text(yaml.safe_dump({"clip": 2.0, "flavour_mean_weight": [1.0] * 6, "jet_class_weights": cd["jets"]["flavour_label"],
                                   "origin_class_weights": cd["tracks"]["ftagTruthOriginLabel"]}))
    val_h5 = tmp_path / "val.h5"
    subprocess.run([sys.executable, str(REPO / "tools/make_synth_h5.py"), str(val_h5), "768", "98"], check=True, capture_output=True)
    subprocess.run([sys.executable, "-m", "tagger.convert", str(val_h5), str(tmp_path / "data/val_rs"), "--nproc", "2", "--resample", str(cfg)],
                   check=True, capture_output=True, cwd=REPO)
    env = {**os.environ, "PYTHONPATH": str(REPO), "OMP_NUM_THREADS": "1"}
    common = ["-m", "tagger.train", "--device", "cpu", "--bf16", "false", "--deterministic", "true", "--train", f"stream:{rec}",
              "--stream_fetch", f"local:{mir}", "--data_dir", str(tmp_path / "data"), "--val", "val_rs", "--num_val", "256",
              "--micro", "64", "--accum", "2", "--sched_steps", "8", "--val_every", "4", "--log_every", "1", "--resample", str(cfg),
              "--out", str(tmp_path)]
    run = lambda name, *a: subprocess.run([sys.executable, *common, "--name", name, "--stream_dir", str(tmp_path / f"st_{name}"), *a],
                                          check=True, capture_output=True, env=env, cwd=REPO)
    run("full", "--max_steps", "8")
    run("part", "--max_steps", "4")  # Stop inside shard 1 because shard 0 keeps about 440 jets, which gives 3 steps at 2 x 64 jets.
    ck4 = torch.load(tmp_path / "part/ckpt_step4.pt", map_location="cpu", weights_only=False)
    assert ck4["stream"]["shard"] == 1
    run("part", "--max_steps", "8", "--resume", str(tmp_path / "part/ckpt_step4.pt"))
    full, part = (torch.load(tmp_path / n / "ckpt_step8.pt", map_location="cpu", weights_only=False) for n in ("full", "part"))
    for k in full["model"]:
        assert torch.equal(full["model"][k], part["model"][k]), k
    assert torch.equal(full["model"]["jet_cw"], torch.tensor(cd["jets"]["flavour_label"], dtype=torch.float32))  # Verify that the model loaded jet class weights from the resampling config.
    loss = {n: {r["step"]: r["train/loss"] for r in map(json.loads, (tmp_path / n / "log.jsonl").read_text().splitlines())
                if "train/loss" in r} for n in ("full", "part")}
    assert loss["full"] == loss["part"] and len(loss["full"]) == 8
    packed = sorted((tmp_path / "st_full").glob("packed_*/meta.json"))
    assert all(json.loads(m.read_text())["resample"]["clip"] == 2.0 for m in packed)


def test_training_refuses_a_split_that_does_not_match_the_resampling(mirror: tuple[Path, Path, Path], tmp_path: Path) -> None:
    _, _, data = mirror
    r = subprocess.run([sys.executable, "-m", "tagger.train", "--device", "cpu", "--data_dir", str(data), "--train", "val", "--val", "val",
                        "--resample", str(REPO / "configs/resample_c2.yaml"), "--out", str(tmp_path), "--name", "x"],
                       capture_output=True, text=True, cwd=REPO, env={**os.environ, "PYTHONPATH": str(REPO)})
    assert r.returncode != 0 and "not resampled" in r.stderr


def test_pack_convert_with_extras_keeps_the_jets_and_appends_the_columns(mirror: tuple[Path, Path, Path], tmp_path: Path) -> None:
    mir, _, _ = mirror
    src = mir / "jetset2-release_v1.pp_output_train-full_0.h5"
    S.pack_convert(src, tmp_path / "base", seed=5, nproc=1)
    S.pack_convert(src, tmp_path / "x", seed=5, nproc=1, extra_vars=str(REPO / "configs/inputs_extra.yaml"),
                   norm_extra=str(REPO / "configs/norm_extra_175.yaml"))
    b, x = tmp_path / "base", tmp_path / "x"
    assert np.array_equal(np.load(b / "src_idx.npy"), np.load(x / "src_idx.npy"))
    tb, tx = np.load(b / "trk.npy"), np.load(x / "trk.npy")
    assert tx.shape[1] == tb.shape[1] + 5 and np.array_equal(tx[:, :tb.shape[1]], tb, equal_nan=True)
    assert np.load(x / "jet_x.npy").shape[1] == np.load(b / "jet_x.npy").shape[1] + 1
    assert json.loads((x / "meta.json").read_text())["variables"]["tracks"][-5:] == yaml.safe_load(open(REPO / "configs/inputs_extra.yaml"))["tracks"]
