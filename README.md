# GN3 on JetSet2: Training Recipe and Model Size

This repository reproduces the training runs, evaluations, size fit, and figures of our report, [Training Recipe and Model Size for GN3 on JetSet2](REPORT.md).
GN3 is the ATLAS jet-flavor tagger that the ATLAS framework [salt](https://github.com/umami-hep/salt) trains.
JetSet2 is the CERN Open Data record atlas-160006 ([doi:10.7483/OPENDATA.ATLAS.XEVX.LJJ2](https://doi.org/10.7483/OPENDATA.ATLAS.XEVX.LJJ2)).

`tagger/` holds our standalone GN3 implementation and its trainer.
We wrote it fresh against salt's behavior, and it copies no salt code.
It trains GN3's jet classification and three of its auxiliary tasks: track origin, track vertexing, and jet pT regression.
It leaves out salt's track-type and b/c-jet-charge tasks, because JetSet2 has no labels for them.

`configs/suite_plan.json` defines the 19 runs of the report.
`results/` holds what the fit and the figures read: the final validation losses of each run (`runs/<run>/summary.json`, with the run's full trainer config), the paired evaluations (`paired/`), and the rejections (`rejections.json`).

## Environment

Training and evaluation need a CUDA GPU. We trained on single NVIDIA L4 GPUs with CUDA 13.0. The tests, the fit, and the figures run on a CPU.

```bash
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install "torch==2.12.0" --index-url https://download.pytorch.org/whl/cu130
uv pip install -r requirements.txt
git clone https://gitlab.cern.ch/atlas/open-data/jetset2-open-data.git ext/jetset2-open-data
git -C ext/jetset2-open-data checkout b49a3f5d5149178250e3fc0bb43b44a7fbf0c53a
```

The code reads `training/norm_dict.yaml` and `training/class_dict.yaml` from that JetSet2 checkout.
To use a checkout in another folder, set `JETSET2_DIR` to its path.
This repository does not copy those files, because JetSet2 has no license yet.

The salt parity test needs salt at commit bf1e5431, the commit that we compared against. Without salt, pytest skips that test.

```bash
uv pip install "py-lap-solver @ https://files.pythonhosted.org/packages/ba/68/cee363ee62116ef434303904eb214f9c7e8d0105ca6d11fc47a8a08808bb/py_lap_solver-0.1.4-cp312-cp312-manylinux_2_28_x86_64.whl"
uv pip install "salt-ml @ git+https://github.com/umami-hep/salt.git@bf1e5431f6619786aa9dceefc16d7544acc343c5" \
  --extra-index-url https://download.pytorch.org/whl/cu130 --index-strategy unsafe-best-match
```

## Commands

Run every command from the repository root.

1. Fetch the validation file. File 197 of the training files is our validation file, and no run trains on it. The download is 66 GB.

   ```bash
   mkdir -p data
   python tools/fetch.py data/train_197.h5 66428018972 1678512a \
     --path /eos/opendata/atlas/datascience/ATL-SOFT-PUB-2026-002/train/jetset2-release_v1.pp_output_train-full_197.h5
   ```

2. Pack and resample the validation split. Flavor resampling keeps each jet with a probability that moves each flavor's pT and |η| distribution toward a common target, as GN3's training does. The split holds the jets that resampling keeps from the first 1 million jets of file 197. The two hashes must start with `6d89db450022dd22` and `2c3e325c010d9ab7`.

   ```bash
   python -m tagger.convert data/train_197.h5 data/packed/val_197_1M --stop 1000000 --nproc 12
   python -m tools.resample_packed data/packed/val_197_1M data/packed/val_197_1M_rs configs/resample_c2.yaml 197
   sha256sum data/packed/val_197_1M_rs/src_idx.npy data/packed/val_197_1M_rs/flavour.npy
   ```

3. Train one run of `configs/suite_plan.json`, for example `w10x144mu`. The trainer downloads the training files over xrootd and resamples each file as it packs it. It keeps at most two packed files and one raw file on disk. Each run uses each jet at most once. Where a run sets no value, the script uses CompleteP, seed 11, and our schedule: 8% warmup from LR / 100, then cosine decay to LR / 10. When the plan names a `paired_ref` run, the script then compares the two runs on the same 245 validation batches of 2,000 jets.

   ```bash
   bash scripts/train.sh w10x144mu
   ```

4. Evaluate light-jet and c-jet rejection at 70% and 77% b-jet efficiency, on the ttbar jets of 20 to 250 GeV in the validation split.

   ```bash
   python -m tools.rejection_table runs/rejections.json runs/predictions w512lion w512mu w6x192mu w8x168mu w10x144mu
   ```

5. Fit the compute-optimal model size. The script prints the exponent (0.505) and Tables 1 and 2 of the report, and it writes `results/size_fit.json`.

   ```bash
   python -m tools.size_fit
   ```

6. Draw the three figures of the report into `figures/`.

   ```bash
   python -m tools.make_figures --out figures
   ```

Steps 5 and 6 read only `results/`.

Run the tests on a CPU:

```bash
CUDA_VISIBLE_DEVICES= python -m pytest tests
```

## How Each Artifact Was Made

- `results/runs/<run>/summary.json`: `bash scripts/train.sh <run>`. The trainer writes it after the last step.
- `results/runs/<run>_ema<digits>*/summary.json`: the same command, which evaluates the EMA weights of each decay in `--ema` after the last step.
- `results/runs/<run>/log.jsonl`: the same command. The trainer appends one record per event, with the fields below.
- `results/paired/<run>.json` for the 8 runs that name a `paired_ref` in `configs/suite_plan.json`: the same command, which ends with `python -m tools.paired_eval runs/<paired_ref> runs/<run> runs/<run>/paired_eval_<run>.json`.
- `results/paired/w6x192mu.json`: `python -m tools.paired_eval runs/w512mu runs/w6x192mu results/paired/w6x192mu.json`.
- `results/paired/w1024mu.json`: `python -m tools.paired_eval runs/w512mu runs/w1024mu results/paired/w1024mu.json`.
- `results/paired/cl384mu_seeds.json`: `python -m tools.paired_eval runs/cl384mu_s11 runs/cl384mu_s12 results/paired/cl384mu_seeds.json`.
- `results/rejections.json`: `python -m tools.rejection_table <out> runs/predictions <runs>`, in four calls for four groups of runs. We merged their rows and removed a GPU-temperature field.
- `results/size_fit.json`: `python -m tools.size_fit`.
- `figures/fig1_rejection_relative_to_gn3`, `figures/fig2_paired_loss_change`, and `figures/fig3_compute_optimal_size` (`.pdf` and `.png`): `python -m tools.make_figures --out figures`.

The run outputs recorded the paths of the machines that ran them. We rewrote those paths relative to the repository root and changed nothing else.

Each line of a `log.jsonl` file is one JSON record. Every run logged training records every 100 optimizer steps.

| Field | Unit | Written |
| --- | --- | --- |
| `event` (`"start"`), `params`, `steps_total`, `max_steps`, `world`, `micro`, `accum` | the start marker; parameters; optimizer steps; optimizer steps; processes; jets per micro-batch; micro-batches per optimizer step | once, when the process starts |
| `caps` | padding capacity per micro-batch, in tracks (`trk`), flows (`flow`), electrons (`el`), and track pairs (`pairs`); `null` for a streamed run, which sets them from its first file | once, when the process starts |
| `step` | optimizer steps completed | in every record after the start record |
| `lr` | learning rate of the first parameter group, which holds the hidden matrices under CompleteP | every 100 optimizer steps and after the last step |
| `beta1` | first-moment coefficient of that group, which OneCycleLR cycles | every 100 optimizer steps and after the last step |
| `train/jets_classification`, `train/track_origin`, `train/track_vertexing`, `train/jet_pt_regression`, `train/loss` | loss, no unit, averaged over the micro-batches since the previous training record | every 100 optimizer steps and after the last step |
| `gls_w` | GLS weights of the four tasks, in the order above, for the last micro-batch | every 100 optimizer steps and after the last step |
| `jets_per_s`, `constituents_per_s`, `tokens_per_s` | jets, constituents (tracks, flows, and electrons), and tokens (constituents plus 8 register tokens per jet) per second of wall time since the previous training record | every 100 optimizer steps and after the last step |
| `mfu` | training FLOPs per second divided by 165 × 10¹² FLOP/s | every 100 optimizer steps and after the last step |
| `time` | Unix time in seconds | every 100 optimizer steps and after the last step |
| `mem_GiB` | peak GPU memory that PyTorch allocated, in GiB | every 100 optimizer steps and after the last step, on a GPU |
| `val/<task>`, `val/loss` | loss, no unit, averaged over the batches of the 490,000 validation jets | every `val_every` optimizer steps (`configs/suite_plan.json`) and after the last step |
| `val_time_s` | seconds of validation | every `val_every` optimizer steps and after the last step |
| `ema_decay`, `val_ema/<task>`, `val_ema/loss` | EMA decay; loss, no unit, of the EMA weights on the same validation jets | once per decay, after the last step |

Seven logs begin when their run resumed from a checkpoint, because the earlier records stayed on a cloud machine that we lost: `w512lion` (from step 4,800), `w1024mu` (4,600), `w6x192mu` (19,300), `w8x168mu` (20,400), `w10x144mu` (20,100), `w256` (15,500), and `cl6x192mu_s11` (7,200).

## Parity with Salt

- **Optimizer steps.** On a CPU, our trainer and salt's `configure_optimizers` take bitwise identical steps on the 11.7-million-parameter GN3 model for 12 steps, with Lion and with AdamW (`tests/test_optim.py`).
- **Gradients.** On synthetic jets in fp32 on a CPU, the largest gradient error of any tensor was 9.9 × 10⁻⁷ of that tensor's largest gradient entry for 256 jets (seed 0), and 2.1 × 10⁻⁶ for 512 jets (seed 1). The total losses of salt and the port were equal. The port's packed inputs round each input to fp16, and with them the largest error is about 3 × 10⁻⁴. `tools/grad_parity.py` repeats this check. Its synthetic jets differ from those of our run, and on them it gives 9.4 × 10⁻⁷ and 1.8 × 10⁻⁶.
- **Validation loss.** With the same weights, the validation losses in salt and in our port differ by 6 × 10⁻⁹ relative.
- **Training.** Salt and our port start from the same weights and train on the same 4 million jets for 1,000 iterations. A salt copy with each weight multiplied by (1 + 2⁻⁹ ε), with ε drawn from a standard normal distribution, is the reference for bf16 rounding noise. After 1,000 iterations, on 200,000 jets of file 197, our port's total validation loss is 0.054% above salt's, and the perturbed copy's is 0.041% above. Each task's loss is within about 0.1% of salt's. We ran this test on one NVIDIA RTX 4080 Laptop GPU (12 GB) at micro-batch 1,000 with 4 accumulated micro-batches, because salt at micro-batch 2,000 does not fit in 12 GB. It took 1 hour 37 minutes. `tools/lockstep_parity.py` repeats this test.
- **Throughput.** On one NVIDIA L4 GPU, the compiled port trains GN3 on 6,886 jets per second and salt on 2,037, at micro-batch 2,000 with 2 accumulated micro-batches.

Both parity scripts need salt (Environment). When salt is missing, or the lockstep test lacks its data or a CUDA GPU, the script prints the reason and exits with status 0.

Run the gradient check on a CPU:

```bash
python -m tools.grad_parity --jets 512 --seed 1
python -m tools.grad_parity --jets 256 --seed 0
```

Build the lockstep inputs, then run the lockstep test on a GPU. The training jets are the first 4 million source jets of training file 175 (29.4 GB), in the order of their packed copy. The validation jets are the first 200,000 jets of `data/packed/val_197_1M` from step 2 of Commands.

```bash
mkdir -p data/lockstep
python tools/fetch.py data/train_175.h5 29432682407 9663232a \
  --path /eos/opendata/atlas/datascience/ATL-SOFT-PUB-2026-002/train/jetset2-release_v1.pp_output_train-full_175.h5
python -m tagger.convert data/train_175.h5 data/packed/train_175_6M --stop 6000000 --permute --seed 1756 --nproc 12
python tools/subset_packed.py data/packed/train_175_6M data/packed/train_175_first4M 0 4000000
python tools/packed_to_salt_h5.py data/packed/train_175_first4M data/lockstep/train4M.h5 4000000 data/lockstep/view_train4M
python tools/packed_to_salt_h5.py data/packed/val_197_1M data/lockstep/val200k.h5 200000 data/lockstep/view_val
python -m tools.lockstep_parity data/lockstep/train4M.h5 data/lockstep/view_train4M data/lockstep/val200k.h5 \
  data/lockstep/view_val runs/lockstep.json
```

## License

This repository is under the Apache License 2.0 (`LICENSE`). `configs/salt/GN3EPCLV01_jetset2.yaml` comes from salt and stays under salt's MIT License (`NOTICE`).

## Credits

- [salt](https://github.com/umami-hep/salt) (MIT License, Copyright 2024 CERN). Our port follows salt's GN3 model and training. `configs/salt/GN3EPCLV01_jetset2.yaml` is derived from salt's `GN3EPCLV01.yaml` and keeps salt's copyright and permission notice.
- JetSet2: the [CERN Open Data record](https://doi.org/10.7483/OPENDATA.ATLAS.XEVX.LJJ2) and the [jetset2-open-data repository](https://gitlab.cern.ch/atlas/open-data/jetset2-open-data).
- Muon by Keller Jordan, with the update scale of Moonlight ([arXiv:2502.16982](https://arxiv.org/abs/2502.16982)).
- CompleteP and the JetSet2 scaling laws ([arXiv:2610.06784](https://arxiv.org/abs/2610.06784)).
