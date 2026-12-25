# Training Recipe and Model Size for GN3 on JetSet2

This repository holds the code to reproduce the training runs, evaluations, model-size fit, and figures in our report, [Training Recipe and Model Size for GN3 on JetSet2](REPORT.md).
GN3 is the ATLAS jet-flavor tagger trained with the ATLAS framework [salt](https://github.com/umami-hep/salt).
JetSet2 is the CERN Open Data record atlas-160006 ([doi:10.7483/OPENDATA.ATLAS.XEVX.LJJ2](https://doi.org/10.7483/OPENDATA.ATLAS.XEVX.LJJ2)).

Here pT denotes a jet's transverse momentum.
`tagger/` contains our standalone GN3 port and its trainer.
We wrote the port and trainer from scratch to match salt's behavior, and we copied no salt code.
The code in `tagger/` trains GN3 on jet classification and three auxiliary tasks: track origin, track vertexing, and jet pT regression.
The code in `tagger/` omits salt's track-type and b/c-jet-charge tasks because JetSet2 has no labels for those two tasks.

A paired evaluation compares two runs on identical validation batches.
Background rejection is the inverse of the fraction of background jets that pass a fixed b-jet efficiency threshold.
`configs/suite_plan.json` lists the 19 runs in the report.
The scripts `tools/size_fit.py` and `tools/make_figures.py` read stored outputs from `results/`.
`results/` contains each run's final validation losses and full trainer configuration (`runs/<run>/summary.json`), the paired evaluations (`paired/`), and the background rejections (`rejections.json`).

## Environment

Training and evaluation require a CUDA GPU. We trained on single NVIDIA L4 GPUs with CUDA 13.0. The test suite, `tools/size_fit.py`, and `tools/make_figures.py` run on a CPU.

```bash
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install "torch==2.12.0" --index-url https://download.pytorch.org/whl/cu130
uv pip install -r requirements.txt
git clone https://gitlab.cern.ch/atlas/open-data/jetset2-open-data.git ext/jetset2-open-data
git -C ext/jetset2-open-data checkout b49a3f5d5149178250e3fc0bb43b44a7fbf0c53a
```

Our code reads `training/norm_dict.yaml` and `training/class_dict.yaml` from `ext/jetset2-open-data`.
To use a JetSet2 checkout in another directory, assign that directory's path to the environment variable `JETSET2_DIR`.
We omit `training/norm_dict.yaml` and `training/class_dict.yaml` from this repository because JetSet2 has no license yet.

The salt parity test in `tests/test_optim.py` requires salt at commit bf1e5431, which is the commit we compared our port against. When salt is absent, pytest skips the salt parity test.

```bash
uv pip install "py-lap-solver @ https://files.pythonhosted.org/packages/ba/68/cee363ee62116ef434303904eb214f9c7e8d0105ca6d11fc47a8a08808bb/py_lap_solver-0.1.4-cp312-cp312-manylinux_2_28_x86_64.whl"
uv pip install "salt-ml @ git+https://github.com/umami-hep/salt.git@bf1e5431f6619786aa9dceefc16d7544acc343c5" \
  --extra-index-url https://download.pytorch.org/whl/cu130 --index-strategy unsafe-best-match
```

## Commands

Run every command from the repository root.

1. Download the validation file. File 197 of JetSet2's training files is our validation file, and no training run uses file 197. The download size is 66 GB.

   ```bash
   mkdir -p data
   python tools/fetch.py data/train_197.h5 66428018972 1678512a \
     --path /eos/opendata/atlas/datascience/ATL-SOFT-PUB-2026-002/train/jetset2-release_v1.pp_output_train-full_197.h5
   ```

2. Prepare the validation split from the first 1 million jets of file 197. Packing converts a JetSet2 HDF5 file into normalized NumPy arrays. Here η denotes a jet's pseudorapidity. Flavor resampling keeps each jet with a probability that shifts each flavor's pT and |η| distribution toward a common target, as in GN3's training. The commands pack the first 1 million jets of file 197 and apply flavor resampling to create the validation split. The SHA-256 hash of `data/packed/val_197_1M_rs/src_idx.npy` must start with `6d89db450022dd22`. The SHA-256 hash of `data/packed/val_197_1M_rs/flavour.npy` must start with `2c3e325c010d9ab7`.

   ```bash
   python -m tagger.convert data/train_197.h5 data/packed/val_197_1M --stop 1000000 --nproc 12
   python -m tools.resample_packed data/packed/val_197_1M data/packed/val_197_1M_rs configs/resample_c2.yaml 197
   sha256sum data/packed/val_197_1M_rs/src_idx.npy data/packed/val_197_1M_rs/flavour.npy
   ```

3. Train one run from `configs/suite_plan.json`, for example `w10x144mu`. Here xrootd is the remote file-access protocol over which CERN Open Data serves its files. In a streamed run, the trainer downloads each training file over xrootd, resamples the jets, and packs the file. The trainer keeps at most two packed files and one raw file on disk at once. Each run uses each jet at most once. CompleteP is a parametrization that scales each parameter group's learning rate with model width and depth, so that a learning rate tuned at one model shape can be reused at other shapes. Here LR denotes a run's peak learning rate. When a run entry omits a field, `scripts/train.sh` defaults to CompleteP, seed 11, and our learning-rate schedule. Our learning-rate schedule uses 8% warmup from LR / 100, followed by cosine decay to LR / 10. When a run lists `paired_ref`, `scripts/train.sh` evaluates the `paired_ref` run and the trained run on the same 245 validation batches of 2,000 jets.

   ```bash
   bash scripts/train.sh w10x144mu
   ```

4. Compute background rejections on the validation split. Here ttbar denotes simulated top-quark pair events. The command computes light-jet and c-jet rejection at 70% and 77% b-jet efficiency on ttbar jets of 20 to 250 GeV.

   ```bash
   python -m tools.rejection_table runs/rejections.json runs/predictions w512lion w512mu w6x192mu w8x168mu w10x144mu
   ```

5. Fit the compute-optimal model size. The script `tools/size_fit.py` prints the exponent (0.505) and Tables 1 and 2 of the report. The script also writes `results/size_fit.json`.

   ```bash
   python -m tools.size_fit
   ```

6. Draw the three figures of the report into `figures/`.

   ```bash
   python -m tools.make_figures --out figures
   ```

The commands in Steps 5 and 6 read only files under `results/`.

Run the test suite on a CPU.

```bash
CUDA_VISIBLE_DEVICES= python -m pytest tests
```

## Artifact Generation and Log Format

Here EMA denotes an exponential moving average of a model's training weights.
We generated the stored artifacts with these commands:

- We produced `results/runs/<run>/summary.json` with `bash scripts/train.sh <run>`. The trainer writes this summary file after the last step.
- We produced `results/runs/<run>_ema<digits>*/summary.json` with `bash scripts/train.sh <run>`. After the last step, the trainer evaluates the EMA weights for each decay in `--ema`.
- We produced `results/runs/<run>/log.jsonl` with `bash scripts/train.sh <run>`. The trainer appends one JSON record per event with the fields in the log-record table.
- For the 8 runs that specify `paired_ref` in `configs/suite_plan.json`, we produced `results/paired/<run>.json` with `bash scripts/train.sh <run>`. The training script runs `python -m tools.paired_eval runs/<paired_ref> runs/<run> runs/<run>/paired_eval_<run>.json` at the end.
- We produced `results/paired/w6x192mu.json` with `python -m tools.paired_eval runs/w512mu runs/w6x192mu results/paired/w6x192mu.json`.
- We produced `results/paired/w1024mu.json` with `python -m tools.paired_eval runs/w512mu runs/w1024mu results/paired/w1024mu.json`.
- We produced `results/paired/cl384mu_seeds.json` with `python -m tools.paired_eval runs/cl384mu_s11 runs/cl384mu_s12 results/paired/cl384mu_seeds.json`.
- We produced `results/rejections.json` with `python -m tools.rejection_table <out> runs/predictions <runs>` in four calls for four groups of runs. We then merged the output rows and removed a GPU-temperature field.
- We produced `results/size_fit.json` with `python -m tools.size_fit`.
- We produced `figures/fig1_rejection_relative_to_gn3`, `figures/fig2_paired_loss_change`, and `figures/fig3_compute_optimal_size` (`.pdf` and `.png`) with `python -m tools.make_figures --out figures`.

The saved run outputs recorded paths from the training machines. We rewrote the recorded paths relative to the repository root and changed nothing else.

Each line of a `log.jsonl` file is one JSON record, and every run logged training records every 100 optimizer steps.
OneCycleLR is PyTorch's one-cycle learning-rate schedule.
In salt's GLS loss mode, each task weight equals the geometric mean of the four task losses divided by four times that task's loss.
Register tokens are learned tokens appended to each jet's constituent sequence.
Here FLOPs denotes floating-point operations.
The table lists the fields, units, and write schedule of each `log.jsonl` record.

| Field | Unit | Written |
| --- | --- | --- |
| `event` (`"start"`), `params`, `steps_total`, `max_steps`, `world`, `micro`, `accum` | the start marker; parameters; optimizer steps; optimizer steps; processes; jets per micro-batch; micro-batches per optimizer step | once, when the process starts |
| `caps` | padding capacity per micro-batch, in tracks (`trk`), flows (`flow`), electrons (`el`), and track pairs (`pairs`). For a streamed run, this field is `null` because the trainer computes the capacities from the first file | once, when the process starts |
| `step` | optimizer steps completed | in every record after the start record |
| `lr` | learning rate of the first parameter group, which holds the hidden matrices under CompleteP | every 100 optimizer steps and after the last step |
| `beta1` | first-moment coefficient of the first parameter group, which OneCycleLR cycles | every 100 optimizer steps and after the last step |
| `train/jets_classification`, `train/track_origin`, `train/track_vertexing`, `train/jet_pt_regression`, `train/loss` | loss, no unit, averaged over the micro-batches since the previous training record | every 100 optimizer steps and after the last step |
| `gls_w` | GLS weights of jet classification, track origin, track vertexing, and jet pT regression, in that order, for the last micro-batch | every 100 optimizer steps and after the last step |
| `jets_per_s`, `constituents_per_s`, `tokens_per_s` | jets, constituents (tracks, flows, and electrons), and tokens (constituents plus 8 register tokens per jet) per second of wall time since the previous training record | every 100 optimizer steps and after the last step |
| `mfu` | training FLOPs per second divided by 165 × 10¹² FLOP/s | every 100 optimizer steps and after the last step |
| `time` | Unix time in seconds | every 100 optimizer steps and after the last step |
| `mem_GiB` | peak GPU memory that PyTorch allocated, in GiB | every 100 optimizer steps and after the last step, on a GPU |
| `val/<task>`, `val/loss` | loss, no unit, averaged over the batches of the 490,000 validation jets | every `val_every` optimizer steps (`configs/suite_plan.json`) and after the last step |
| `val_time_s` | seconds of validation | every `val_every` optimizer steps and after the last step |
| `ema_decay`, `val_ema/<task>`, `val_ema/loss` | EMA decay; loss, no unit, of the EMA weights on the 490,000 validation jets | once per decay, after the last step |

Seven `log.jsonl` files begin where their run resumed from a checkpoint because we lost the cloud machine that stored the records before resumption: `w512lion` (from step 4,800), `w1024mu` (4,600), `w6x192mu` (19,300), `w8x168mu` (20,400), `w10x144mu` (20,100), `w256` (15,500), and `cl6x192mu_s11` (7,200).

## Parity with Salt

Here fp32 denotes 32-bit floating point, fp16 denotes 16-bit floating point, and bf16 denotes bfloat16.

- **Optimizer steps.** On a CPU, our trainer and salt's `configure_optimizers` match bitwise for 12 steps on the 11.7-million-parameter GN3 model, with Lion and with AdamW (`tests/test_optim.py`).
- **Gradients.** On synthetic jets in fp32 on a CPU, we compared each parameter tensor's largest gradient error against that tensor's largest gradient entry. The maximum ratio across tensors was 9.9 × 10⁻⁷ for 256 jets (seed 0) and 2.1 × 10⁻⁶ for 512 jets (seed 1). The total losses of salt and our port were equal. Our port's packed inputs round each input to fp16, and packed inputs raise the largest gradient error to about 3 × 10⁻⁴. The script `tools/grad_parity.py` repeats this gradient comparison on synthetic jets that differ from the synthetic jets in our recorded comparison. On the script's synthetic jets, `tools/grad_parity.py` produces 9.4 × 10⁻⁷ for 256 jets (seed 0) and 1.8 × 10⁻⁶ for 512 jets (seed 1).
- **Validation loss.** With identical weights, the validation losses in salt and in our port differ by 6 × 10⁻⁹ relative.
- **Training.** We start salt and our port from identical weights and train both on the same 4 million jets for 1,000 iterations. As a reference for bf16 rounding noise, we also train a perturbed salt copy. We multiply each initial weight of that copy by (1 + 2⁻⁹ ε), where ε follows a standard normal distribution. After 1,000 iterations, we evaluate on 200,000 jets from file 197. Our port's total validation loss is 0.054% above salt's, and the perturbed copy's total validation loss is 0.041% above salt's. Each task's validation loss is within about 0.1% of salt's. We ran this lockstep comparison on one NVIDIA RTX 4080 Laptop GPU (12 GB) at micro-batch 1,000 with 4 accumulated micro-batches. We used micro-batch 1,000 because salt at micro-batch 2,000 exceeds 12 GB of GPU memory. The lockstep comparison took 1 hour 37 minutes. The script `tools/lockstep_parity.py` repeats this lockstep comparison.
- **Throughput.** We timed GN3 training on one NVIDIA L4 GPU at micro-batch 2,000 with 2 accumulated micro-batches. Our compiled port trains at 6,886 jets per second, and salt trains at 2,037 jets per second.

Both `tools/grad_parity.py` and `tools/lockstep_parity.py` require salt ([Environment](#environment)). When salt is absent, or when `tools/lockstep_parity.py` lacks its input files or a CUDA GPU, the script prints the reason and exits with status 0.

Run the gradient comparison on a CPU.

```bash
python -m tools.grad_parity --jets 512 --seed 1
python -m tools.grad_parity --jets 256 --seed 0
```

Create the lockstep input files, then run `tools/lockstep_parity.py` on a GPU. The training jets are the first 4 million source jets of training file 175 (29.4 GB), ordered as in the packed copy `data/packed/train_175_first4M`. The validation jets are the first 200,000 jets of `data/packed/val_197_1M` from step 2 of [Commands](#commands).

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

The Apache License 2.0 (`LICENSE`) applies to this repository. The file `configs/salt/GN3EPCLV01_jetset2.yaml` derives from salt, and salt's MIT License (`NOTICE`) applies to that file.

## Credits

- [salt](https://github.com/umami-hep/salt) (MIT License, Copyright 2024 CERN). Our port implements salt's GN3 model and training procedure. `configs/salt/GN3EPCLV01_jetset2.yaml` derives from salt's `GN3EPCLV01.yaml` and keeps salt's copyright and permission notice.
- JetSet2, from the [CERN Open Data record](https://doi.org/10.7483/OPENDATA.ATLAS.XEVX.LJJ2) and the [jetset2-open-data repository](https://gitlab.cern.ch/atlas/open-data/jetset2-open-data).
- The Muon optimizer by Keller Jordan, with Moonlight's update scale ([arXiv:2502.16982](https://arxiv.org/abs/2502.16982)).
- CompleteP and the JetSet2 scaling laws ([arXiv:2610.06784](https://arxiv.org/abs/2610.06784)).
