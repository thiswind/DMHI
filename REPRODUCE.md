# Reproduction Guide

Three levels, increasing in data requirements.

**Sampling implementation update (2026-12-05).** New builds default to
`--landmark_scheme reliability --landmark_seed 0 --landmark_epsilon 1e-6`.
The supplied observed mask's row means define reliability; probabilities are
proportional to reliability floored at epsilon. Sampling is without replacement,
indices are sorted, and endpoints are not forced. An all-zero mask gives uniform
probabilities. Epsilon is an implementation numerical setting. The landmark seed
is independent of `--seed`; both it and epsilon are recorded in config.json and
the checkpoint. **This new path has not been validated to reproduce the manuscript
tables.** The historical results and platform checks below use the legacy
`stratified` scheme; they are not evidence for reliability sampling.

**Reliability-sweep status (2026-12-05, revised).** The first sweep compared
against `checkpoints/dmhi/*/metrics.json`, which is NOT the paper-table
baseline: 45 of 50 legacy checkpoints embed the retired SPDMetricNet (learned
weights, not loadable by the training-free release), and their recorded
config.json values disagree with the actual embedder parameters for several
domains (e.g. r_L 0.12 recorded as 0.3). The paper-table baseline is
`runs/rebuild_r31/` (12 domains x 3 seeds, training-free, stratified).
Against that true baseline, the reliability path (landmark_seed=0, r_L=0.3)
is worse by >5% on 8 domains (up to +120% on breizh_rs), flat on
physionet2012 (-3.8%) and nanodrone (+0.3%). Validation-set tuning
(`scripts/tune_r2_validation.py`, val-mask seed+3, pre-registered grid,
test untouched) with r_L=0.4 improves mocap_karate from +82.9% to +37.6%
but does not close the gap. Root cause: reference masks are fully observed
(row means all 1.0), so Eq. (7) reduces to uniform sampling and loses the
time-stratified coverage of the legacy scheme. Landmark-seed sensitivity at
fixed settings is ±11% (val MAE 0.0952 ± 0.0107 over 8 seeds on mocap),
so honest reporting requires multi-seed mean ± std; single-seed runs
demonstrate determinism, not performance. Files:
`results/revision-r1/r2_reliability_sweep.json`,
`results/revision-r1/r2_tuning/`. These are diagnostics, not paper results.

The legacy `stratified`, `uniform`, and `random` schemes remain available.
Loading an old checkpoint with no landmark fields retains the legacy stratified
compatibility default and marks `landmark_metadata_complete=False`; missing
metadata does not establish sampling provenance. A checkpoint claiming
`reliability` but missing its seed or epsilon is rejected. Historical config.json
files lacking these fields likewise do not describe the new path: when rebuilding
those runs, explicitly pass `--landmark_scheme stratified`. For a new-path sanity
check, use `--landmark_scheme reliability` and a separate output directory.
The pipeline still builds one reference chart from the top-five most-observed
samples and passes their union mask to the embedder. Reliability is computed
from that supplied reference mask; this update does not establish equivalence
to constructing a separate chart from each sequence's own mask.

## Frozen-manuscript reference path (experimental)

`src/dmhi/method/manuscript.py` provides `impute_manuscript(X, M, settings)`
for one sequence, independently of the historical reference-chart pipeline.
It implements the computational equations with explicit numerical settings,
fixed-budget projected optimization, and dense matrices. It is not a validated
reproduction of the frozen manuscript's tables or runtime/complexity claims.
Unsupported inputs fail explicitly; seeds are never retried to obtain success.

Use `scripts/evaluate_manuscript.py --help` for the evaluation entry point.
Supply an NPZ with explicitly named data and native-mask fields, an independent
fixed NPY evaluation mask, and an output JSON path. Optional settings are a JSON
object matching `ManuscriptSettings`; the report records settings, input hashes,
software versions, per-window failures, and timings. Missing windows are never
silently removed from a full-data score.

The initial Gait check used the first three windows and an existing fixed mask.
With reference defaults, all three were unsupported due to zero-degree landmark
nodes. An explicit search-window change from 10 to 100 yielded two successful
windows and one failure; this is not a full-data accuracy result. A local legacy
Gait checkpoint failed to load because it contains retired learned-metric
weights. These checks do not establish the provenance or validity of other
checkpoints and do not substantiate any frozen-manuscript table.

> **Historical table reproduction:** Level 2 describes the historical checkpoint
> evaluation route, not verification of the new frozen-manuscript path. Checkpoint
> compatibility and provenance must be checked before interpreting its results.
> Level 1 rebuilding is a sanity check; see the platform note below.

## Level 0 — smoke test (no data, seconds)

```bash
pip install -e .            # or: pip install -r requirements.txt
python tests/test_smoke.py
```

Builds a `RiemannianImputer` on the synthetic `src/dmhi/utils/sample/` set and checks
the pipeline end to end: finite errors, observed entries preserved. Torch is
**not** required for this level (or for Level 1): the deployed path is pure
NumPy/SciPy closed form.

## Level 1 — evaluate a paper domain end to end (minutes, no downloads)

**Ten of the paper's twelve reported domains ship inside this repository**
under `data/processed/` (see `data/DATA.md`); nothing to download. DMHI is
**training-free**: `scripts/build_checkpoint.py` runs no model training
in the default configuration: it deterministically constructs the
checkpoint artifacts (Stage I manifold chart via spectral decomposition plus
a fixed-schedule landmark refinement; Stage II graph-Tikhonov operator in
closed form; no learned weights, no validation early-stopping) in seconds
on a laptop CPU, then `evaluate.py`
applies the paper protocol (block missingness, length 20, deterministic):

```bash
python scripts/build_checkpoint.py --dataset gas_home --seed 7 \
    --landmark_scheme stratified --out_dir checkpoints/local

python scripts/evaluate.py --run_dir checkpoints/local/gas_home_seed7 \
    --block_size 20 --rate 0.9 --seed 7
```

Paper protocol reminder: Tables II/III are **rho=0.9, L=20, mask seed =
seed+2, mean over the per-domain seed set** (see `results/README.md`).
`--rate` selects the missing rate, `--mask_seed` overrides the mask RNG seed
if you need to probe mask sensitivity.

**Reference values for this exact run** (gas_home, seed 7, `n_eval=18000`,
mean-fill MAE 0.5816; paper protocol is mask seed = seed+2):

| where you rebuild the checkpoint | MAE | MSE | RMSE | MD |
|---|---|---|---|---|
| x86-64 Linux (the paper's stack) | 0.051789 | 0.020789 | 0.144185 | 0.198525 |
| arm64 macOS (Accelerate *or* OpenBLAS numpy) | 0.146519 | 0.094725 | 0.307775 | 0.560508 |

Both rows beat mean-fill by 4x; see the platform note below for why they
differ and which one matches the paper's printed cell (0.051, the x86-64
row). Do not compare a rebuilt-on-arm64 number against the paper's tables.

**What is deterministic, and what is platform-sensitive.** Two different
claims must not be conflated:

1. *Inference is deterministic and portable.* Given a checkpoint and a mask,
   imputation is deterministic; re-evaluating the same released checkpoint
   reproduces the paper's table numbers bit-for-bit on x86-64. Verified
   on Linux for this archive (all 36 runs, OpenBLAS / numpy 2.2.6) and,
   on the superseded v0.2.0 archive (whose 36 run values are identical
   to this archive's), on native Windows 11 (all 36 runs, Python 3.14 /
   numpy 2.4.3 / scipy 1.17.1 / scikit-learn 1.8.0) and in a Linux
   spot-check under scipy 1.16.3 / scikit-learn 1.9.0 that also matches.
   On arm64 (Apple Silicon) the printed cells drift by at most 0.003
   absolute, up to 3 in the third decimal (measured on this archive: 14
   of 48 cells on an M4 under numpy 2.5.5 / scipy 1.16.3; 15 of 48 on
   the v0.2.0 archive under numpy 2.5.5 / scipy 1.18.1 and identically
   under numpy 2.2.6 / scipy 1.16.1; the count tracks the BLAS/LAPACK
   build, not the package versions), with no change to any ranking or
   conclusion. No GPU is needed at inference.
2. *Checkpoint construction is deterministic per machine but not portable
   across CPU architectures.* Re-running `build_checkpoint.py` twice on the
   same machine reproduces all six printed decimals (verified on an Apple
   M4 and on a Linux/x86-64 server, and bit-identically across numpy 2.x
   and numpy 1.26 on the same M4). Across architectures (arm64 vs x86-64),
   floating-point SIMD reduction orders differ; Stage I's spectral
   decompositions pick different bases inside near-degenerate subspaces,
   and the iterative landmark refinement amplifies the bit-level
   differences, so metrics can shift visibly: on gas_home, seed 7, from
   0.0518 (x86-64 Linux, matching the paper cell) to 0.1465 (arm64 macOS,
   under both Accelerate and OpenBLAS numpy builds). Rebuilding on a
   non-x86-64 machine prints a NOTE pointing here. This is a property of
   the closed-form construction, not of any training procedure.

For numbers that line up with the paper's tables on any machine, use the
released checkpoints (Level 2), or rebuild on x86-64 Linux.

To target a specific reported cell, take its hyperparameters from the run's
own `config.json` inside the release zip (see `configs/README.md`: the files
under `configs/` follow an older schema, cover only 27 of the 36 release
runs, and are not copies of the released `config.json`). The two DUA-gated
domains (physionet2012, mimic) are covered in `data/DATA.md`.

## Level 2 — released checkpoints + baselines

- **Checkpoints.** The released "Ours" checkpoints for the 12 paper-table
  domains (36 runs: 12 domains x seeds {7, 42, 123}) are distributed as a
  release archive (`dmhi-checkpoints-v0.3.0.zip`, see GitHub *Releases*).
  They were rebuilt with the training-free `build()` on the
  x86-64 server and contain no learned weights; the previous archive
  (`v0.2.0`) was produced by the retired training branch and is superseded.
  The archive was built by the first training-free build pipeline, before
  landmark metadata was added to `config.json` (hence the caveat below).
  The zip stores the run directories flat (`<domain>_seed<N>/`), each with
  `checkpoint.pkl`, `config.json` and `metrics.json` (no top-level README),
  so unpack it into `checkpoints/dmhi/`:

  ```bash
  mkdir -p checkpoints/dmhi
  unzip dmhi-checkpoints-v0.3.0.zip -d checkpoints/dmhi
  # Windows PowerShell equivalent (no unzip on Windows):
  #   tar -xf dmhi-checkpoints-v0.3.0.zip -C checkpoints/dmhi
  ```

  Then evaluate directly (no rebuilding):

  ```bash
  python scripts/evaluate.py --run_dir checkpoints/dmhi/gas_home_seed7 \
      --rate 0.9 --block_size 20 --seed 7
  ```

  (`--deterministic` pins the BLAS thread count and the hash seed; it is an
  optional strictness flag, not needed for exact reproduction.) Each run
  directory carries the `config.json` written when the checkpoint was
  constructed and a `metrics.json` sidecar
  computed at the paper protocol (rho=0.9) on x86-64; the reference value
  for gas_home seed 7 is `MAE=0.051789  MSE=0.020789  RMSE=0.144185
  MD=0.198525`, matching the paper's reported gas_home cell
  (0.051 / 0.020 / 0.143 / 0.197) at the table's three decimals.
  Two caveats on the archived `config.json`, so it is not misread:
  (1) its `missing_rate` is the build-time default `0.7`, not the paper
  protocol; the protocol is `rho=0.9` as recorded in `metrics.json` and
  passed via `--rate 0.9` above. (2) It records `d`, `k`, `k_clle` and
  `embed_epochs` exactly as built, but it was written before landmark
  metadata was added to the config, so it has no `r_L`,
  `landmark_scheme` or `landmark_seed` field. The deployed values are
  `r_L = 0.30` (stored in the pickled imputer) and the legacy `stratified`
  selector (the landmark index set stored in every one of the 36 runs equals
  the `stratified` output for its sequence length). Rebuilding a table cell
  therefore requires `--landmark_scheme stratified --r_L 0.30` in addition
  to the recorded `d`, `k` and `k_clle`; a default rebuild uses Eq. (7)
  sampling and does not reproduce the table (see the status note at the top).
  Evaluating a run overwrites its `metrics.json` with the values computed
  on your machine (on arm64 they differ in the third decimal, see the
  platform note); unpack the zip again to restore the x86-64 sidecars.
  **DUA domains.** The raw arrays for `mimic` / `physionet2012` are not in
  git; during peer review their *processed* arrays ship as a second
  release asset `dmhi-dua-arrays-v0.3.0.zip` (14 MB): unpack it under
  `data/processed/` and every domain in the table becomes reproducible
  with zero flags:

  ```bash
  unzip dmhi-dua-arrays-v0.3.0.zip -d data/processed/
  # Windows: tar -xf dmhi-dua-arrays-v0.3.0.zip -C data/processed/
  python scripts/reproduce_table.py
  ```

  The script evaluates all 12 domains x 3 seeds at the paper protocol and
  prints the complete DMHI row (per-run values + 3-seed means). Without
  the DUA zip it still runs, auto-skipping the two gated domains with a
  note. See `data/DATA.md` for the credentialed acquisition route.

- **Baselines.** `scripts/baselines/` runs classical and PyPOTS
  baselines (`run_classical.py`, `run_saits.py`, `run_timemixer.py`,
  `run_imputeformer.py`, …) on the same shipped arrays with byte-identical
  masks (`baselines/common.py`); PyPOTS runners need
  `pip install -e ".[baselines]"`. The two runners backed by external author
  repositories expect local checkouts at `csdi_official/` and
  `psw_i_official/` (not redistributable here; provenance in
  `baselines/README.md`). The training budget of each runner (epochs,
  early-stopping patience, batch size) and the provenance of the Table II
  baseline rows are tabulated in `results/README.md`, section
  "Baseline rows — provenance and training budget".

- **e4 analyses.** MD k-sensitivity, downstream transfer, N=4 determinism:
  `scripts/md_k_sensitivity.py`, `scripts/downstream_*.py`, `scripts/determinism_check.py`, consuming the same artifacts.

## Notes for reviewers

- **Training-free by construction:** the default `build()` involves no
  learned weights and no data-driven stopping (no optimizer over model
  parameters, no validation early-stopping): Stage I combines closed-form
  spectral decomposition with a fixed-schedule deterministic landmark
  refinement, and Stage II is solved in closed form. The public API is
  `build()` / `impute()`; there is no `fit()` and no training entry point.
- **Audit of the retired trainable branches:** earlier repository snapshots
  (release v0.2.0) carried a learned SPD metric network (Adam + cosine
  schedule, up to 200 epochs with validation based early stopping) and an
  optional learned decoder, and the v0.2.0 build pipeline trained the metric
  network and stored its weights inside 45 of the 50 released checkpoints.
  The imputation path of the paper never read that network: with the paper
  configuration (Stage II operator MHB, scoped simplex weights) its output is
  not consumed. The E1 ablation ran both arms, and all 36 runs give the same
  MAE, MSE and RMSE with and without the learned metric
  (`results/revision-r1/e1_metric_ablation/`); the build took 4.7–29.3×
  longer with it. Both
  branches, and every torch import in `src/dmhi`, have been removed in this
  release so that the code matches the paper's zero-trained-parameters claim.
  After the removal, the same 36 E1 runs and all 36 paper-table checkpoints
  were rebuilt on the x86-64 server with the training-free `build()`; MAE,
  MSE, RMSE and MD reproduce the stored values bit for bit
  (`results/revision-r1/e1_metric_ablation/regression_r31/` and
  `rebuild_r31_x86/`). Constructor arguments that configured the retired
  branches (`use_learned_metric`, `ablation_use_decoder`, `epochs`, `lr`,
  `decoder_*`, ...) are still accepted so that older scripts keep running,
  but they are ignored and no longer written to `config.json`.
- **Same-mask discipline:** for each cell every method derives the block mask
  from the same `(domain, block_size, seed)` arithmetic, so masks are
  byte-identical across methods. Mask-draw variability is about `1e-3` MAE,
  well below method gaps.
- **Determinism:** given checkpoint and mask, imputation is deterministic on
  CPU; no GPU required at inference; six-decimal reproduction within one
  environment, `1e-3`-scale agreement across different BLAS backends.
- **Data honesty:** ten domains are verifiable with zero external access;
  the two DUA-gated ICU streams ship as a review-stage array zip (see
  Level 2) with the credentialed acquisition route in `data/DATA.md`;
  the oversized `electricity` stream (scale study, not a paper table)
  stays out of git by size policy.
