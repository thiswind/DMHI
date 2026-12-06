# Expected results

Reference metrics for reproducing the paper's reported numbers with this
repository. Every number is deterministic given the same checkpoint and the
same mask (mask seed = run seed + 2, see `src/dmhi/utils/eval_protocol.py`).

## Table II — DMHI row (revision R1 numbers), reproduced from the released checkpoints

Protocol exactly as in the paper: block missingness of length `L=20` at
`rho=0.9`, mask seed = seed + 2, metric = the mean over the three reported
seeds {7, 42, 123}. Each row is produced by

```bash
python scripts/evaluate.py --run_dir checkpoints/dmhi/<domain>_seed<seed> --rate 0.9 --block_size 20
```

over the three seeds, then averaged. These are the DMHI-row numbers reported
in the revised manuscript; they come from the checkpoints in
`dmhi-checkpoints-v0.3.0.zip` (rebuilt with the training-free `build()` on
x86-64; bit-identical to the v0.2.0 evaluation, which applied the Stage-II
gate consistency fix relative to the original submission).

| domain | MAE | MSE | RMSE | MD | seeds |
|---|---|---|---|---|---|
| gas_home | 0.051 | 0.020 | 0.143 | 0.197 | 7, 42, 123 |
| mocap_karate | 0.075 | 0.026 | 0.162 | 0.866 | 7, 42, 123 |
| delta_robot | 0.198 | 0.284 | 0.533 | 0.267 | 7, 42, 123 |
| gait_uci | 0.153 | 0.054 | 0.232 | 0.393 | 7, 42, 123 |
| breizh_rs | 0.310 | 0.308 | 0.555 | 0.630 | 7, 42, 123 |
| solo12 | 0.174 | 0.064 | 0.253 | 0.605 | 7, 42, 123 |
| kuka | 0.159 | 0.083 | 0.288 | 0.732 | 7, 42, 123 |
| nanodrone | 0.192 | 0.144 | 0.379 | 1.092 | 7, 42, 123 |
| mhealth | 0.197 | 0.365 | 0.604 | 1.075 | 7, 42, 123 |
| air_quality_italy | 0.141 | 0.054 | 0.232 | 0.509 | 7, 42, 123 |
| mimic | 0.095 | 0.101 | 0.318 | 1.202 | 7, 42, 123 |
| physionet2012 | 0.342 | 0.410 | 0.640 | 0.927 | 7, 42, 123 |

Notes:

- MD definition (as implemented, `dmhi.utils.eval_protocol`): for each time
  step containing held-out entries, the mean Euclidean distance from the
  reconstructed state to its 5 nearest neighbours in the reference set,
  averaged over those steps. The reference set is the pool of ground-truth
  states of all time steps of the test split — including the held-out
  steps — shared by every method and subsampled to a fixed cap with a
  fixed seed when large. It is not restricted to steps whose entries were
  observed (on the three DUA/naturally-sparse domains no step is fully
  observed, so such a restriction would leave an empty set there).
- `mimic` and `physionet2012` are DUA-gated domains: their raw arrays are
  **not** in this repository and their table cells require reprocessing
  from credentialed sources (`data/DATA.md`). The release zip does include
  their checkpoints (which embed only low-dimensional anchor coordinates,
  never raw records) so the DMHI row is fully re-verifiable once the
  arrays are in place.
- All 12 domains were re-verified on x86-64 Linux (OpenBLAS / numpy 2.2.6):
  all 36 runs reproduce the four metrics **bit-for-bit**. A spot-check
  subset (mocap, 3 runs) is also bit-identical under the newest stack
  scipy 1.16.3 / scikit-learn 1.9.0.
- On Apple Silicon (arm64), the majority of the 48 table cells match
  exactly; the rest can differ by up to 0.003 absolute (up to 3 in the
  third decimal; measured 15 of 48 cells for this archive on an M4 under
  numpy 2.5.5 / scipy 1.16.3 / scikit-learn 1.9.0, and 15 of 48 for the
  v0.2.0 archive under numpy 2.2.6 / scipy 1.16.1 and numpy 2.5.5 /
  scipy 1.18.1 alike; the count tracks the BLAS/LAPACK build, not the
  package versions).
  No bold/underline ranking or paper conclusion changes. A representative
  subset also runs on numpy 1.26.4 without torch installed (same arm64
  tolerances).

### Why the third decimal can differ across machines

Inference is deterministic and the released weights are reproducible
bit-for-bit; what is *not* bit-identical across platforms is the
floating-point arithmetic underneath the linear algebra (CPU-architecture
SIMD reduction order; see REPRODUCE.md). Verified on this repository:

- the deployed path is device-independent (MPS vs CPU give the same result);
- on x86-64, re-evaluating under the paper's pinned stack
  (`numpy 2.2.6 / scipy 1.15.3 / scikit-learn 1.7.2`) or under the newest
  stack (`scipy 1.16.3 / scikit-learn 1.9.0`) reproduces the repository
  value exactly;
- across x86-64 environments the numbers are bit-identical; on arm64 the
  largest observed residual is 3.0e-3 for this archive (2.7e-3 for the
  v0.2.0 archive), which can shift a printed cell by up
  to 3 in the third decimal but never changes any ranking (each affected
  cell's gap to the runner-up method is more than 10x the drift; the
  smallest ratio over the 48 cells is 18.6x for this archive).

## Baseline rows — provenance and training budget

This file above reproduces the **DMHI row** of Table II from the released
checkpoints. The learning-baseline rows of Table II (Linear, PSW-I, CSDI,
BRITS, SAITS, ImputeFormer, TimeMixer) are the values reported in the
manuscript; **no per-run metric files for those baselines are archived in
this repository**, so they cannot be regenerated from the release archive.
What the repository does provide:

* Training budget of the baseline runners as shipped
  (`scripts/baselines/`), read from the code:

  | runner | method | epochs | early-stopping patience | batch | notes |
  |---|---|---|---|---|---|
  | `run_saits.py --method saits` | SAITS | 300 | 30 | 64 | PyPOTS >= 1.0 |
  | `run_saits.py --method brits` | BRITS | 300 | 30 | 64 | PyPOTS >= 1.0 |
  | `run_csdi.py` | CSDI | 200 | - | 16 | official `config/base.yaml`; `lr=1e-3`; `nsample=50` at eval |
  | `run_imputeformer.py` | ImputeFormer | 100 | 20 | 64 | |
  | `run_timemixer.py` | TimeMixer | 100 | 20 | 64 | |
  | `run_e6_psw_official.py` | PSW-I | official repo | - | - | per-epoch curves written per seed, not archived (see below) |

  Early stopping is validation-based: the validation split receives the same
  block-missingness protocol as the test split (mask seed = seed + 1), and the
  library's validation metric on held-out entries drives the patience counter.
  These are the budgets the scripts *use*; they are not a record of how the
  Table II baseline numbers were produced.
* Measured training wall time that **is** archived: Home Gas, seed 7, x86
  CPU, `results/revision-r1/e5_edge/deep_mem_*.json` — CSDI 11.6 min
  (200 epochs), ImputeFormer 0.45 min. No training-time file is archived
  for SAITS, BRITS or TimeMixer.
* PSW-I official-repo rerun (12 domains x 3 seeds): the runner writes a
  per-epoch training curve into each per-seed metrics file, but **only the
  aggregate** `results/revision-r1/e6_psw/psw_i_official_summary.json` is
  archived. It records per-seed training wall time (0.19-2.49 min on eleven
  domains, 20.3-20.8 min on physionet2012) and a `curve_converged` flag.
  That flag is a manual judgement made at run time; the curves themselves
  are not in the release, so it cannot be re-checked from the archive.

Consequently this repository does not by itself establish that every
Table II baseline converged; a reader who wants to verify baseline training
must retrain with the runners above.

## Table XI — inference speed

| method | ms / sample | device | source |
|---|---|---|---|
| DMHI (deployed form) | 5.8 | CPU (Apple M4) | paper; no raw measurement file archived |
| CSDI | 4900.6 | CPU (Apple M4) | paper; no raw measurement file archived |
| CSDI | 823.9 | GPU | paper; no raw measurement file archived |
| BRITS | 2.8 | GPU | paper; no raw measurement file archived |

`python scripts/benchmark_speed.py` re-measures the DMHI column locally:
verified 1.8-8.2 ms/sample across all released runs on Apple M4, i.e.
around the paper's reported 5.8 ms CPU latency and ~840x faster than CSDI
on the same CPU.
