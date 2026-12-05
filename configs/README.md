# Configurations

One JSON file per run directory, named `<domain>_seed<N>.json`. These files
describe the evaluation campaign (ablations and scale studies, see
`data/DATA.md`). **They are not copies of the released checkpoints'
`config.json`.** For the 36 release checkpoints behind the 12-domain tables
(seeds 7/42/123), the authoritative record of build parameters is the
`config.json` inside each run directory of the release zip: it is written at
build time and carries the deployed hyperparameters exactly. This directory
holds a same-named file for 27 of those 36 runs; its `dataset`, `seed`, `d`,
`k`, `k_clle`, `pattern` and `block_size` match the release checkpoint, but
the remaining keys follow an older schema (`missing_rate` is the build-time
default 0.7, not the paper protocol 0.9; `epochs`, `lr`, `lambda_F`,
`lambda_smooth`, `batch_size` and `patience` are deprecated keys of the
retired training loop and are ignored by `build()`). The other 9 release
runs (delta_robot x3, kuka / nanodrone / solo12 seeds 7 and 123) have no
file here at all; same-named files with seeds 42/43/44 or 0/1/2 belong to
ablation runs, not to the release checkpoints. **To rebuild a reported cell,
read the hyperparameters from the run's `config.json` in the release zip,
not from this directory.**

New builds default to `reliability` sampling and record `landmark_scheme`,
`landmark_seed` (default 0), and `landmark_epsilon` (default 1e-6, an
implementation numerical setting). Historical JSON files are retained unchanged;
missing fields do not imply the new scheme. The 36 release checkpoints
predate these fields; their stored landmark index sets are identical, run by
run, to what the legacy `stratified` selector produces for the same sequence
length and `r_L = 0.30` (they carry no recorded scheme, so this is inferred
from the stored indices, not from a recorded field). Pass
`--landmark_scheme stratified` explicitly when rebuilding those historical
runs. Reliability sampling has not yet been validated against the manuscript
tables.

## Schema

| key | meaning |
|---|---|
| `dataset` | domain identifier (see `data/DATA.md`) |
| `missing_rate` | build-time missing rate recorded in the file; `0.7` in all 55 files (the build-time default), **not** the paper protocol `rho=0.9` |
| `pattern` | missing pattern (`block`) |
| `block_size` | contiguous block length of the evaluation mask |
| `seed` | global seed for split / mask / initialization |
| `d` | latent chart dimension (Stage I output) |
| `k` | graph k-NN size |
| `k_clle` | number of landmarks for the CLLE embedding |
| `epochs` / `lr` / `batch_size` / `patience` | deprecated, ignored: configured the retired Stage II training loop; kept so the per-cell schema stays stable (no learned parameters are fitted) |
| `lambda_F` / `lambda_smooth` | deprecated, ignored: formerly Stage II loss weights |
| `build_min` | wall-clock minutes of the checkpoint construction; `null` in 40 files, a number in 15 |
| `run_id` | canonical run identifier (`<domain>_<pattern>bs<block>_<rate>_seed<N>`) |
| `deterministic` | deterministic flag; `false` in 40 files, `true` in 15 |

## Index

20 domains, 55 files. The ten domains that ship inside the repository cover
the twelve domains reported in the paper's Tables II and III; the remaining
domains come from the broader evaluation campaign (ablations and scale
studies) and are listed in `data/DATA.md`:

- `hydraulic`: 4 files (ablation-only domain; not in the 12-domain tables
  and not in the release checkpoint zip)
- 16 domains with 3 files each: `air_quality_italy`, `breizh_pheno`,
  `breizh_rs`, `delta_robot`, `electricity`, `gait_uci`, `gas_home`, `kuka`,
  `mhealth`, `mimic`, `mocap_karate`, `nanodrone`, `nanodrone_dec`,
  `physionet2012`, `solo12`, `swiss_trajectory`
- `pulsedb`, `mc_maze`, `cmapss`: 1 file each

## Validation

`tests/test_configs.py` asserts that every file parses, carries the required
keys, and that the seed in the filename matches the `seed` field.
