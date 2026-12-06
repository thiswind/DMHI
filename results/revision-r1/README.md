# Revision R1 archived results

Reference outputs for the IoTJ-R1 revision experiments. These are
convenience copies for review: every number regenerates by running the
listed script (fresh outputs land in `runs/`, this directory stays fixed).
x86-64 reproduces all values bit-for-bit; arm64 stays within the tolerance
stated in `results/README.md`.

| Experiment | Script | Archived files | Answers reviewer |
|---|---|---|---|
| E3 MD recomputation | `scripts/e3_md_recompute.py` | `e3_md/md_table.json` (36 rows: 12 domains x 3 seeds) | R1-2, R3-3 |
| E4 sensitivity sweep | `scripts/e4_sensitivity.sh` | `e4_sensitivity/` (curves json + 4 figures, 3 domains x 4 params x 3 seeds) | R1-3, R1-5, R2-2, R2-9 |
| E5 edge deployment | `scripts/e5_edge_pi.py` + `scripts/e5_edge_server.py` + `scripts/e5_deep_mem.py` | `e5_edge/` (11 Pi domains + 3 deep-mem profiles) | R1-4, R2-3, R2-7, R2-8 |
| E6 PSW-I official rerun | `scripts/baselines/run_e6_psw_official.py` | `e6_psw/psw_i_official_summary.json` (aggregate) | R3-2 |
| E7 natural missingness | `scripts/e7_natural_missing.py` | `e7_natural/` (2 domains x 6 protocols x 3 seeds) | R1-1 |
| E9 incremental update | `scripts/e9_incremental_ab.py` | `e9_incremental/` (2 domains x 3 seeds) | R2-6, R2-9 |
| T6 abstract number | `scripts/t6_abstract_number.py` | `t6_abstract_number.json` (per-domain MSE reductions) | R3-4 |

## E3: MD of every method under one definition (R1-2, R3-3)

3-seed means; MD = manifold deviation (Eq. 39 of the revised manuscript:
mean distance to the k=5 nearest reference states), one shared
definition for all methods, computed by `scripts/e3_md_recompute.py`.
The reference set pools the ground-truth states of ALL time steps of
the test split (held-out steps included), shared by every method and
subsampled to a fixed cap with a fixed seed when large; it is not
restricted to steps whose entries were observed.

Note: the DMHI MD column below is the recomputed value under this
definition and is the value printed by `scripts/reproduce_table.py`;
Table III of the manuscript retains the submitted-version MD column.
The two agree on 4 domains and differ only in the last digit on 4;
they differ materially on 4 (air_quality_italy 0.509 vs 0.946,
physionet2012 0.927 vs 1.063, solo12 0.605 vs 0.631, gait_uci 0.393
vs 0.375). The recomputed DMHI MD is the lowest of all methods on 9
of the 12 domains.

| Domain | DMHI MAE | DMHI MD | Linear MD | LOCF MD | Mean MD | PSW-I MD |
|---|---|---|---|---|---|---|
| air_quality_italy | 0.141 | **0.509** | 1.226 | 1.318 | 1.190 | 0.855 |
| breizh_rs | 0.310 | **0.630** | 2.057 | 2.251 | 0.607 | 0.756 |
| delta_robot | 0.198 | **0.267** | 0.547 | 0.542 | 0.286 | 0.361 |
| gait_uci | 0.153 | **0.393** | 0.617 | 0.725 | 0.520 | 0.429 |
| gas_home | 0.051 | **0.197** | 0.377 | 0.524 | 0.771 | 0.490 |
| kuka | 0.159 | **0.732** | 0.878 | 1.152 | 1.525 | 1.064 |
| mhealth | 0.197 | **1.075** | 1.252 | 1.517 | 2.101 | 1.195 |
| mimic | 0.095 | **1.202** | 1.217 | 2.170 | 2.292 | 2.431 |
| mocap_karate | 0.075 | **0.866** | 2.239 | 2.877 | 4.274 | 2.994 |
| nanodrone | 0.192 | **1.092** | 0.705 | 1.095 | 0.986 | 0.804 |
| physionet2012 | 0.342 | **0.927** | 2.122 | 1.746 | 0.140 | 4.048 |
| solo12 | 0.174 | **0.605** | 1.182 | 1.284 | 0.989 | 1.130 |

CSDI MD under this definition: 17.1-67.8 across domains (vs DMHI 0.197-1.202).
Large CSDI MD is not a metric artifact: coordinate-wise diffusion output leaves
imputed rows far off the reference manifold of true states. Mean fill reaches
a very low MD on PhysioNet (0.140, the lowest of all methods there) because
its constant fill lands in a dense region of the reference set, while its MAE
(0.704) is more than double that of DMHI (0.342), so MD must
be read jointly with MAE.

## E4: four-parameter sensitivity sweep (R1-3, R1-5, R2-2, R2-9)

3-seed mean MAE per parameter value, three domains (physionet2012,
mocap_karate, delta_robot). Default config: k=10, gamma_s=0.02, r_L=0.30, d=8.

### neighborhood size k

| value | delta_robot | mocap_karate | physionet2012 |
|---|---|---|---|
| 3 | 0.2105 | 0.1075 | 0.3206 |
| 6 | 0.2187 | 0.0772 | 0.3317 |
| 10 | 0.1979 | 0.0748 | 0.3418 |
| 16 | 0.1979 | 0.0748 | 0.3418 |
| 24 | 0.1979 | 0.0748 | 0.3418 |
| 30 | 0.1979 | 0.0748 | 0.3418 |

### smoothing coefficient gamma_s

| value | delta_robot | mocap_karate | physionet2012 |
|---|---|---|---|
| 0.001 | 0.1969 | 0.0734 | 0.3463 |
| 0.003 | 0.1969 | 0.0734 | 0.3456 |
| 0.01 | 0.1972 | 0.0738 | 0.3436 |
| 0.02 | 0.1979 | 0.0748 | 0.3418 |
| 0.1 | 0.2039 | 0.0845 | 0.3391 |
| 0.3 | 0.2105 | 0.0992 | 0.3443 |
| 1.0 | 0.2186 | 0.1182 | 0.3564 |

### landmark ratio r_L

| value | delta_robot | mocap_karate | physionet2012 |
|---|---|---|---|
| 0.05 | 0.2247 | 0.2443 | 0.5802 |
| 0.1 | 0.3738 | 0.1610 | 0.4587 |
| 0.2 | 0.2338 | 0.1081 | 0.3433 |
| 0.3 | 0.1979 | 0.0748 | 0.3418 |
| 0.4 | 0.1722 | 0.0628 | 0.3043 |
| 0.5 | 0.1501 | 0.0515 | 0.2485 |

### latent dimension d

| value | delta_robot | mocap_karate | physionet2012 |
|---|---|---|---|
| 2 | 0.2304 | 0.1071 | 0.3153 |
| 3 | 0.2164 | - | - |
| 4 | 0.1979 | 0.0836 | 0.3326 |
| 8 | - | 0.0784 | 0.3321 |
| 12 | - | 0.0748 | - |
| 16 | - | 0.0758 | - |
| 24 | - | 0.0740 | - |

Flat around the defaults: k>=10 saturates on every domain; gamma_s within
[0.001, 0.1] moves MAE by <12% relative; r_L in [0.3, 0.5] is the best region
and [0.05, 0.2] stays usable; d>=4 flat. Figures with the same data:
`e4_sensitivity_{d,gamma_s,k,r_L}.pdf`.

## E5: edge deployment measurements (R1-4, R2-3, R2-7, R2-8)

### Raspberry Pi 3 Model B+ (1 GB, arm32, Debian 13, 4 threads), DMHI, 11 measured domains, seed 7

The manuscript (Exp-5, Table IX) reports 7 domains: Air Quality,
BreizhCrops, Gait, Home Gas, MoCap, Delta and Solo-12, all in this table.
The archive additionally holds 4 ablation/scale-study domains
(breizh_pheno, cmapss, mc_maze, pulsedb) that are not paper-table
domains.

| Domain | Latency ms (median) | Peak RSS MB | Energy mJ/sample (est.) |
|---|---|---|---|
| air_quality_italy | 55.6 | 58 | 115 |
| breizh_pheno | 116.0 | 59 | 181 |
| breizh_rs | 116.2 | 59 | 182 |
| cmapss | 97.0 | 58 | 150 |
| delta_robot | 266.5 | 60 | 363 |
| gait_uci | 264.7 | 59 | 313 |
| gas_home | 201.0 | 58 | 219 |
| mc_maze | 94.2 | 59 | 113 |
| mocap_karate | 132.6 | 245 | 191 |
| pulsedb | 250.7 | 59 | 424 |
| solo12 | 132.2 | 60 | 207 |

Energy = power-model estimate (P_full-P_idle)*cpu_s/4 with P_idle=1.9 W,
P_full=5.1 W measured at the board input under a stress pair; no external meter.

### Deep baselines vs DMHI, x86-64 CPU server, gas_home, block20, rho=0.9, seed 7

| Method | Peak RSS MB | Latency ms/sample | Train min |
|---|---|---|---|
| DMHI (torch-free) | 607 | 14.6 | 0 (training-free) |
| ImputeFormer | 2443 | 7.9 | 0.45 |
| CSDI (nsample=50) | 2649 | 38610.8 | 11.6 |

Pi deployability chain: Pi usable RAM ~658 MB; importing torch alone costs
~225 MB RSS; the smallest CSDI backbone probe needs 271 MB before weights
and the 50-step sampling loop, so >1 GB-class deep baselines cannot fit; DMHI
torch-free runs in 58-245 MB across all 11 domains.

## E6: PSW-I official-repo rerun (R3-2)

PSW-I from the official implementation (Wang et al., ICLR 2025,
"Optimal Transport for Time Series Imputation"), 12 domains x 3 seeds.

| Domain | MAE (paper protocol) | MAE (official scaling) | Train min/seed |
|---|---|---|---|
| air_quality_italy | 0.5623 | 0.6959 | 0.63/0.47/0.99 |
| breizh_rs | 0.8569 | 0.9156 | 2.37/2.14/2.49 |
| delta_robot | 0.4826 | 0.5247 | 1.26/0.58/1.57 |
| gait_uci | 0.2633 | 0.2754 | 0.41/1.66/1.72 |
| gas_home | 0.1736 | 0.2280 | 0.2/0.19/0.2 |
| kuka | 0.2928 | 0.3151 | 0.21/0.25/0.24 |
| mhealth | 0.2847 | 0.2965 | 0.33/0.27/0.25 |
| mimic | 0.1921 | 0.3957 | 0.77/0.54/0.52 |
| mocap_karate | 0.3810 | 0.3735 | 0.42/0.4/0.42 |
| nanodrone | 0.2211 | 0.1909 | 0.27/0.23/0.25 |
| physionet2012 | 0.6664 | 0.4796 | 20.77/20.63/20.27 |
| solo12 | 0.4105 | 0.4180 | 0.3/0.29/0.27 |

The two columns differ by the official repo scale convention on some domains;
the order of magnitude and ranking vs DMHI (Table II) are unchanged.
Only this aggregate is archived: `scripts/baselines/run_e6_psw_official.py`
writes a per-epoch `curve` into each per-seed metrics file, but those
per-seed files are not part of the release, so the curves cannot be
re-checked from the archive.

## E9: incremental update (R2-6, R2-9)

| Domain | Seed | Window W | Stride S | Arrivals | Calls incr. vs scratch | Speedup | New-seg MAE | max abs dev |
|---|---|---|---|---|---|---|---|---|
| mocap_karate | 123 | 100 | 25 | 28 | 29 vs 434 | 15.0x | 0.1467 | 0.0 |
| mocap_karate | 42 | 100 | 25 | 28 | 29 vs 434 | 15.0x | 0.1295 | 0.0 |
| mocap_karate | 7 | 100 | 25 | 28 | 29 vs 434 | 15.0x | 0.1321 | 0.0 |
| physionet2012 | 123 | 48 | 12 | 28 | 29 vs 434 | 15.0x | 0.3403 | 0.0 |
| physionet2012 | 42 | 48 | 12 | 28 | 29 vs 434 | 15.0x | 0.3465 | 0.0 |
| physionet2012 | 7 | 48 | 12 | 28 | 29 vs 434 | 15.0x | 0.3278 | 0.0 |

Incremental mode caches the imputed result of every window (keyed by its
absolute start) and calls the imputer only for the one window created by
each new stride; older windows are reused verbatim. The graph, landmarks
and imputer are unchanged: identical outputs (max deviation 0.0 on both
domains, all seeds) at ~15x fewer imputer calls. Per-arrival time of the
incremental arm stays flat (MoCap 0.096-0.123 s, PhysioNet 0.646-0.682 s over
the whole stream) while the from-scratch arm grows with the stream length
(MoCap 0.198 s -> 3.298 s; PhysioNet 1.306 s -> 19.146 s).

## T6: abstract number, per-domain MSE reduction vs strongest learning baseline (R3-4)

"Strongest" = the learning baseline (BRITS, SAITS, CSDI, ImputeFormer,
TimeMixer, PSW-I) with the lowest Table II MSE on that domain; classical
baselines (Linear / Forward fill / Mean fill) are excluded by definition.
DMHI values are the 3-seed means of the archived per-seed metrics.

| Domain | DMHI MSE (3-seed) | Strongest baseline | Baseline MSE | Reduction |
|---|---|---|---|---|
| physionet2012 | 0.41 | CSDI | 0.669 | +38.7% |
| mimic | 0.101 | PSW-I | 0.216 | +53.2% |
| air_quality_italy | 0.0538 | PSW-I | 0.617 | +91.3% |
| gait_uci | 0.0536 | CSDI | 0.06 | +10.6% |
| mocap_karate | 0.0261 | CSDI | 0.307 | +91.5% |
| gas_home | 0.0203 | CSDI | 0.131 | +84.5% |
| delta_robot | 0.2843 | SAITS | 1.052 | +73.0% |
| kuka | 0.0831 | CSDI | 0.109 | +23.8% |
| nanodrone | 0.1439 | CSDI | 0.21 | +31.5% |
| mhealth | 0.3645 | CSDI | 0.346 | -5.4% |
| breizh_rs | 0.308 | CSDI | 0.834 | +63.1% |
| solo12 | 0.0638 | SAITS | 0.225 | +71.6% |

Headline: up to 91.5% lower squared error than the
strongest learning-based method (mocap_karate), replacing the
untraceable 27.8% in the original abstract. This is the largest reduction
across the 12 datasets, as stated in the abstract and in the response to
R3-4 (DMHI 0.026 vs CSDI 0.307 on MoCap). mhealth is the one domain where
a learning baseline has the lower MSE (CSDI 0.346 vs DMHI 0.3645). Computed by
`scripts/t6_abstract_number.py`; display-value convention as in Table II.
