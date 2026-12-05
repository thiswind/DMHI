#!/usr/bin/env python3
"""T6: compute the abstract's headline number from measured data only.

Metric: per-domain maximal MSE reduction of DMHI vs the strongest LEARNING
baseline (BRITS/SAITS/CSDI/ImputeFormer/TimeMixer/PSW-I), at rho=0.9,
3-seed mean. "Strongest" is the learning baseline with the lowest MSE on
that domain, PSW-I included.

DMHI numbers: the archived per-seed metrics of the released checkpoints,
results/revision-r1/e1_metric_ablation/rebuild_r31_x86/<ds>_seed{s}.json
(same values as each run's metrics.json in the release zip). Baseline
numbers: Table II of the revised manuscript (MSE @ rho=0.9), transcribed
from the frozen manuscript — these are the published baseline values, not
re-measured here.

Usage: python scripts/t6_abstract_number.py
"""
import json
import pathlib
from statistics import mean

ARCHIVE = pathlib.Path("results/revision-r1/e1_metric_ablation/rebuild_r31_x86")
OUT = pathlib.Path("results/revision-r1/t6_abstract_number.json")
SEEDS = (7, 42, 123)

# Table II MSE @ rho=0.9: {domain_key: {method: MSE}}
# learning baselines only (Linear/Forward fill/Mean fill excluded by definition)
PAPER_MSE = {
    #              BRITS   SAITS   CSDI   ImputeFormer TimeMixer  PSW-I
    "physionet2012":  {"BRITS": 0.753, "SAITS": 0.718, "CSDI": 0.669, "ImputeFormer": 0.710, "TimeMixer": 0.915, "PSW-I": 1.132},
    "mimic":          {"BRITS": 0.247, "SAITS": 0.248, "CSDI": 0.517, "ImputeFormer": 0.286, "TimeMixer": 0.291, "PSW-I": 0.216},
    "air_quality_italy": {"BRITS": 1.029, "SAITS": 0.701, "CSDI": 0.674, "ImputeFormer": 0.747, "TimeMixer": 1.152, "PSW-I": 0.617},
    "gait_uci":       {"BRITS": 0.286, "SAITS": 0.133, "CSDI": 0.060, "ImputeFormer": 0.495, "TimeMixer": 0.450, "PSW-I": 0.244},
    "mocap_karate":   {"BRITS": 0.410, "SAITS": 0.312, "CSDI": 0.307, "ImputeFormer": 0.817, "TimeMixer": 0.947, "PSW-I": 0.386},
    "gas_home":       {"BRITS": 0.340, "SAITS": 0.225, "CSDI": 0.131, "ImputeFormer": 0.371, "TimeMixer": 0.553, "PSW-I": 0.155},
    "delta_robot":    {"BRITS": 1.304, "SAITS": 1.052, "CSDI": 1.081, "ImputeFormer": 1.293, "TimeMixer": 1.146, "PSW-I": 1.835},
    "kuka":           {"BRITS": 0.544, "SAITS": 0.209, "CSDI": 0.109, "ImputeFormer": 0.681, "TimeMixer": 0.639, "PSW-I": 0.209},
    "nanodrone":      {"BRITS": 0.733, "SAITS": 0.423, "CSDI": 0.210, "ImputeFormer": 0.896, "TimeMixer": 0.736, "PSW-I": 0.290},
    "mhealth":        {"BRITS": 0.498, "SAITS": 0.451, "CSDI": 0.346, "ImputeFormer": 0.446, "TimeMixer": 0.613, "PSW-I": 0.504},
    "breizh_rs":      {"BRITS": 0.928, "SAITS": 0.889, "CSDI": 0.834, "ImputeFormer": 0.893, "TimeMixer": 1.025, "PSW-I": 1.209},
    "solo12":         {"BRITS": 0.300, "SAITS": 0.225, "CSDI": 0.423, "ImputeFormer": 0.914, "TimeMixer": 0.841, "PSW-I": 0.502},
}


def main():
    rows = []
    for ds, bl in PAPER_MSE.items():
        vals = []
        for s in SEEDS:
            p = ARCHIVE / f"{ds}_seed{s}.json"
            d = json.load(open(p))
            vals.append(d["MSE"])
        dmhi = mean(vals)
        best_bl_name = min(bl, key=bl.get)
        best_bl = bl[best_bl_name]
        red = (best_bl - dmhi) / best_bl * 100.0
        rows.append((ds, dmhi, best_bl_name, best_bl, red))
        print(f"{ds:18s} DMHI(3seed)={dmhi:.4f}  best-bl={best_bl_name:12s} "
              f"{best_bl:.3f}  reduction={red:+6.1f}%")

    best = max(rows, key=lambda r: r[4])
    print("\n=== Headline (max per-domain MSE reduction vs strongest learning baseline) ===")
    print(f"{best[0]}: {best[4]:.1f}%  (DMHI {best[1]:.4f} vs {best[2]} {best[3]:.3f})")

    wins = sum(1 for r in rows if r[4] > 0)
    print(f"domains where DMHI beats ALL learning baselines: {wins}/12")

    out = {"rows": [
        {"domain": r[0], "dmhi_mse_3seed": round(r[1], 4),
         "best_baseline": r[2], "baseline_mse": r[3],
         "reduction_pct": round(r[4], 1)} for r in rows],
        "headline": {"domain": best[0], "reduction_pct": round(best[4], 1)}}
    with open(OUT, "w") as f:
        json.dump(out, f, indent=1)
    print(f"saved {OUT}")


if __name__ == "__main__":
    main()
