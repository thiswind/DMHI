"""Validation-set tuner for the reliability landmark path.

Sweeps a pre-registered grid of optimizer settings on the VALIDATION split
(block masks, mask_seed = seed+3 to keep validation masks disjoint from the
test convention seed+2), selects by validation MAE, and reports the locked
choice. The test set is never touched by this script.

Usage:
  python scripts/tune_r2_validation.py --dataset gas_home --seed 7 \
      [--out results/revision-r1/r2_tuning/<ds>.json]
"""
import argparse
import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "src"))

from dmhi.method.pipeline import RiemannianImputer  # noqa: E402
from dmhi.utils.eval_protocol import apply_block_missing  # noqa: E402


GRID = {
    "embed_epochs": [100, 200, 400],
    "landmark_fraction": [0.30, 0.40],
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--d", type=int, default=0)
    p.add_argument("--block_size", type=int, default=20)
    p.add_argument("--rate", type=float, default=0.9)
    p.add_argument("--landmark_seed", type=int, default=0)
    p.add_argument("--out", type=pathlib.Path,
                   default=pathlib.Path("results/revision-r1/r2_tuning"))
    args = p.parse_args()

    ddir = pathlib.Path("data/processed") / args.dataset
    X_train = np.load(ddir / "X_train.npy").astype(np.float32)
    X_val = np.load(ddir / "X_val.npy").astype(np.float32)
    M_train = np.load(ddir / "M_train.npy").astype(np.int8)
    M_val = np.load(ddir / "M_val.npy").astype(np.int8)
    D = X_train.shape[2]
    d = args.d if args.d > 0 else min(12, D - 2)

    # Validation masks: seed+3 convention (disjoint from test seed+2),
    # same official block-missing generator as evaluate.py.
    val_mask_seed = args.seed + 3
    held = apply_block_missing(M_val, args.block_size, args.rate, seed=val_mask_seed)
    M_val_eval = (M_val & ~held.astype(bool)).astype(np.int8)
    eval_mask = held.astype(bool) & (M_val == 1)

    results = []
    for epochs in GRID["embed_epochs"]:
        for rL in GRID["landmark_fraction"]:
            imp = RiemannianImputer(
                d=d, k=10, k_clle=9, r_L=rL,
                landmark_scheme="reliability",
                landmark_seed=args.landmark_seed,
                embed_epochs=epochs,
                stage2_method="mhb",
                mhb_params={"mode": "soft", "spline_gamma": 0.02,
                            "k_latent": 10, "K": 5, "gamma": 1e-3},
            )
            imp.build(X_train, M_train)
            X_hat = imp.impute(X_val, M_val_eval)
            err = np.abs(X_hat[eval_mask] - X_val[eval_mask])
            mae = float(err.mean())
            results.append({"embed_epochs": epochs, "r_L": rL,
                            "val_MAE": round(mae, 6)})
            print(f"epochs={epochs} r_L={rL} val_MAE={mae:.4f}", flush=True)

    best = min(results, key=lambda r: r["val_MAE"])
    out = {
        "dataset": args.dataset, "seed": args.seed, "d": d,
        "grid": GRID, "val_mask_seed": val_mask_seed,
        "results": results, "selected": best,
        "protocol": "validation split only; test set untouched",
    }
    args.out.mkdir(parents=True, exist_ok=True)
    f = args.out / f"{args.dataset}_seed{args.seed}.json"
    f.write_text(json.dumps(out, indent=1))
    print(f"selected {best} -> {f}")


if __name__ == "__main__":
    main()
