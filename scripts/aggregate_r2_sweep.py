"""Path-2 aggregate: reliability sampling vs legacy table, per-domain.

Sources:
  new:      /tmp/dmhi-p2-full/<ds>/<ds>_seed<s>/metrics.json
  legacy:   checkpoints/dmhi/<run>/metrics.json, then runs/e1_default/<run>/
Skips protocol mismatches (missing_rate differs). Writes
results/revision-r1/r2_reliability_sweep.json and prints the table.
"""
import json
from pathlib import Path

CODE = Path(__file__).resolve().parent.parent
LEGACY_DIRS = [CODE / "checkpoints" / "dmhi", CODE / "runs" / "e1_default"]
NEW = Path("/tmp/dmhi-p2-full")
OUT = CODE / "results" / "revision-r1" / "r2_reliability_sweep.json"


def legacy_metrics(run_name):
    for d in LEGACY_DIRS:
        p = d / run_name / "metrics.json"
        if p.exists():
            return json.loads(p.read_text())
    return None


rows = []
for d in sorted(NEW.glob("*/")):
    ds = d.name
    per_seed, skipped = {}, []
    for m in sorted(d.glob("*/metrics.json")):
        run = m.parent.name
        n = json.loads(m.read_text())
        o = legacy_metrics(run)
        if o is None:
            skipped.append(run)
            continue
        if o["missing_rate"] != n["missing_rate"] or o["pattern"] != n["pattern"]:
            skipped.append(run)
            continue
        per_seed[run] = {"MAE": [o["MAE"], n["MAE"]],
                         "RMSE": [o.get("RMSE"), n.get("RMSE")]}
    if not per_seed:
        continue
    om = sum(v["MAE"][0] for v in per_seed.values()) / len(per_seed)
    nm = sum(v["MAE"][1] for v in per_seed.values()) / len(per_seed)
    rows.append({
        "dataset": ds,
        "n_seeds": len(per_seed),
        "MAE_legacy_mean": round(om, 4),
        "MAE_reliability_mean": round(nm, 4),
        "MAE_delta_rel": round((nm - om) / om, 4),
        "per_seed": per_seed,
        "skipped_runs": skipped,
        "note": "legacy=x86-64 stratified; new=arm64 reliability seed0; "
                "mixed platform delta, see REPRODUCE.md platform note",
    })

OUT.write_text(json.dumps(rows, indent=1))
print(f"{'domain':18s} {'n':>2s} {'legacy':>8s} {'new':>8s} {'delta':>8s}")
for r in rows:
    print(f"{r['dataset']:18s} {r['n_seeds']:2d} {r['MAE_legacy_mean']:8.4f} "
          f"{r['MAE_reliability_mean']:8.4f} {r['MAE_delta_rel']:+8.1%}")
print(f"saved -> {OUT}")
