"""
fix_strict_time_float32safe.py
------------------------------
Ensures t_sec is strictly increasing with a **minimum** step >= eps_min (float32-safe).
- Sorts by t_sec
- Averages duplicate timestamps
- Enforces t[i] > t[i-1] + eps_min

Usage:
  python scripts/fix_strict_time_float32safe.py --in data/processed/msc_collapsed.csv \
      --out data/processed/msc_collapsed_float32safe.csv --eps_min 0.05
"""
from __future__ import annotations
import argparse, pandas as pd, numpy as np
from pathlib import Path

def enforce_min_dt(g: pd.DataFrame, eps_min: float) -> pd.DataFrame:
    g = g.dropna(subset=["t_sec","T_C","rho_rel"]).sort_values("t_sec")
    g = g.groupby("t_sec", as_index=False).agg({
        "T_C":"mean","rho_rel":"mean","pressure_MPa":"mean",
        "atmosphere":"first","shrinkage_lin_pct":"mean","stage_label":"first",
        "source":"first","notes":"first","material":"first","process_route":"first",
        "T_profile_type":"first","sample_id":"first"
    })
    t = g["t_sec"].values.astype(float)
    t_fixed = t.copy()
    for i in range(1, len(t_fixed)):
        if not (t_fixed[i] > t_fixed[i-1] + eps_min):
            t_fixed[i] = t_fixed[i-1] + eps_min
    g["t_sec"] = t_fixed
    return g

def main(inp: str, outp: str, eps_min: float):
    df = pd.read_csv(inp)
    blocks = []
    for sid, g in df.groupby("sample_id"):
        blocks.append(enforce_min_dt(g, eps_min))
    res = pd.concat(blocks, ignore_index=True)
    Path(outp).parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(outp, index=False)
    print(f"[OK] Saved: {outp}")
    # Diagnostics
    for sid, g in res.groupby("sample_id"):
        t = g.sort_values("t_sec")["t_sec"].values.astype(float)
        dt = np.diff(t) if len(t)>1 else np.array([])
        if dt.size:
            print(f"  sample_id={sid}: min_dt={float(np.min(dt)):.6f} s, median_dt={float(np.median(dt)):.6f} s")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", dest="outp", required=True)
    ap.add_argument("--eps_min", type=float, default=0.05, help="minimum time step in seconds (float32-safe)")
    args = ap.parse_args()
    main(args.inp, args.outp, args.eps_min)
