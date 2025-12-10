
"""
pareto_select.py
----------------
Select non-dominated regimes from scan_pareto_schedule.py results and pick top-K
candidates under constraints.

Dominance: maximize rho_final_p50, minimize s_final_p50, minimize t_total_sec.
A dominates B if:
  rho_A >= rho_B and s_A <= s_B and t_A <= t_B and at least one strict.

Usage:
  python scripts\pareto_select.py ^
    --in_csv reports\tables\pareto_scan.csv ^
    --min_rho 0.94 ^
    --max_Tmax 1375 ^
    --max_hold 120 ^
    --max_rate 20 ^
    --top_k 10 ^
    --out_front reports\tables\pareto_front.csv ^
    --out_top reports\tables\pareto_top10.csv

"""
from __future__ import annotations
import argparse, pandas as pd, numpy as np
from pathlib import Path

def is_dominated(a, b):
    """Return True if row b dominates row a under the tri-criteria."""
    return (
        (b['rho_final_p50'] >= a['rho_final_p50']) and
        (b['s_final_p50']   <= a['s_final_p50']) and
        (b['t_total_sec']   <= a['t_total_sec']) and
        (
            (b['rho_final_p50'] > a['rho_final_p50']) or
            (b['s_final_p50']   < a['s_final_p50'])   or
            (b['t_total_sec']   < a['t_total_sec'])
        )
    )

def pareto_front(df):
    idxs = df.index.tolist()
    keep = []
    for i in idxs:
        dominated = False
        for j in idxs:
            if i == j: continue
            if is_dominated(df.loc[i], df.loc[j]):
                dominated = True
                break
        if not dominated:
            keep.append(i)
    return df.loc[keep].copy()

def main(in_csv, min_rho, max_Tmax, max_hold, max_rate, top_k, out_front, out_top):
    df = pd.read_csv(in_csv)

    # apply constraints
    m = (
        (df['rho_final_p50'] >= min_rho) &
        (df['Tmax_C'] <= max_Tmax) &
        (df['hold_min'] <= max_hold) &
        (df['rate_up_C_per_min'] <= max_rate)
    )
    dfc = df[m].copy()
    if dfc.empty:
        print("[WARN] No scenarios satisfy constraints; relax min_rho or increase Tmax/hold.")
        dfc = df.copy()

    front = pareto_front(dfc)

    # Sort front for readability: high rho, low s, low time
    front = front.sort_values(['rho_final_p50', 's_final_p50', 't_total_sec'],
                              ascending=[False, True, True])
    Path(out_front).parent.mkdir(parents=True, exist_ok=True)
    front.to_csv(out_front, index=False)

    top = front.head(top_k).copy()
    top.to_csv(out_top, index=False)

    print(f"[OK] Pareto front saved to {out_front}")
    print(f"[OK] Top-{top_k} saved to {out_top}")
    if not dfc.empty:
        print(f"[INFO] Considered {len(dfc)} scenarios (after constraints) out of {len(df)} total.")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_csv", required=True)
    ap.add_argument("--min_rho", type=float, default=0.94)
    ap.add_argument("--max_Tmax", type=float, default=1375)
    ap.add_argument("--max_hold", type=float, default=120)
    ap.add_argument("--max_rate", type=float, default=20)
    ap.add_argument("--top_k", type=int, default=10)
    ap.add_argument("--out_front", default="reports/tables/pareto_front.csv")
    ap.add_argument("--out_top", default="reports/tables/pareto_top10.csv")
    args = ap.parse_args()
    main(args.in_csv, args.min_rho, args.max_Tmax, args.max_hold, args.max_rate,
         args.top_k, args.out_front, args.out_top)
