
"""
plot_pareto.py
--------------
Plot Pareto-like scatter from scan CSV produced by scan_pareto_schedule.py.

Usage:
  python scripts\plot_pareto.py --in_csv reports\tables\pareto_scan.csv --save_fig reports\figures\pareto.png
"""
from __future__ import annotations
import argparse, pandas as pd
import numpy as np
from pathlib import Path

def main(in_csv, save_fig):
    df = pd.read_csv(in_csv)
    import matplotlib.pyplot as plt
    plt.figure()
    c = df["t_total_sec"].to_numpy()
    sc = plt.scatter(df["rho_final_p50"], df["s_final_p50"], c=c)
    for _, r in df.iterrows():
        plt.annotate(f"T{int(r.Tmax_C)}/h{int(r.hold_min)}/r{int(r.rate_up_C_per_min)}",
                     (r.rho_final_p50, r.s_final_p50), fontsize=6, alpha=0.6)
    plt.xlabel("final density (median)")
    plt.ylabel("final linear shrinkage (median)")
    cb = plt.colorbar(sc); cb.set_label("t_total, s")
    plt.tight_layout()
    if save_fig:
        Path(save_fig).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_fig, dpi=160)
    print("Saved figure:", save_fig)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_csv", required=True)
    ap.add_argument("--save_fig", default="reports/figures/pareto.png")
    args = ap.parse_args()
    main(args.in_csv, args.save_fig)
