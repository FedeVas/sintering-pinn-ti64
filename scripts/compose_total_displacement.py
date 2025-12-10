
"""
compose_total_displacement.py
-----------------------------
Compose total predicted dilatometry curve:
    ΔL/L0_total(t) = thermal_expansion(T(t)) - s_densification(t),
where s_densification(t) = 1 - (rho0 / rho(t))^(1/3) (isotropic).

Inputs
------
--data      : CSV with columns [sample_id, t_sec, T_C, rho_rel]  (e.g., msc_collapsed_*_strict.csv)
--rho_band  : CSV with columns [t_sec, rho_p05, rho_p50, rho_p95] (from posterior_predictive_kref_plus_shrink.py or posterior for rho)
--alpha_csv : CSV with columns [T_C, dL_over_L0_fit] (from alpha_from_cooling_fit_v3_2.py)
--rho0      : initial relative density (default 0.60)
--out_csv   : output CSV path (default reports/tables/total_displacement_band.csv)
--save_fig  : optional PNG for visualization

Output CSV columns
------------------
t_sec, T_C, dL_th_over_L0, s_p05, s_p50, s_p95, dLtot_p05, dLtot_p50, dLtot_p95
"""
from __future__ import annotations
import argparse, pandas as pd, numpy as np
from pathlib import Path

def s_from_rho(rho, rho0):
    rho = np.asarray(rho, float)
    return 1.0 - np.power(np.maximum(rho0, 1e-12)/np.maximum(rho, 1e-12), 1.0/3.0)

def main(data_fp, rho_band_fp, alpha_fp, rho0, out_csv, save_fig):
    df = pd.read_csv(data_fp).sort_values(["sample_id","t_sec"])
    sid, g = list(df.groupby("sample_id"))[0]
    t = g["t_sec"].to_numpy(float)
    T = g["T_C"].to_numpy(float)

    rb = pd.read_csv(rho_band_fp)
    # allow either rho_pXX or s_pXX in the band file
    cols = rb.columns.tolist()
    if "rho_p50" in cols:
        rho_p05 = rb["rho_p05"].to_numpy(float)
        rho_p50 = rb["rho_p50"].to_numpy(float)
        rho_p95 = rb["rho_p95"].to_numpy(float)
        s_p05 = s_from_rho(rho_p05, rho0)
        s_p50 = s_from_rho(rho_p50, rho0)
        s_p95 = s_from_rho(rho_p95, rho0)
    else:
        # expect s_pXX present
        s_p05 = rb["s_p05"].to_numpy(float)
        s_p50 = rb["s_p50"].to_numpy(float)
        s_p95 = rb["s_p95"].to_numpy(float)

    ab = pd.read_csv(alpha_fp)
    T_alpha = ab["T_C"].to_numpy(float)
    dLfit   = ab["dL_over_L0_fit"].to_numpy(float)

    # thermal ΔL/L0 along the actual T(t)
    dL_th = np.interp(T, T_alpha, dLfit, left=dLfit[0], right=dLfit[-1])

    dLtot_p05 = dL_th - s_p05
    dLtot_p50 = dL_th - s_p50
    dLtot_p95 = dL_th - s_p95

    out = pd.DataFrame({
        "t_sec": t, "T_C": T, "dL_th_over_L0": dL_th,
        "s_p05": s_p05, "s_p50": s_p50, "s_p95": s_p95,
        "dLtot_p05": dLtot_p05, "dLtot_p50": dLtot_p50, "dLtot_p95": dLtot_p95
    })
    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_csv, index=False)

    if save_fig:
        import matplotlib.pyplot as plt
        plt.figure()
        plt.fill_between(t, dLtot_p05, dLtot_p95, alpha=0.25, label="90% band")
        plt.plot(t, dLtot_p50, label="median")
        plt.xlabel("t, s"); plt.ylabel("ΔL/L0 (total)")
        plt.legend(); plt.tight_layout()
        Path(save_fig).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_fig, dpi=160)

    print("Saved:", out_csv, ("+ " + save_fig if save_fig else ""))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--rho_band", required=True)
    ap.add_argument("--alpha_csv", required=True)
    ap.add_argument("--rho0", type=float, default=0.60)
    ap.add_argument("--out_csv", default="reports/tables/total_displacement_band.csv")
    ap.add_argument("--save_fig", default=None)
    args = ap.parse_args()
    main(args.data, args.rho_band, args.alpha_csv, args.rho0, args.out_csv, args.save_fig)
