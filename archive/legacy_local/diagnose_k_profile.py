
"""
diagnose_k_profile.py
---------------------
For a single (log_kref, n, Q) triple, compute k(T(t)) and predicted rho(t) to see
whether the kinetics are suppressed by temperature.

Usage:
  python scripts/diagnose_k_profile.py --data data/processed/msc_collapsed_Q170_strict.csv ^
      --rho0 0.60 --log_kref -6.0 --n 2.0 --Q_kJ 170 --T_ref_C 1300 ^
      --out reports/tables/k_profile.csv
"""
from __future__ import annotations
import argparse, numpy as np, pandas as pd
from pathlib import Path

R = 8.3145

def main(data_fp, out_fp, rho0, log_kref, n, Q_kJ, T_ref_C):
    df = pd.read_csv(data_fp).sort_values(["sample_id","t_sec"])
    sid, g = list(df.groupby("sample_id"))[0]
    t = g["t_sec"].values; T_C = g["T_C"].values; T = T_C + 273.15
    y = g["rho_rel"].values

    Tref = T_ref_C + 273.15
    Q = Q_kJ*1000.0; lk = log_kref
    logA0 = lk + Q/(R*Tref)

    # integrate + compute k(t)
    rho = np.empty_like(t, float); rho[0] = rho0
    kval = np.empty_like(t, float)
    kval[:] = np.exp(logA0) * np.exp(-Q/(R*T))
    for i in range(len(t)-1):
        dt = t[i+1] - t[i]
        dr = kval[i] * max(0.0, 1.0 - rho[i])**n
        rho[i+1] = min(0.999, max(0.0, rho[i] + dr*dt))
    out = pd.DataFrame({
        "t_sec": t,
        "T_C": T_C,
        "k_s_inv": kval,
        "rho_pred": rho,
        "rho_true": y
    })
    Path(out_fp).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_fp, index=False)
    print(f"[OK] Saved {out_fp}. Check columns k_s_inv and rho_pred vs rho_true.")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--rho0", type=float, default=0.60)
    ap.add_argument("--log_kref", type=float, required=True)
    ap.add_argument("--n", type=float, default=2.0)
    ap.add_argument("--Q_kJ", type=float, default=170.0)
    ap.add_argument("--T_ref_C", type=float, default=1300.0)
    ap.add_argument("--out", default="reports/tables/k_profile.csv")
    args = ap.parse_args()
    main(args.data, args.out, args.rho0, args.log_kref, args.n, args.Q_kJ, args.T_ref_C)
