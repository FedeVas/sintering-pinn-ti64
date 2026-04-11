
"""
calibrate_log_kref.py
---------------------
Pick a physically plausible center for the prior by matching the **final density**:
find log_kref such that rho_pred(t_end) ~= rho_true(t_end) given (Q, n, T_ref_C).

Usage:
  python scripts/calibrate_log_kref.py --data data/processed/msc_collapsed_Q170_strict.csv ^
      --rho0 0.60 --Q_kJ 170 --n 2.0 --T_ref_C 1300 ^
      --out reports/tables/calibrated_kref.yaml
"""
from __future__ import annotations
import argparse, numpy as np, pandas as pd
from pathlib import Path

R = 8.3145

def euler_simulate_kref(t, T, rho0, log_kref, n, Q_kJ, T_ref_C):
    t = np.asarray(t, float); T = np.asarray(T, float) + 273.15
    rho = np.empty_like(t, float); rho[0] = float(rho0)
    Tref = T_ref_C + 273.15
    Q = float(Q_kJ)*1000.0; n = float(n); lk = float(log_kref)
    logA0 = lk + Q/(R*Tref)
    for i in range(len(t)-1):
        dt = t[i+1] - t[i]; Ti = T[i]
        dr = np.exp(logA0) * np.exp(-Q/(R*Ti)) * max(0.0, 1.0 - rho[i])**n
        rho[i+1] = min(0.999, max(0.0, rho[i] + dr*dt))
    return rho

def bisection_for_final_rho(t, T, y, rho0, Q_kJ, n, T_ref_C, lo=-12.0, hi=6.0, iters=60):
    target = float(y[-1])
    def final_rho(lk):
        return euler_simulate_kref(t, T, rho0, lk, n, Q_kJ, T_ref_C)[-1]
    f_lo = final_rho(lo) - target
    f_hi = final_rho(hi) - target
    if f_lo > 0 and f_hi > 0:
        # even at tiny rate we overshoot -> move left
        while final_rho(lo) - target > 0 and lo > -60:
            hi = lo; lo -= 4.0
    elif f_lo < 0 and f_hi < 0:
        # even at huge rate we undershoot -> move right
        while final_rho(hi) - target < 0 and hi < 60:
            lo = hi; hi += 4.0
    for _ in range(iters):
        mid = 0.5*(lo+hi)
        f_mid = final_rho(mid) - target
        if f_mid == 0: 
            lo = hi = mid; break
        if np.sign(f_mid) == np.sign(f_lo):
            lo = mid; f_lo = f_mid
        else:
            hi = mid
    return 0.5*(lo+hi)

def main(data_fp, out_fp, rho0, Q_kJ, n, T_ref_C):
    df = pd.read_csv(data_fp).sort_values(["sample_id","t_sec"])
    sid, g = list(df.groupby("sample_id"))[0]
    t = g["t_sec"].values; T = g["T_C"].values; y = g["rho_rel"].values
    lk = bisection_for_final_rho(t, T, y, rho0, Q_kJ, n, T_ref_C)
    Path(out_fp).parent.mkdir(parents=True, exist_ok=True)
    with open(out_fp, "w", encoding="utf-8") as f:
        f.write(f"bayes:\n  priors:\n    log_kref_mean: {lk:.6f}\n    log_kref_std: 2.0\n")
        f.write(f"  T_ref_C: {T_ref_C}\n")
    print(f"[OK] Suggested log_kref_mean ≈ {lk:.6f} at T_ref_C={T_ref_C} °C.")
    print(f"YAML patch saved to {out_fp}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--rho0", type=float, default=0.60)
    ap.add_argument("--Q_kJ", type=float, default=170.0)
    ap.add_argument("--n", type=float, default=2.0)
    ap.add_argument("--T_ref_C", type=float, default=1300.0)
    ap.add_argument("--out", default="reports/tables/calibrated_kref.yaml")
    args = ap.parse_args()
    main(args.data, args.out, args.rho0, args.Q_kJ, args.n, args.T_ref_C)
