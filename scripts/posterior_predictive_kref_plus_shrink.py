
"""
posterior_predictive_kref_plus_shrink.py
----------------------------------------
Compute posterior predictive bands for:
  - relative density rho(t)
  - linear shrinkage s_lin(t) = 1 - (rho0 / rho(t))**(1/3)   [isotropic densification assumption]

Inputs
------
--data : CSV with columns [sample_id, t_sec, T_C, rho_rel]
--post : CSV with columns [log_kref, n, Q_kJmol, sigma] (from bayes_params_fast_kref.py)
--rho0 : initial relative density (default: 0.60)
--T_ref_C : reference temperature used in kref parameterization (°C) [REQUIRED]
--out_dir : where to save tables (default: reports/tables)
--max_draws : limit posterior draws (default: 800)
--save_fig_rho : optional PNG path for rho band
--save_fig_shrink : optional PNG path for shrinkage band

Outputs
-------
<out_dir>/posterior_band_rho.csv      (t_sec, rho_p05, rho_p50, rho_p95, rho_true)
<out_dir>/posterior_band_shrink.csv   (t_sec, s_p05, s_p50, s_p95)
Optional PNGs.
"""
from __future__ import annotations
import argparse, pandas as pd, numpy as np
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

def linear_shrinkage_from_rho(rho, rho0):
    # isotropic densification: V/V0 = rho0/rho; L/L0 = (V/V0)^(1/3)
    # s_lin = 1 - (L/L0) = 1 - (rho0/rho)**(1/3)
    rho = np.asarray(rho, float)
    return 1.0 - np.power((rho0/np.maximum(rho, 1e-8)), 1.0/3.0)

def main(data_fp, post_fp, out_dir, rho0, T_ref_C, max_draws, save_fig_rho, save_fig_shrink):
    df = pd.read_csv(data_fp).sort_values(["sample_id","t_sec"])
    sid, g = list(df.groupby("sample_id"))[0]
    t = g["t_sec"].values; T = g["T_C"].values; y = g["rho_rel"].values

    post = pd.read_csv(post_fp).dropna()
    if len(post) > max_draws:
        post = post.sample(max_draws, random_state=42)

    # simulate posterior draws
    RHO = []
    for _, r in post.iterrows():
        RHO.append(euler_simulate_kref(t, T, rho0, r.log_kref, r.n, r.Q_kJmol, T_ref_C))
    RHO = np.vstack(RHO) if len(RHO)>0 else np.zeros((0,len(t)))

    # rho bands
    rho_p05 = np.percentile(RHO, 5, axis=0) if len(RHO)>0 else np.nan*np.zeros_like(t)
    rho_p50 = np.percentile(RHO, 50, axis=0) if len(RHO)>0 else np.nan*np.zeros_like(t)
    rho_p95 = np.percentile(RHO, 95, axis=0) if len(RHO)>0 else np.nan*np.zeros_like(t)

    # shrinkage bands from rho
    S = linear_shrinkage_from_rho(RHO, rho0) if len(RHO)>0 else np.zeros((0,len(t)))
    s_p05 = np.percentile(S, 5, axis=0) if len(RHO)>0 else np.nan*np.zeros_like(t)
    s_p50 = np.percentile(S, 50, axis=0) if len(RHO)>0 else np.nan*np.zeros_like(t)
    s_p95 = np.percentile(S, 95, axis=0) if len(RHO)>0 else np.nan*np.zeros_like(t)

    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"t_sec": t, "rho_p05": rho_p05, "rho_p50": rho_p50, "rho_p95": rho_p95, "rho_true": y}).to_csv(out_dir/"posterior_band_rho.csv", index=False)
    pd.DataFrame({"t_sec": t, "s_p05": s_p05, "s_p50": s_p50, "s_p95": s_p95}).to_csv(out_dir/"posterior_band_shrink.csv", index=False)

    if save_fig_rho:
        import matplotlib.pyplot as plt
        plt.figure()
        plt.fill_between(t, rho_p05, rho_p95, alpha=0.25, label="90% band")
        plt.plot(t, rho_p50, label="median")
        plt.plot(t, y, linestyle="--", label="rho_true")
        plt.xlabel("t, s"); plt.ylabel("rho"); plt.legend(); plt.tight_layout()
        Path(save_fig_rho).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_fig_rho, dpi=160)

    if save_fig_shrink:
        import matplotlib.pyplot as plt
        plt.figure()
        plt.fill_between(t, s_p05, s_p95, alpha=0.25, label="90% band")
        plt.plot(t, s_p50, label="median")
        plt.xlabel("t, s"); plt.ylabel("linear shrinkage, ΔL/L0"); plt.legend(); plt.tight_layout()
        Path(save_fig_shrink).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_fig_shrink, dpi=160)

    print("Saved:", out_dir/"posterior_band_rho.csv", "and", out_dir/"posterior_band_shrink.csv",
          (("+ " + save_fig_rho) if save_fig_rho else ""), (("+ " + save_fig_shrink) if save_fig_shrink else ""))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--post", required=True)
    ap.add_argument("--rho0", type=float, default=0.60)
    ap.add_argument("--T_ref_C", type=float, required=True)
    ap.add_argument("--out_dir", default="reports/tables")
    ap.add_argument("--max_draws", type=int, default=800)
    ap.add_argument("--save_fig_rho", default=None)
    ap.add_argument("--save_fig_shrink", default=None)
    args = ap.parse_args()
    main(args.data, args.post, args.out_dir, args.rho0, args.T_ref_C, args.max_draws, args.save_fig_rho, args.save_fig_shrink)
