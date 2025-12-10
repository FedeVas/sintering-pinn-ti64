
"""
scan_pareto_schedule.py
-----------------------
Grid-scan thermal schedules and compute final density & linear shrinkage,
propagating posterior parameter uncertainty (draws from bayes_params_kref.csv).

Schedule parameterization:
- Ramp from T0 (25°C) to Tmax at rate_up (°C/min)
- Hold at Tmax for hold_min (min)
- (Optional) ramp down not needed for densification metrics; not simulated.

Metrics per schedule:
- rho_final_p05/p50/p95
- s_final_p05/p50/p95, where s = 1 - (rho0/rho)^(1/3)
- t_total_sec  (to end of hold)
- t_rho_target_sec (first time rho >= target_rho on median trajectory; NaN if never)

Inputs
------
--post         : CSV [log_kref, n, Q_kJmol]  (from bayes_params_kref.csv)
--rho0         : initial relative density (default 0.60)
--Tmax_from    : min Tmax (°C)
--Tmax_to      : max Tmax (°C)
--Tmax_step    : step (°C)
--rate_list    : list of rates in °C/min, e.g. "5,10,15"
--hold_list    : list of hold times in minutes, e.g. "0,15,30,60"
--dt_sec       : integration step in seconds (default 2.0)
--n_draws      : number of posterior draws to use (default 120)
--target_rho   : density threshold for t_rho_target (default 0.94)
--T_ref_C      : reference temperature for kref
--out_csv      : output CSV (default reports/tables/pareto_scan.csv)
--save_fig     : optional PNG scatter (s_final_p50 vs rho_final_p50 colored by t_total_sec)

"""
from __future__ import annotations
import argparse, numpy as np, pandas as pd
from pathlib import Path

R = 8.3145

def euler_integrate(t, T, rho0, log_kref, n, Q_kJ, T_ref_C):
    T = T + 273.15
    Tref = T_ref_C + 273.15
    Q = Q_kJ*1000.0
    logA0 = log_kref + Q/(R*Tref)
    rho = np.empty_like(t, float)
    rho[0] = rho0
    for i in range(len(t)-1):
        dt = t[i+1] - t[i]
        k = np.exp(logA0) * np.exp(-Q/(R*T[i]))
        dr = k * max(0.0, 1.0 - rho[i])**n
        rho[i+1] = min(0.999, max(0.0, rho[i] + dr*dt))
    return rho

def build_schedule(Tmax, rate_up_Cpm, hold_min, dt_sec):
    T0 = 25.0
    rate = rate_up_Cpm/60.0  # °C/s
    t_up = max(0.0, (Tmax - T0)/rate) if rate > 0 else 0.0
    n_up = int(np.ceil(t_up/dt_sec)) + 1
    t_up_vec = np.linspace(0.0, t_up, max(2,n_up))
    T_up = T0 + rate * t_up_vec

    t_hold = max(0.0, hold_min*60.0)
    n_hold = int(np.ceil(t_hold/dt_sec))
    if n_hold > 0:
        t_hold_vec = np.linspace(t_up_vec[-1]+dt_sec, t_up_vec[-1]+t_hold, n_hold)
        T_hold = np.full_like(t_hold_vec, Tmax, dtype=float)
        t = np.concatenate([t_up_vec, t_hold_vec])
        T = np.concatenate([T_up, T_hold])
    else:
        t, T = t_up_vec, T_up
    return t, T

def summarize(x):
    return np.percentile(x, [5,50,95])

def s_from_rho(rho, rho0):
    return 1.0 - np.power(rho0/np.maximum(rho, 1e-12), 1.0/3.0)

def first_time_reach(t, y, thr):
    idx = np.where(y >= thr)[0]
    if len(idx) == 0: return np.nan
    i = idx[0]
    if i == 0: return t[0]
    # linear interpolation for a better estimate
    t0, t1 = t[i-1], t[i]
    y0, y1 = y[i-1], y[i]
    if y1 == y0: return t1
    return t0 + (thr - y0) * (t1 - t0) / (y1 - y0)

def main(post_fp, rho0, Tmax_from, Tmax_to, Tmax_step, rate_list, hold_list, dt_sec, n_draws, target_rho, T_ref_C, out_csv, save_fig):
    post = pd.read_csv(post_fp).dropna()
    if len(post) > n_draws:
        post = post.sample(n_draws, random_state=42)

    rates = [float(x) for x in str(rate_list).split(",") if x.strip()!=""]
    holds = [float(x) for x in str(hold_list).split(",") if x.strip()!=""]

    rows = []
    scen_id = 0
    for Tmax in np.arange(Tmax_from, Tmax_to + 1e-9, Tmax_step):
        for rate in rates:
            for hold in holds:
                scen_id += 1
                t, T = build_schedule(Tmax, rate, hold, dt_sec)
                RHOS = []
                for _, r in post.iterrows():
                    RHOS.append(euler_integrate(t, T, rho0, r.log_kref, r.n, r.Q_kJmol, T_ref_C))
                RHOS = np.vstack(RHOS)
                rho_p05, rho_p50, rho_p95 = summarize(RHOS[:,-1])
                s_p05, s_p50, s_p95     = summarize(s_from_rho(RHOS[:,-1], rho0))
                t_total = t[-1]
                t_rho   = first_time_reach(t, np.median(RHOS, axis=0), target_rho)
                rows.append({
                    "scenario": scen_id, "Tmax_C": Tmax, "rate_up_C_per_min": rate, "hold_min": hold,
                    "t_total_sec": t_total, "t_rho_target_sec": t_rho,
                    "rho_final_p05": rho_p05, "rho_final_p50": rho_p50, "rho_final_p95": rho_p95,
                    "s_final_p05": s_p05,   "s_final_p50": s_p50,   "s_final_p95": s_p95
                })
    out = pd.DataFrame(rows)
    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_csv, index=False)

    if save_fig:
        import matplotlib.pyplot as plt
        plt.figure()
        c = out["t_total_sec"].to_numpy()
        sc = plt.scatter(out["rho_final_p50"], out["s_final_p50"], c=c)
        plt.xlabel("final density (median)")
        plt.ylabel("final linear shrinkage (median)")
        cb = plt.colorbar(sc); cb.set_label("t_total, s")
        plt.tight_layout()
        Path(save_fig).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_fig, dpi=160)

    print("Saved:", out_csv, ("+ " + save_fig if save_fig else ""))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--post", required=True)
    ap.add_argument("--rho0", type=float, default=0.60)
    ap.add_argument("--Tmax_from", type=float, default=1200.0)
    ap.add_argument("--Tmax_to", type=float, default=1400.0)
    ap.add_argument("--Tmax_step", type=float, default=25.0)
    ap.add_argument("--rate_list", default="5,10,15")
    ap.add_argument("--hold_list", default="0,15,30,60")
    ap.add_argument("--dt_sec", type=float, default=2.0)
    ap.add_argument("--n_draws", type=int, default=120)
    ap.add_argument("--target_rho", type=float, default=0.94)
    ap.add_argument("--T_ref_C", type=float, default=1300.0)
    ap.add_argument("--out_csv", default="reports/tables/pareto_scan.csv")
    ap.add_argument("--save_fig", default=None)
    args = ap.parse_args()
    main(args.post, args.rho0, args.Tmax_from, args.Tmax_to, args.Tmax_step, args.rate_list, args.hold_list, args.dt_sec, args.n_draws, args.target_rho, args.T_ref_C, args.out_csv, args.save_fig)
