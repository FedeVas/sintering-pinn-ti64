from __future__ import annotations
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

R = 8.3145


def euler_integrate(t, T, rho0, log_kref, n, Q_kJ, T_ref_C):
    T = np.asarray(T, float) + 273.15
    Tref = float(T_ref_C) + 273.15
    Q = float(Q_kJ) * 1000.0
    logA0 = float(log_kref) + Q / (R * Tref)
    rho = np.empty_like(t, float)
    rho[0] = float(rho0)
    n = float(n)
    for i in range(len(t) - 1):
        dt = float(t[i + 1] - t[i])
        k = np.exp(logA0) * np.exp(-Q / (R * T[i]))
        dr = k * max(0.0, 1.0 - rho[i]) ** n
        rho[i + 1] = min(0.999, max(0.0, rho[i] + dr * dt))
    return rho


def rk4_integrate(t, T, rho0, log_kref, n, Q_kJ, T_ref_C, step_size_sec=5.0):
    t = np.asarray(t, float)
    T = np.asarray(T, float) + 273.15
    rho = np.empty_like(t, float)
    rho[0] = float(rho0)
    Tref = float(T_ref_C) + 273.15
    Q = float(Q_kJ) * 1000.0
    n = float(n)
    logA0 = float(log_kref) + Q / (R * Tref)

    def f(tt, rr):
        idx = np.searchsorted(t, np.clip(tt, t[0], t[-1]), side="right") - 1
        idx = int(np.clip(idx, 0, len(t) - 1))
        Tk = T[idx]
        return np.exp(logA0) * np.exp(-Q / (R * Tk)) * max(0.0, 1.0 - rr) ** n

    for k in range(len(t) - 1):
        ti, tf = t[k], t[k + 1]
        r = rho[k]
        tt = ti
        while tt < tf:
            h = min(float(step_size_sec), float(tf - tt))
            k1 = f(tt, r)
            k2 = f(tt + 0.5 * h, r + 0.5 * h * k1)
            k3 = f(tt + 0.5 * h, r + 0.5 * h * k2)
            k4 = f(tt + h, r + h * k3)
            r = r + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
            r = min(0.999, max(0.0, r))
            tt += h
        rho[k + 1] = r
    return rho


def integrate(t, T, rho0, log_kref, n, Q_kJ, T_ref_C, solver="euler", step_size_sec=5.0):
    if str(solver).lower() == "rk4":
        return rk4_integrate(t, T, rho0, log_kref, n, Q_kJ, T_ref_C, step_size_sec=step_size_sec)
    return euler_integrate(t, T, rho0, log_kref, n, Q_kJ, T_ref_C)


def build_schedule(Tmax, rate_up_Cpm, hold_min, dt_sec, T0=25.0):
    rate_Cps = float(rate_up_Cpm) / 60.0
    t_up = max(0.0, (float(Tmax) - float(T0)) / rate_Cps) if rate_Cps > 0 else 0.0
    n_up = int(np.ceil(t_up / dt_sec)) + 1
    t_up_vec = np.linspace(0.0, t_up, max(2, n_up))
    T_up = float(T0) + rate_Cps * t_up_vec

    t_hold = max(0.0, float(hold_min) * 60.0)
    n_hold = int(np.ceil(t_hold / dt_sec))
    if n_hold > 0:
        t_hold_vec = np.linspace(t_up_vec[-1] + dt_sec, t_up_vec[-1] + t_hold, n_hold)
        T_hold = np.full_like(t_hold_vec, float(Tmax), dtype=float)
        t = np.concatenate([t_up_vec, t_hold_vec])
        T = np.concatenate([T_up, T_hold])
    else:
        t, T = t_up_vec, T_up
    return t, T


def s_from_rho(rho, rho0):
    rho = np.asarray(rho, float)
    return 1.0 - np.power(float(rho0) / np.maximum(rho, 1e-12), 1.0 / 3.0)


def first_time_reach(t, y, thr):
    idx = np.where(np.asarray(y) >= float(thr))[0]
    if len(idx) == 0:
        return np.nan
    i = int(idx[0])
    if i == 0:
        return float(t[0])
    t0, t1 = float(t[i - 1]), float(t[i])
    y0, y1 = float(y[i - 1]), float(y[i])
    if y1 == y0:
        return t1
    return t0 + (float(thr) - y0) * (t1 - t0) / (y1 - y0)


def q(x, probs=(1, 5, 10, 50, 90, 95, 99)):
    vals = np.percentile(np.asarray(x, float), probs)
    return {f"p{int(p):02d}": float(v) for p, v in zip(probs, vals)}


def main(post_fp, regimes_fp, out_csv, rho0, T_ref_C, observed_tmax=None,
         target_1=0.94, target_2=0.945, dt_sec=1.0, solver="euler", step_size_sec=5.0,
         max_draws=None, seed=42, traces_dir=None):
    post = pd.read_csv(post_fp).dropna().copy()
    if max_draws is not None and len(post) > int(max_draws):
        post = post.sample(int(max_draws), random_state=int(seed))
    if len(post) == 0:
        raise SystemExit(f"[ERROR] empty posterior file: {post_fp}")

    regimes = pd.read_csv(regimes_fp).copy()
    required = {"label", "Tmax_C", "rate_up_C_per_min", "hold_min"}
    missing = required - set(regimes.columns)
    if missing:
        raise SystemExit(f"[ERROR] regimes file must contain {sorted(required)}; missing={sorted(missing)}")

    traces_root = None
    if traces_dir:
        traces_root = Path(traces_dir)
        traces_root.mkdir(parents=True, exist_ok=True)

    rows = []
    for _, rg in regimes.iterrows():
        label = str(rg["label"])
        Tmax = float(rg["Tmax_C"])
        rate = float(rg["rate_up_C_per_min"])
        hold = float(rg["hold_min"])

        t, T = build_schedule(Tmax, rate, hold, dt_sec=dt_sec)
        rho_draws = []
        sigma_draws = []
        t94 = []
        t945 = []
        for _, r in post.iterrows():
            rho = integrate(t, T, rho0, r.log_kref, r.n, r.Q_kJmol, T_ref_C, solver=solver, step_size_sec=step_size_sec)
            rho_draws.append(rho)
            sigma_draws.append(float(r.sigma))
            t94.append(first_time_reach(t, rho, target_1))
            t945.append(first_time_reach(t, rho, target_2))
        RHO = np.vstack(rho_draws)
        final_rho = RHO[:, -1]
        final_s = s_from_rho(final_rho, rho0)
        med_traj = np.median(RHO, axis=0)

        row = {
            "label": label,
            "solver": str(solver).lower(),
            "n_draws": int(len(post)),
            "Tmax_C": Tmax,
            "rate_up_C_per_min": rate,
            "hold_min": hold,
            "t_total_sec": float(t[-1]),
            "heat_hold_duration_h": float(t[-1] / 3600.0),
            "extrapolation_margin_C": float(Tmax - observed_tmax) if observed_tmax is not None else np.nan,
            "p_rho_ge_0p94": float(np.mean(final_rho >= target_1)),
            "p_rho_ge_0p945": float(np.mean(final_rho >= target_2)),
            "t_reach_0p94_median_sec": float(first_time_reach(t, med_traj, target_1)) if np.nanmax(med_traj) >= target_1 else np.nan,
            "t_reach_0p945_median_sec": float(first_time_reach(t, med_traj, target_2)) if np.nanmax(med_traj) >= target_2 else np.nan,
            "sigma_mean": float(np.mean(sigma_draws)),
        }
        row.update({f"rho_final_{k}": v for k, v in q(final_rho).items()})
        row.update({f"s_final_{k}": v for k, v in q(final_s).items()})
        row.update({f"t_reach_0p94_{k}_sec": v for k, v in q(np.asarray(t94)[~np.isnan(t94)]).items()} if np.isfinite(t94).any() else {})
        row.update({f"t_reach_0p945_{k}_sec": v for k, v in q(np.asarray(t945)[~np.isnan(t945)]).items()} if np.isfinite(t945).any() else {})
        rows.append(row)

        if traces_root is not None:
            latent_q = np.percentile(RHO, [5, 50, 95], axis=0)
            pd.DataFrame({
                "t_sec": t,
                "T_C": T,
                "rho_p05": latent_q[0],
                "rho_p50": latent_q[1],
                "rho_p95": latent_q[2],
            }).to_csv(traces_root / f"{label}_trajectory.csv", index=False)

    out = pd.DataFrame(rows)
    sort_cols = [c for c in ["p_rho_ge_0p945", "p_rho_ge_0p94", "rho_final_p50", "heat_hold_duration_h"] if c in out.columns]
    ascending = [False, False, False, True][:len(sort_cols)]
    out = out.sort_values(sort_cols, ascending=ascending)
    out_fp = Path(out_csv)
    out_fp.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_fp, index=False)
    print(f"Saved: {out_fp}")
    print(out.to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--post", required=True)
    ap.add_argument("--regimes", required=True, help="CSV with columns: label,Tmax_C,rate_up_C_per_min,hold_min")
    ap.add_argument("--out_csv", default="reports/tables/final_regimes_reevaluated.csv")
    ap.add_argument("--rho0", type=float, default=0.60)
    ap.add_argument("--T_ref_C", type=float, default=1300.0)
    ap.add_argument("--observed_tmax", type=float, default=None)
    ap.add_argument("--target_1", type=float, default=0.94)
    ap.add_argument("--target_2", type=float, default=0.945)
    ap.add_argument("--dt_sec", type=float, default=1.0)
    ap.add_argument("--solver", choices=["euler", "rk4"], default="euler")
    ap.add_argument("--step_size_sec", type=float, default=5.0)
    ap.add_argument("--max_draws", type=int, default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--traces_dir", default=None)
    args = ap.parse_args()
    main(
        args.post,
        args.regimes,
        args.out_csv,
        rho0=args.rho0,
        T_ref_C=args.T_ref_C,
        observed_tmax=args.observed_tmax,
        target_1=args.target_1,
        target_2=args.target_2,
        dt_sec=args.dt_sec,
        solver=args.solver,
        step_size_sec=args.step_size_sec,
        max_draws=args.max_draws,
        seed=args.seed,
        traces_dir=args.traces_dir,
    )
