from __future__ import annotations
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

R = 8.3145


def euler_simulate_kref(t, T, rho0, log_kref, n, Q_kJ, T_ref_C):
    t = np.asarray(t, float)
    T = np.asarray(T, float) + 273.15
    rho = np.empty_like(t, float)
    rho[0] = float(rho0)
    Tref = T_ref_C + 273.15
    Q = float(Q_kJ) * 1000.0
    n = float(n)
    lk = float(log_kref)
    logA0 = lk + Q / (R * Tref)
    for i in range(len(t) - 1):
        dt = t[i + 1] - t[i]
        Ti = T[i]
        dr = np.exp(logA0) * np.exp(-Q / (R * Ti)) * max(0.0, 1.0 - rho[i]) ** n
        rho[i + 1] = min(0.999, max(0.0, rho[i] + dr * dt))
    return rho


def rk4_simulate_kref(t, T, rho0, log_kref, n, Q_kJ, T_ref_C, step_size_sec=5.0):
    t = np.asarray(t, float)
    T = np.asarray(T, float) + 273.15
    rho = np.empty_like(t, float)
    rho[0] = float(rho0)
    Tref = T_ref_C + 273.15
    Q = float(Q_kJ) * 1000.0
    n = float(n)
    lk = float(log_kref)
    logA0 = lk + Q / (R * Tref)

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
            tt = tt + h
        rho[k + 1] = r
    return rho


def simulate_kref(t, T, rho0, log_kref, n, Q_kJ, T_ref_C, solver="euler", step_size_sec=5.0):
    solver = str(solver).lower()
    if solver == "rk4":
        return rk4_simulate_kref(t, T, rho0, log_kref, n, Q_kJ, T_ref_C, step_size_sec=step_size_sec)
    return euler_simulate_kref(t, T, rho0, log_kref, n, Q_kJ, T_ref_C)


def linear_shrinkage_from_rho(rho, rho0):
    rho = np.asarray(rho, float)
    return 1.0 - np.power((rho0 / np.maximum(rho, 1e-8)), 1.0 / 3.0)


def q05_q50_q95(x):
    return np.percentile(x, 5, axis=0), np.percentile(x, 50, axis=0), np.percentile(x, 95, axis=0)


def main(data_fp, post_fp, out_dir, rho0, T_ref_C, max_draws, save_fig_rho, save_fig_shrink,
         solver="euler", step_size_sec=5.0, seed=42):
    df = pd.read_csv(data_fp).sort_values(["sample_id", "t_sec"])
    sid, g = list(df.groupby("sample_id"))[0]
    t = g["t_sec"].values
    T = g["T_C"].values
    y = g["rho_rel"].values

    post = pd.read_csv(post_fp).dropna()
    if len(post) > max_draws:
        post = post.sample(max_draws, random_state=seed)
    if len(post) == 0:
        raise SystemExit(f"[ERROR] empty posterior file: {post_fp}")

    rho_draws = []
    sigmas = []
    for _, r in post.iterrows():
        rho_draws.append(simulate_kref(t, T, rho0, r.log_kref, r.n, r.Q_kJmol, T_ref_C,
                                       solver=solver, step_size_sec=step_size_sec))
        sigmas.append(float(r.sigma))
    RHO = np.vstack(rho_draws)
    SIG = np.asarray(sigmas, float)

    rho_lat_p05, rho_lat_p50, rho_lat_p95 = q05_q50_q95(RHO)

    rng = np.random.default_rng(seed)
    YPRED = RHO + rng.normal(loc=0.0, scale=SIG[:, None], size=RHO.shape)
    rho_obs_p05, rho_obs_p50, rho_obs_p95 = q05_q50_q95(YPRED)

    S = linear_shrinkage_from_rho(RHO, rho0)
    s_p05, s_p50, s_p95 = q05_q50_q95(S)

    latent_cov90 = float(np.mean((y >= rho_lat_p05) & (y <= rho_lat_p95)))
    obs_cov90 = float(np.mean((y >= rho_obs_p05) & (y <= rho_obs_p95)))
    rmse_latent_median = float(np.sqrt(np.mean((rho_lat_p50 - y) ** 2)))
    rmse_obs_median = float(np.sqrt(np.mean((rho_obs_p50 - y) ** 2)))

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    latent_fp = out_dir / "posterior_band_rho.csv"
    obs_fp = out_dir / "posterior_band_rho_obs.csv"
    shrink_fp = out_dir / "posterior_band_shrink.csv"
    summary_fp = out_dir / "posterior_coverage_summary.csv"

    pd.DataFrame({
        "t_sec": t,
        "rho_p05": rho_lat_p05,
        "rho_p50": rho_lat_p50,
        "rho_p95": rho_lat_p95,
        "rho_true": y,
    }).to_csv(latent_fp, index=False)

    pd.DataFrame({
        "t_sec": t,
        "rho_obs_p05": rho_obs_p05,
        "rho_obs_p50": rho_obs_p50,
        "rho_obs_p95": rho_obs_p95,
        "rho_true": y,
    }).to_csv(obs_fp, index=False)

    pd.DataFrame({
        "t_sec": t,
        "s_p05": s_p05,
        "s_p50": s_p50,
        "s_p95": s_p95,
    }).to_csv(shrink_fp, index=False)

    pd.DataFrame([
        {
            "sample_id": sid,
            "n_draws": int(len(post)),
            "solver": solver,
            "step_size_sec": float(step_size_sec),
            "latent_cov90": latent_cov90,
            "obs_cov90": obs_cov90,
            "rmse_latent_median": rmse_latent_median,
            "rmse_obs_median": rmse_obs_median,
            "sigma_mean": float(SIG.mean()),
            "sigma_std": float(SIG.std(ddof=1)) if len(SIG) > 1 else 0.0,
        }
    ]).to_csv(summary_fp, index=False)

    if save_fig_rho:
        import matplotlib.pyplot as plt

        plt.figure()
        plt.fill_between(t, rho_obs_p05, rho_obs_p95, alpha=0.20, label="obs 90% band")
        plt.fill_between(t, rho_lat_p05, rho_lat_p95, alpha=0.25, label="latent 90% band")
        plt.plot(t, rho_lat_p50, label="latent median")
        plt.plot(t, y, linestyle="--", label="rho_true")
        plt.xlabel("t, s")
        plt.ylabel("rho")
        plt.legend()
        plt.tight_layout()
        Path(save_fig_rho).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_fig_rho, dpi=160)

    if save_fig_shrink:
        import matplotlib.pyplot as plt

        plt.figure()
        plt.fill_between(t, s_p05, s_p95, alpha=0.25, label="90% band")
        plt.plot(t, s_p50, label="median")
        plt.xlabel("t, s")
        plt.ylabel("linear shrinkage, ΔL/L0")
        plt.legend()
        plt.tight_layout()
        Path(save_fig_shrink).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_fig_shrink, dpi=160)

    print(f"Saved: {latent_fp}")
    print(f"Saved: {obs_fp}")
    print(f"Saved: {shrink_fp}")
    print(f"Saved: {summary_fp}")
    print(f"Coverage: latent90={latent_cov90:.3f}, obs90={obs_cov90:.3f}, RMSE(lat median)={rmse_latent_median:.5f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--post", required=True)
    ap.add_argument("--rho0", type=float, default=0.60)
    ap.add_argument("--T_ref_C", type=float, required=True)
    ap.add_argument("--out_dir", default="reports/tables")
    ap.add_argument("--max_draws", type=int, default=800)
    ap.add_argument("--solver", default="euler", choices=["euler", "rk4"])
    ap.add_argument("--step_size_sec", type=float, default=5.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--save_fig_rho", default=None)
    ap.add_argument("--save_fig_shrink", default=None)
    args = ap.parse_args()
    main(
        args.data,
        args.post,
        args.out_dir,
        args.rho0,
        args.T_ref_C,
        args.max_draws,
        args.save_fig_rho,
        args.save_fig_shrink,
        solver=args.solver,
        step_size_sec=args.step_size_sec,
        seed=args.seed,
    )
