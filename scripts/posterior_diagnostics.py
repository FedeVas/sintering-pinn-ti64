from __future__ import annotations
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

R = 8.3145


def euler_simulate_kref(t, T, rho0, log_kref, n, Q_kJ, T_ref_C):
    t = np.asarray(t, float)
    T = np.asarray(T, float) + 273.15
    rho = np.empty_like(t, float)
    rho[0] = float(rho0)
    Tref = float(T_ref_C) + 273.15
    Q = float(Q_kJ) * 1000.0
    n = float(n)
    logA0 = float(log_kref) + Q / (R * Tref)
    for i in range(len(t) - 1):
        dt = float(t[i + 1] - t[i])
        dr = np.exp(logA0) * np.exp(-Q / (R * T[i])) * max(0.0, 1.0 - rho[i]) ** n
        rho[i + 1] = min(0.999, max(0.0, rho[i] + dr * dt))
    return rho


def rk4_simulate_kref(t, T, rho0, log_kref, n, Q_kJ, T_ref_C, step_size_sec=5.0):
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
            tt = tt + h
        rho[k + 1] = r
    return rho


def simulate(t, T, rho0, log_kref, n, Q_kJ, T_ref_C, solver="euler", step_size_sec=5.0):
    if str(solver).lower() == "rk4":
        return rk4_simulate_kref(t, T, rho0, log_kref, n, Q_kJ, T_ref_C, step_size_sec=step_size_sec)
    return euler_simulate_kref(t, T, rho0, log_kref, n, Q_kJ, T_ref_C)


def load_sample(data_fp, sample_id="first"):
    df = pd.read_csv(data_fp).sort_values(["sample_id", "t_sec"])
    groups = list(df.groupby("sample_id"))
    if not groups:
        raise SystemExit(f"[ERROR] empty data file: {data_fp}")
    if sample_id == "first":
        sid, g = groups[0]
    else:
        found = [(sid, g) for sid, g in groups if sid == sample_id]
        if not found:
            raise SystemExit(f"[ERROR] sample_id={sample_id} not found; available={[sid for sid, _ in groups]}")
        sid, g = found[0]
    return sid, g["t_sec"].to_numpy(), g["T_C"].to_numpy(), g["rho_rel"].to_numpy()


def sample_posterior_predictive(post_df, t, T, rho0, T_ref_C, solver="euler", step_size_sec=5.0, max_draws=600, seed=42):
    post = post_df.dropna().copy()
    if len(post) > max_draws:
        post = post.sample(max_draws, random_state=seed)
    if len(post) == 0:
        raise SystemExit("[ERROR] empty posterior file")
    rho_draws = []
    sigma_draws = []
    for _, r in post.iterrows():
        rho = simulate(t, T, rho0, r.log_kref, r.n, r.Q_kJmol, T_ref_C, solver=solver, step_size_sec=step_size_sec)
        rho_draws.append(rho)
        sigma_draws.append(float(r.sigma))
    RHO = np.vstack(rho_draws)
    SIG = np.asarray(sigma_draws, float)
    rng = np.random.default_rng(seed)
    YOBS = RHO + rng.normal(loc=0.0, scale=SIG[:, None], size=RHO.shape)
    return RHO, YOBS, SIG


def deterministic_predictive(det_df, t, T, rho0, T_ref_C, solver="euler", step_size_sec=5.0):
    row = det_df.iloc[0]
    rho = simulate(t, T, rho0, row.log_kref, row.n, row.Q_kJmol, T_ref_C, solver=solver, step_size_sec=step_size_sec)
    sigma = float(row.sigma)
    return rho, sigma


def interval_coverage(samples, y, levels=(0.5, 0.8, 0.9, 0.95)):
    rows = []
    samples = np.asarray(samples, float)
    y = np.asarray(y, float)
    for lvl in levels:
        alpha = 1.0 - float(lvl)
        lo = np.quantile(samples, alpha / 2.0, axis=0)
        hi = np.quantile(samples, 1.0 - alpha / 2.0, axis=0)
        rows.append({
            "nominal": float(lvl),
            "empirical": float(np.mean((y >= lo) & (y <= hi))),
            "mean_width": float(np.mean(hi - lo)),
            "final_width": float(hi[-1] - lo[-1]),
        })
    return pd.DataFrame(rows)


def norm_interval_coverage(mu, sigma, y, levels=(0.5, 0.8, 0.9, 0.95)):
    rows = []
    mu = np.asarray(mu, float)
    y = np.asarray(y, float)
    sigma = float(sigma)
    for lvl in levels:
        z = stats.norm.ppf(0.5 + float(lvl) / 2.0)
        lo = mu - z * sigma
        hi = mu + z * sigma
        rows.append({
            "nominal": float(lvl),
            "empirical": float(np.mean((y >= lo) & (y <= hi))),
            "mean_width": float(np.mean(hi - lo)),
            "final_width": float(hi[-1] - lo[-1]),
        })
    return pd.DataFrame(rows)


def _safe_sd(x):
    x = np.asarray(x, float)
    sd = np.std(x, axis=0, ddof=1)
    return np.maximum(sd, 1e-8)


def save_fit_overlay(fig_fp, t, y, bayes_RHO, bayes_YOBS, det_mu=None):
    bayes_lat = np.quantile(bayes_RHO, [0.05, 0.50, 0.95], axis=0)
    bayes_obs = np.quantile(bayes_YOBS, [0.05, 0.50, 0.95], axis=0)
    plt.figure(figsize=(8, 5))
    plt.fill_between(t, bayes_obs[0], bayes_obs[2], alpha=0.18, label="Bayes obs 90%")
    plt.fill_between(t, bayes_lat[0], bayes_lat[2], alpha=0.25, label="Bayes latent 90%")
    plt.plot(t, bayes_lat[1], label="Bayes median")
    if det_mu is not None:
        plt.plot(t, det_mu, linestyle="--", label="Deterministic point")
    plt.scatter(t, y, s=10, alpha=0.8, label="Observed rho")
    plt.xlabel("t, s")
    plt.ylabel("relative density")
    plt.legend()
    plt.tight_layout()
    Path(fig_fp).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(fig_fp, dpi=180)
    plt.close()


def residual_plots(fig_dir, t, T, bayes_resid_df, det_resid_df):
    fig_dir = Path(fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)

    # Residual vs time
    plt.figure(figsize=(8, 4.5))
    plt.scatter(t, bayes_resid_df["std_resid"], s=16, alpha=0.8, label="Bayes")
    plt.scatter(t, det_resid_df["std_resid"], s=16, alpha=0.8, label="Deterministic")
    plt.axhline(0.0, linestyle="--")
    plt.xlabel("t, s")
    plt.ylabel("standardized residual")
    plt.legend()
    plt.tight_layout()
    plt.savefig(fig_dir / "residual_vs_time.png", dpi=180)
    plt.close()

    # Residual vs temperature
    plt.figure(figsize=(8, 4.5))
    plt.scatter(T, bayes_resid_df["std_resid"], s=16, alpha=0.8, label="Bayes")
    plt.scatter(T, det_resid_df["std_resid"], s=16, alpha=0.8, label="Deterministic")
    plt.axhline(0.0, linestyle="--")
    plt.xlabel("T, °C")
    plt.ylabel("standardized residual")
    plt.legend()
    plt.tight_layout()
    plt.savefig(fig_dir / "residual_vs_temperature.png", dpi=180)
    plt.close()

    # Histogram
    plt.figure(figsize=(8, 4.5))
    plt.hist(bayes_resid_df["std_resid"], bins=20, alpha=0.6, density=True, label="Bayes")
    plt.hist(det_resid_df["std_resid"], bins=20, alpha=0.6, density=True, label="Deterministic")
    x = np.linspace(-4, 4, 200)
    plt.plot(x, stats.norm.pdf(x), label="N(0,1)")
    plt.xlabel("standardized residual")
    plt.ylabel("density")
    plt.legend()
    plt.tight_layout()
    plt.savefig(fig_dir / "residual_hist.png", dpi=180)
    plt.close()

    # QQ plot for Bayes only
    plt.figure(figsize=(5, 5))
    stats.probplot(bayes_resid_df["std_resid"], dist="norm", plot=plt)
    plt.tight_layout()
    plt.savefig(fig_dir / "residual_qq_bayes.png", dpi=180)
    plt.close()


def calibration_plot(fig_fp, bayes_cal, det_cal):
    plt.figure(figsize=(6, 6))
    plt.plot([0, 1], [0, 1], linestyle="--", label="ideal")
    plt.plot(bayes_cal["nominal"], bayes_cal["empirical"], marker="o", label="Bayes")
    plt.plot(det_cal["nominal"], det_cal["empirical"], marker="o", label="Deterministic")
    for _, r in bayes_cal.iterrows():
        plt.annotate(f"{int(round(100*r['nominal']))}%", (r["nominal"], r["empirical"]), textcoords="offset points", xytext=(4, 4))
    plt.xlabel("nominal coverage")
    plt.ylabel("empirical coverage")
    plt.xlim(0.45, 1.0)
    plt.ylim(0.45, 1.0)
    plt.legend()
    plt.tight_layout()
    Path(fig_fp).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(fig_fp, dpi=180)
    plt.close()


def main(data_fp, bayes_fp, det_fp, out_dir, rho0, T_ref_C, sample_id="first",
         bayes_solver="euler", det_solver="euler", step_size_sec=5.0, max_draws=600, seed=42):
    sid, t, T, y = load_sample(data_fp, sample_id=sample_id)
    bayes_post = pd.read_csv(bayes_fp)
    det_post = pd.read_csv(det_fp)

    RHO_b, YOBS_b, SIG_b = sample_posterior_predictive(
        bayes_post, t, T, rho0, T_ref_C,
        solver=bayes_solver, step_size_sec=step_size_sec,
        max_draws=max_draws, seed=seed,
    )
    det_mu, det_sigma = deterministic_predictive(det_post, t, T, rho0, T_ref_C, solver=det_solver, step_size_sec=step_size_sec)

    bayes_obs_mu = np.median(YOBS_b, axis=0)
    bayes_obs_sd = _safe_sd(YOBS_b)
    bayes_lat_mu = np.median(RHO_b, axis=0)
    bayes_lat_sd = _safe_sd(RHO_b)

    det_std_resid = (y - det_mu) / max(det_sigma, 1e-8)
    bayes_std_resid = (y - bayes_obs_mu) / bayes_obs_sd

    bayes_resid = pd.DataFrame({
        "sample_id": sid,
        "t_sec": t,
        "T_C": T,
        "rho_true": y,
        "rho_latent_p50": bayes_lat_mu,
        "rho_obs_p50": bayes_obs_mu,
        "resid_latent": y - bayes_lat_mu,
        "resid_obs": y - bayes_obs_mu,
        "std_resid": bayes_std_resid,
        "pred_sd_obs": bayes_obs_sd,
        "pred_sd_latent": bayes_lat_sd,
    })
    det_resid = pd.DataFrame({
        "sample_id": sid,
        "t_sec": t,
        "T_C": T,
        "rho_true": y,
        "rho_pred": det_mu,
        "resid": y - det_mu,
        "std_resid": det_std_resid,
        "pred_sd_obs": det_sigma,
    })

    bayes_cal = interval_coverage(YOBS_b, y)
    det_cal = norm_interval_coverage(det_mu, det_sigma, y)
    bayes_cal.insert(0, "model", "bayes_obs")
    det_cal.insert(0, "model", "deterministic")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    bayes_resid.to_csv(out_dir / "residuals_bayes.csv", index=False)
    det_resid.to_csv(out_dir / "residuals_deterministic.csv", index=False)
    pd.concat([bayes_cal, det_cal], ignore_index=True).to_csv(out_dir / "calibration_summary.csv", index=False)

    summary = pd.DataFrame([
        {
            "sample_id": sid,
            "bayes_rmse_latent_p50": float(np.sqrt(np.mean((bayes_lat_mu - y) ** 2))),
            "bayes_rmse_obs_p50": float(np.sqrt(np.mean((bayes_obs_mu - y) ** 2))),
            "det_rmse": float(np.sqrt(np.mean((det_mu - y) ** 2))),
            "bayes_std_resid_mean": float(np.mean(bayes_std_resid)),
            "bayes_std_resid_sd": float(np.std(bayes_std_resid, ddof=1)),
            "det_std_resid_mean": float(np.mean(det_std_resid)),
            "det_std_resid_sd": float(np.std(det_std_resid, ddof=1)),
            "det_sigma": float(det_sigma),
            "bayes_sigma_mean": float(np.mean(SIG_b)),
        }
    ])
    summary.to_csv(out_dir / "diagnostics_summary.csv", index=False)

    save_fit_overlay(fig_dir / "fit_overlay.png", t, y, RHO_b, YOBS_b, det_mu=det_mu)
    residual_plots(fig_dir, t, T, bayes_resid, det_resid)
    calibration_plot(fig_dir / "calibration_plot.png", bayes_cal, det_cal)

    print(f"Saved diagnostics to: {out_dir}")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--bayes_post", required=True)
    ap.add_argument("--det_post", required=True)
    ap.add_argument("--out_dir", default="reports/diagnostics")
    ap.add_argument("--rho0", type=float, default=0.60)
    ap.add_argument("--T_ref_C", type=float, default=1300.0)
    ap.add_argument("--sample_id", default="first")
    ap.add_argument("--bayes_solver", choices=["euler", "rk4"], default="euler")
    ap.add_argument("--det_solver", choices=["euler", "rk4"], default="euler")
    ap.add_argument("--step_size_sec", type=float, default=5.0)
    ap.add_argument("--max_draws", type=int, default=600)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    main(
        args.data,
        args.bayes_post,
        args.det_post,
        args.out_dir,
        rho0=args.rho0,
        T_ref_C=args.T_ref_C,
        sample_id=args.sample_id,
        bayes_solver=args.bayes_solver,
        det_solver=args.det_solver,
        step_size_sec=args.step_size_sec,
        max_draws=args.max_draws,
        seed=args.seed,
    )
