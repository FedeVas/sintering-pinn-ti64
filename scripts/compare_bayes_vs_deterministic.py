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
    logA0 = float(log_kref) + Q / (R * Tref)
    for i in range(len(t) - 1):
        dt = t[i + 1] - t[i]
        Ti = T[i]
        dr = np.exp(logA0) * np.exp(-Q / (R * Ti)) * max(0.0, 1.0 - rho[i]) ** n
        rho[i + 1] = min(0.999, max(0.0, rho[i] + dr * dt))
    return rho


def s_from_rho(rho, rho0):
    rho = np.asarray(rho, float)
    return 1.0 - np.power(rho0 / np.maximum(rho, 1e-12), 1.0 / 3.0)


def summarize_model(label, params_df, t, T, y, rho0, T_ref_C, n_draws_max=600, seed=42):
    df = params_df.dropna().copy()
    if len(df) > n_draws_max:
        df = df.sample(n_draws_max, random_state=seed)

    rho_draws = []
    sigma_draws = []
    for _, r in df.iterrows():
        rho_draws.append(euler_simulate_kref(t, T, rho0, r.log_kref, r.n, r.Q_kJmol, T_ref_C))
        sigma_draws.append(float(r.sigma))
    RHO = np.vstack(rho_draws)
    SIG = np.asarray(sigma_draws, float)

    rho_p50 = np.percentile(RHO, 50, axis=0)
    rho_p05 = np.percentile(RHO, 5, axis=0)
    rho_p95 = np.percentile(RHO, 95, axis=0)

    if len(df) == 1:
        z = 1.6448536269514722  # two-sided 90% interval
        obs_p05 = rho_p50 - z * SIG[0]
        obs_p95 = rho_p50 + z * SIG[0]
    else:
        rng = np.random.default_rng(seed)
        YOBS = RHO + rng.normal(0.0, SIG[:, None], size=RHO.shape)
        obs_p05 = np.percentile(YOBS, 5, axis=0)
        obs_p95 = np.percentile(YOBS, 95, axis=0)

    s_true_final = float(s_from_rho(np.array([y[-1]]), rho0)[0])
    s_pred_final = float(s_from_rho(np.array([rho_p50[-1]]), rho0)[0])

    return {
        'model': label,
        'n_draws': int(len(df)),
        'rmse_rho_median': float(np.sqrt(np.mean((rho_p50 - y) ** 2))),
        'mae_rho_median': float(np.mean(np.abs(rho_p50 - y))),
        'abs_err_rho_final': float(abs(rho_p50[-1] - y[-1])),
        'abs_err_s_final': float(abs(s_pred_final - s_true_final)),
        'coverage90_latent': float(np.mean((y >= rho_p05) & (y <= rho_p95))),
        'coverage90_obs': float(np.mean((y >= obs_p05) & (y <= obs_p95))),
        'mean_width90_obs': float(np.mean(obs_p95 - obs_p05)),
        'final_width90_obs': float(obs_p95[-1] - obs_p05[-1]),
        'sigma_mean': float(SIG.mean()),
    }


def main(data_fp, bayes_fp, det_fp, rho0, T_ref_C, out_csv, n_draws_max=600, sample_id='first'):
    df = pd.read_csv(data_fp).sort_values(["sample_id", "t_sec"])
    groups = list(df.groupby("sample_id"))
    if not groups:
        raise SystemExit(f"[ERROR] empty data file: {data_fp}")
    if sample_id == 'first':
        sid, g = groups[0]
    else:
        wanted = None
        for sid_, g_ in groups:
            if sid_ == sample_id:
                wanted = (sid_, g_)
                break
        if wanted is None:
            raise SystemExit(f"[ERROR] sample_id={sample_id} not found; available={[sid for sid, _ in groups]}")
        sid, g = wanted
    t = g["t_sec"].values
    T = g["T_C"].values
    y = g["rho_rel"].values

    bayes = pd.read_csv(bayes_fp)
    det = pd.read_csv(det_fp)

    rows = [
        summarize_model('bayes_posterior', bayes, t, T, y, rho0, T_ref_C, n_draws_max=n_draws_max),
        summarize_model('deterministic_point', det, t, T, y, rho0, T_ref_C, n_draws_max=n_draws_max),
    ]
    out = pd.DataFrame(rows)
    out.insert(0, 'sample_id', sid)

    out_fp = Path(out_csv)
    out_fp.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_fp, index=False)
    print(f"Saved: {out_fp}")
    print(out.to_string(index=False))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--bayes_post', required=True)
    ap.add_argument('--det_post', required=True)
    ap.add_argument('--rho0', type=float, default=0.60)
    ap.add_argument('--T_ref_C', type=float, required=True)
    ap.add_argument('--n_draws_max', type=int, default=600)
    ap.add_argument('--out_csv', default='reports/tables/model_comparison.csv')
    ap.add_argument('--sample_id', default='first')
    args = ap.parse_args()
    main(args.data, args.bayes_post, args.det_post, args.rho0, args.T_ref_C, args.out_csv, n_draws_max=args.n_draws_max, sample_id=args.sample_id)
