from __future__ import annotations
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

R = 8.3145


def euler_simulate_kref(t, T, rho0, log_kref, n, Q_kJ, T_ref_C):
    t = np.asarray(t, float)
    T = np.asarray(T, float) + 273.15
    rho = np.empty_like(t, float)
    rho[0] = float(rho0)
    Tref = T_ref_C + 273.15
    Q = float(Q_kJ) * 1000.0
    logA0 = float(log_kref) + Q / (R * Tref)
    n = float(n)
    for i in range(len(t) - 1):
        dt = t[i + 1] - t[i]
        Ti = T[i]
        dr = np.exp(logA0) * np.exp(-Q / (R * Ti)) * max(0.0, 1.0 - rho[i]) ** n
        rho[i + 1] = min(0.999, max(0.0, rho[i] + dr * dt))
    return rho


def main(data_fp, rho0, T_ref_C, out_csv,
         init_log_kref=-5.6, init_n=2.0, init_Q=170.0,
         b_log_kref='-12,2', b_n='0.5,6.0', b_Q='80,280', sample_id='first'):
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

    lo_lk, hi_lk = [float(x) for x in b_log_kref.split(',')]
    lo_n, hi_n = [float(x) for x in b_n.split(',')]
    lo_q, hi_q = [float(x) for x in b_Q.split(',')]
    bounds = [(lo_lk, hi_lk), (lo_n, hi_n), (lo_q, hi_q)]

    def objective(theta):
        log_kref, n, Q_kJ = theta
        rho = euler_simulate_kref(t, T, rho0, log_kref, n, Q_kJ, T_ref_C)
        resid = rho - y
        return float(np.mean(resid ** 2))

    x0 = np.array([init_log_kref, init_n, init_Q], dtype=float)
    res = minimize(objective, x0=x0, bounds=bounds, method='L-BFGS-B')
    if not res.success:
        print(f"[WARN] optimizer status: {res.message}")

    log_kref, n, Q_kJ = res.x
    rho_pred = euler_simulate_kref(t, T, rho0, log_kref, n, Q_kJ, T_ref_C)
    sigma = float(np.sqrt(np.mean((rho_pred - y) ** 2)))

    out_fp = Path(out_csv)
    out_fp.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([
        {
            'log_kref': log_kref,
            'n': n,
            'Q_kJmol': Q_kJ,
            'sigma': sigma,
            'objective_mse': float(np.mean((rho_pred - y) ** 2)),
            'sample_id': sid,
            'optimizer_success': bool(res.success),
            'optimizer_message': str(res.message),
        }
    ]).to_csv(out_fp, index=False)
    print(f"Saved: {out_fp}")
    print(f"sample_id={sid}, log_kref={log_kref:.6f}, n={n:.6f}, Q_kJmol={Q_kJ:.6f}, sigma={sigma:.6f}")


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--rho0', type=float, default=0.60)
    ap.add_argument('--T_ref_C', type=float, required=True)
    ap.add_argument('--out_csv', default='reports/tables/deterministic_params_kref.csv')
    ap.add_argument('--init_log_kref', type=float, default=-5.6)
    ap.add_argument('--init_n', type=float, default=2.0)
    ap.add_argument('--init_Q', type=float, default=170.0)
    ap.add_argument('--b_log_kref', default='-12,2')
    ap.add_argument('--b_n', default='0.5,6.0')
    ap.add_argument('--b_Q', default='80,280')
    ap.add_argument('--sample_id', default='first')
    args = ap.parse_args()
    main(
        args.data,
        args.rho0,
        args.T_ref_C,
        args.out_csv,
        init_log_kref=args.init_log_kref,
        init_n=args.init_n,
        init_Q=args.init_Q,
        b_log_kref=args.b_log_kref,
        b_n=args.b_n,
        b_Q=args.b_Q,
        sample_id=args.sample_id,
    )
