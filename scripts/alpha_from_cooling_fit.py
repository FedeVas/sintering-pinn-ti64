
r"""
alpha_from_cooling_fit_v3_2.py
------------------------------
Robust baseline fit for ΔL/L0 vs T (cooling branch). Fixes derivative calculation and
guards against tiny/zero ΔT that caused gigantic α values.

Key changes vs v3.1:
- Use np.gradient(eps_fit, T) directly (coordinates), not with ΔT array
- Drop non-increasing T and enforce a minimum temperature step (--min_dT)
- Keep monotone regression + outlier removal + smoothing

Usage (your case):
  python scripts\alpha_from_cooling_fit_v3_2.py ^
    --cool_csv data\raw\TemperatureRelativeDisplacement.csv ^
    --header none --sep ";" --decimal "," ^
    --round_T_decimals 2 --mad_k 8 --smooth_win_frac 0.03 --min_dT 0.5 ^
    --out_dir reports\tables ^
    --save_fig reports\figures\alpha_baseline.png
"""
from __future__ import annotations
import argparse, pandas as pd, numpy as np
from pathlib import Path

def moving_average(x, w):
    w = int(max(1, w))
    if w <= 1 or w >= len(x): return x.copy()
    if w % 2 == 0: w += 1
    pad = w//2
    xp = np.pad(x, (pad, pad), mode='edge')
    return np.convolve(xp, np.ones(w)/w, mode='valid')

def dedup_by_rounding(T, eps, decimals=2):
    df = pd.DataFrame({"T": T, "eps": eps})
    df["T_round"] = df["T"].round(decimals)
    g = df.groupby("T_round", as_index=False).agg({"T":"mean","eps":"mean"})
    return g["T"].to_numpy(), g["eps"].to_numpy()

def mad_based_filter(y, k=8.0):
    y = np.asarray(y, float)
    med = np.median(y)
    mad = np.median(np.abs(y - med)) + 1e-12
    lo = med - k * 1.4826 * mad
    hi = med + k * 1.4826 * mad
    return (y >= lo) & (y <= hi)

def isotonic_increasing(y):
    y = np.asarray(y, float)
    n = len(y)
    blocks = []
    for i in range(n):
        blocks.append([i, i, y[i], 1])
        while len(blocks) >= 2:
            s1, e1, sum1, cnt1 = blocks[-2]
            s2, e2, sum2, cnt2 = blocks[-1]
            if (sum1/cnt1) <= (sum2/cnt2): break
            blocks[-2] = [s1, e2, sum1+sum2, cnt1+cnt2]
            blocks.pop()
    yhat = np.empty(n, dtype=float)
    for s, e, sm, ct in blocks:
        yhat[s:e+1] = sm/ct
    return yhat

def load_table(fp, header_mode, sep, decimal):
    header = 0 if header_mode == 'infer' else None
    df = pd.read_csv(fp, sep=sep, decimal=decimal, header=header)
    if header is None:
        if df.shape[1] < 2:
            raise SystemExit(f"[ERROR] expected >=2 columns, got shape={df.shape}. Check --sep/--decimal and quoting.")
        df = df.iloc[:, :2]
        df.columns = ["T_C", "dL_over_L0"]
    else:
        if "T_C" not in df.columns or "dL_over_L0" not in df.columns:
            cols = df.columns.tolist()
            if len(cols) >= 2:
                df = df.iloc[:, :2].copy()
                df.columns = ["T_C", "dL_over_L0"]
    for c in ["T_C", "dL_over_L0"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["T_C", "dL_over_L0"])
    return df

def enforce_min_dt(T, eps, min_dT):
    # remove points that do not increase at least by min_dT
    T2 = [T[0]]; E2 = [eps[0]]
    for i in range(1, len(T)):
        if T[i] - T2[-1] >= min_dT:
            T2.append(T[i]); E2.append(eps[i])
        else:
            # merge by averaging to keep smoothness
            T2[-1] = (T2[-1] + T[i]) * 0.5
            E2[-1] = (E2[-1] + eps[i]) * 0.5
    return np.asarray(T2), np.asarray(E2)

def main(cool_fp, header_mode, sep, decimal, round_T_decimals, mad_k, smooth_win_frac, min_dT, out_dir, save_fig):
    df = load_table(cool_fp, header_mode, sep, decimal)
    T = df["T_C"].to_numpy(dtype=float)
    eps = df["dL_over_L0"].to_numpy(dtype=float)

    # sort ascending
    idx = np.argsort(T)
    T = T[idx]; eps = eps[idx]

    # deduplicate close T
    T, eps = dedup_by_rounding(T, eps, decimals=round_T_decimals)

    # slope-based outlier filter
    dT = np.diff(T); dE = np.diff(eps)
    slope = np.where(dT != 0, dE/dT, np.nan)
    keep = np.ones_like(T, dtype=bool)
    if len(slope) > 5:
        sm = mad_based_filter(slope, k=mad_k)
        keep[1:] &= sm
        keep[:-1] &= sm
        T = T[keep]; eps = eps[keep]

    # enforce strictly increasing with minimum ΔT
    T, eps = enforce_min_dt(T, eps, min_dT)

    # isotonic (monotone increasing) + smoothing
    eps_iso = isotonic_increasing(eps)
    win = max(3, int(len(eps_iso) * float(smooth_win_frac)))
    if win % 2 == 0: win += 1
    eps_fit = moving_average(eps_iso, win)

    # derivative wrt coordinates (safe)
    if len(T) >= 3:
        alpha = np.gradient(eps_fit, T, edge_order=2)
    else:
        alpha = np.full_like(eps_fit, np.nan, dtype=float)

    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    out_fp = out_dir / "alpha_baseline.csv"
    import pandas as pd
    pd.DataFrame({"T_C": T, "dL_over_L0_fit": eps_fit, "alpha_fit_per_C": alpha}).to_csv(out_fp, index=False)

    if save_fig:
        import matplotlib.pyplot as plt
        plt.figure()
        plt.plot(T, eps, linestyle='--', label='raw (cooling)')
        plt.plot(T, eps_fit, label='smoothed baseline')
        plt.xlabel("T, °C"); plt.ylabel("ΔL/L0"); plt.legend(); plt.tight_layout()
        Path(save_fig).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_fig, dpi=160)

    print("Saved:", out_fp, (("+ " + save_fig) if save_fig else ""))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cool_csv", required=True)
    ap.add_argument("--header", choices=["infer","none"], default="infer")
    ap.add_argument("--sep", default=",")
    ap.add_argument("--decimal", default=".")
    ap.add_argument("--round_T_decimals", type=int, default=2)
    ap.add_argument("--mad_k", type=float, default=8.0)
    ap.add_argument("--smooth_win_frac", type=float, default=0.03)
    ap.add_argument("--min_dT", type=float, default=0.5)
    ap.add_argument("--out_dir", default="reports/tables")
    ap.add_argument("--save_fig", default=None)
    args = ap.parse_args()
    main(args.cool_csv, args.header, args.sep, args.decimal, args.round_T_decimals, args.mad_k, args.smooth_win_frac, args.min_dT, args.out_dir, args.save_fig)
