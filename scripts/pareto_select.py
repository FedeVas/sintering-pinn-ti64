from __future__ import annotations
import argparse
from pathlib import Path

import pandas as pd


def is_dominated_biobjective(a, b):
    """Return True if row b dominates row a under {rho_final_p50 maximize, t_total_sec minimize}."""
    return (
        (b['rho_final_p50'] >= a['rho_final_p50']) and
        (b['t_total_sec'] <= a['t_total_sec']) and
        (
            (b['rho_final_p50'] > a['rho_final_p50']) or
            (b['t_total_sec'] < a['t_total_sec'])
        )
    )


def pareto_front(df):
    idxs = df.index.tolist()
    keep = []
    for i in idxs:
        dominated = False
        for j in idxs:
            if i == j:
                continue
            if is_dominated_biobjective(df.loc[i], df.loc[j]):
                dominated = True
                break
        if not dominated:
            keep.append(i)
    return df.loc[keep].copy()


def main(in_csv, min_rho_p05, min_prob, max_Tmax, max_hold, max_rate,
         max_s_p50, max_extrapolation_C, top_k, out_front, out_top):
    df = pd.read_csv(in_csv)

    mask = (
        (df['rho_final_p05'] >= min_rho_p05) &
        (df['p_rho_ge_target'] >= min_prob) &
        (df['Tmax_C'] <= max_Tmax) &
        (df['hold_min'] <= max_hold) &
        (df['rate_up_C_per_min'] <= max_rate)
    )
    if max_s_p50 is not None:
        mask &= (df['s_final_p50'] <= max_s_p50)
    if max_extrapolation_C is not None and 'extrapolation_margin_C' in df.columns:
        margin = df['extrapolation_margin_C'].fillna(0.0)
        mask &= (margin <= max_extrapolation_C)

    dfc = df[mask].copy()
    if dfc.empty:
        print('[WARN] No scenarios satisfy constraints; falling back to full scan.')
        dfc = df.copy()

    front = pareto_front(dfc)
    front = front.sort_values(
        ['p_rho_ge_target', 'rho_final_p50', 't_total_sec', 's_final_p50'],
        ascending=[False, False, True, True],
    )

    out_front = Path(out_front)
    out_front.parent.mkdir(parents=True, exist_ok=True)
    front.to_csv(out_front, index=False)

    top = front.head(top_k).copy()
    top.to_csv(out_top, index=False)

    print(f'[OK] Pareto front saved to {out_front}')
    print(f'[OK] Top-{top_k} saved to {out_top}')
    print(f'[INFO] Considered {len(dfc)} scenarios (after constraints) out of {len(df)} total.')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--in_csv', required=True)
    ap.add_argument('--min_rho_p05', type=float, default=0.94)
    ap.add_argument('--min_prob', type=float, default=0.90, help='minimum P(rho_final >= target_rho)')
    ap.add_argument('--max_Tmax', type=float, default=1375)
    ap.add_argument('--max_hold', type=float, default=120)
    ap.add_argument('--max_rate', type=float, default=20)
    ap.add_argument('--max_s_p50', type=float, default=None)
    ap.add_argument('--max_extrapolation_C', type=float, default=None)
    ap.add_argument('--top_k', type=int, default=10)
    ap.add_argument('--out_front', default='reports/tables/pareto_front.csv')
    ap.add_argument('--out_top', default='reports/tables/pareto_top10.csv')
    args = ap.parse_args()
    main(
        args.in_csv,
        args.min_rho_p05,
        args.min_prob,
        args.max_Tmax,
        args.max_hold,
        args.max_rate,
        args.max_s_p50,
        args.max_extrapolation_C,
        args.top_k,
        args.out_front,
        args.out_top,
    )
