"""
merge_digitized_wpd_v2.py
Merge WebPlotDigitizer CSV exports (semicolon + comma-decimal friendly) into unified 'rho_curves.csv'.
"""
from __future__ import annotations
import argparse, pandas as pd, numpy as np
from pathlib import Path

def read_wpd_xy(fp: str, sep: str|None, decimal: str|None):
    tries = []
    if sep is None and decimal is None:
        tries = [
            dict(sep=None, engine='python', decimal='.'),
            dict(sep=';', decimal=','),
            dict(sep=',', decimal='.'),
        ]
    else:
        tries = [dict(sep=sep, decimal=decimal if decimal else '.')]
    last_err = None
    for kw in tries:
        try:
            df = pd.read_csv(fp, **kw)
            for a,b in [('X','Y'), ('x','y'), ('Time','Value'), ('t','y'), ('time','value'), ('time','y'), ('X Data','Y Data')]:
                if a in df.columns and b in df.columns:
                    x = pd.to_numeric(df[a], errors='coerce').values
                    y = pd.to_numeric(df[b], errors='coerce').values
                    if np.isfinite(x).sum()>1 and np.isfinite(y).sum()>1:
                        return x, y
            num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
            if len(num_cols) >= 2:
                x = pd.to_numeric(df[num_cols[0]], errors='coerce').values
                y = pd.to_numeric(df[num_cols[1]], errors='coerce').values
                if np.isfinite(x).sum()>1 and np.isfinite(y).sum()>1:
                    return x, y
        except Exception as e:
            last_err = e
            continue
    raise RuntimeError(f"Could not parse XY from {fp}. Last error: {last_err}")

def _convert_time_to_sec(x, unit: str):
    unit = (unit or 'auto').lower()
    if unit in ('s','sec','secs','second','seconds'): k = 1.0
    elif unit in ('min','mins','minute','minutes','m'): k = 60.0
    elif unit in ('h','hr','hrs','hour','hours'): k = 3600.0
    else: k = 60.0
    return np.asarray(x, dtype=float) * k

def _ensure_monotone_increasing(t):
    t = np.asarray(t, dtype=float)
    for i in range(1, len(t)):
        if t[i] <= t[i-1]: t[i] = t[i-1] + 1e-9
    return t

def _interp_at(tq, t, y):
    tq = np.asarray(tq, dtype=float); t = np.asarray(t, dtype=float); y = np.asarray(y, dtype=float)
    return np.interp(tq, t, y, left=y[0], right=y[-1])

def main(args):
    t_rho_raw, rho_raw = read_wpd_xy(args.rho_csv, args.sep, args.decimal)
    rho_unit = (args.rho_y_unit or 'auto').lower()
    rho_raw = np.asarray(rho_raw, dtype=float)
    if rho_unit == 'percent' or (rho_unit=='auto' and np.nanmax(rho_raw) > 1.5):
        rho = np.clip(rho_raw / 100.0, 0.0, 0.999)
    else:
        rho = np.clip(rho_raw, 0.0, 0.999)
    t_rho = _convert_time_to_sec(t_rho_raw, args.rho_x_unit)
    t_rho = _ensure_monotone_increasing(t_rho)

    if args.temp_csv:
        t_T_raw, T_raw = read_wpd_xy(args.temp_csv, args.sep, args.decimal)
        T_C = np.asarray(T_raw, dtype=float)
        if (args.T_unit or 'C').upper() == 'K': T_C = T_C - 273.15
        t_T = _convert_time_to_sec(t_T_raw, args.temp_x_unit or args.rho_x_unit)
        t_T = _ensure_monotone_increasing(t_T)
        T_on_rho = _interp_at(t_rho, t_T, T_C)
        T_profile_type = 'isothermal' if np.nanstd(T_on_rho) < 1e-3 else 'programmed'
    else:
        T_on_rho = np.full_like(t_rho, float(args.T_const_C))
        T_profile_type = 'isothermal'

    stage = np.where(t_rho <= t_rho.max()/3, 'early',
             np.where(t_rho <= 2*t_rho.max()/3, 'middle', 'late'))

    out_df = pd.DataFrame({
        "sample_id": args.sample_id,
        "material": args.material,
        "process_route": args.process_route,
        "T_profile_type": T_profile_type,
        "t_sec": t_rho,
        "T_C": T_on_rho,
        "pressure_MPa": float(args.pressure),
        "atmosphere": args.atmosphere,
        "rho_rel": rho,
        "shrinkage_lin_pct": np.nan,
        "stage_label": stage,
        "source": args.source if args.source else "",
        "notes": args.notes if args.notes else ""
    })
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(args.out, index=False)
    print(f"[OK] saved: {args.out}")
    print(f"t: [{t_rho.min():.2f}, {t_rho.max():.2f}] s | T: [{np.nanmin(T_on_rho):.1f}, {np.nanmax(T_on_rho):.1f}] °C | rho: [{np.nanmin(rho):.3f}, {np.nanmax(rho):.3f}]")

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--rho_csv", required=True)
    ap.add_argument("--temp_csv", default=None)
    ap.add_argument("--rho_x_unit", default="min")
    ap.add_argument("--temp_x_unit", default="min")
    ap.add_argument("--rho_y_unit", default="auto", help="fraction|percent|auto")
    ap.add_argument("--T_unit", default="C", help="C|K")
    ap.add_argument("--T_const_C", type=float, default=900.0)
    ap.add_argument("--sep", default=None, help="CSV separator, e.g. ';' or ','; default: autodetect")
    ap.add_argument("--decimal", default=None, help="Decimal mark, e.g. ',' or '.'; default: autodetect")
    ap.add_argument("--sample_id", default="Ti64_SER1")
    ap.add_argument("--material", default="Ti-6Al-4V")
    ap.add_argument("--process_route", default="MBJ_sintering")
    ap.add_argument("--atmosphere", default="Ar")
    ap.add_argument("--pressure", type=float, default=0.0)
    ap.add_argument("--source", default="Digitized from article")
    ap.add_argument("--notes", default="")
    ap.add_argument("--out", default="data/interim/rho_curves.csv")
    args = ap.parse_args()
    main(args)
