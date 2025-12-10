
import argparse, pandas as pd, numpy as np
from pathlib import Path
R = 8.3145

def theta_integral(t, T, Q_Jmol, use_1_over_T=True):
    fT = np.exp(-Q_Jmol/(R*T))
    if use_1_over_T:
        fT = fT / T
    dt = np.diff(t, prepend=t[:1])
    return np.cumsum(fT * dt)

def main(inp, out, Q_kJmol=180.0):
    df = pd.read_csv(inp)
    out_blocks = []
    for sid, g in df.groupby("sample_id"):
        g = g.sort_values("t_sec").copy()
        t = g["t_sec"].values.astype(float)
        T = (g["T_C"].values.astype(float) + 273.15)
        theta = theta_integral(t, T, Q_kJmol*1e3)
        g["theta"] = theta
        out_blocks.append(g)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    pd.concat(out_blocks, ignore_index=True).to_csv(out, index=False)
    print("Saved:", out)

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--in", dest="inp", required=True)
    p.add_argument("--out", dest="out", required=True)
    p.add_argument("--Q_kJmol", type=float, default=180.0)
    args = p.parse_args()
    main(args.inp, args.out, args.Q_kJmol)
