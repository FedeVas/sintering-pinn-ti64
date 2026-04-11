
import argparse, pandas as pd
import matplotlib.pyplot as plt

def main(inp):
    df = pd.read_csv(inp)
    g = df.sort_values("t_sec")
    fig, ax1 = plt.subplots()
    ax1.plot(g["t_sec"], g["rho_rel"], label="rho_rel")
    ax1.set_xlabel("t, s"); ax1.set_ylabel("rho_rel")
    ax2 = ax1.twinx()
    ax2.plot(g["t_sec"], g["T_C"], linestyle="--", label="T_C", alpha=0.7)
    ax2.set_ylabel("T, °C")
    fig.tight_layout()
    plt.show()

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    args = ap.parse_args()
    main(args.inp)
