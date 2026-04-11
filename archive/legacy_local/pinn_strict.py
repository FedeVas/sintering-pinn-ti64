"""
pinn_strict.py (fixed)
----------------------
Drop-in alternative to src/models/pinn.py that enforces strictly increasing time
inside the training script and avoids UnboundLocalError on 'pd'.

Run:
  python -m src.models.pinn_strict --config configs/model.yaml --data data/processed/msc_collapsed.csv
"""
from __future__ import annotations
import argparse, yaml, torch
import numpy as np
import pandas as pd
from torchdiffeq import odeint
from src.physics.sovs_core import interp1_scalar, drho_dt_simple

torch.manual_seed(42)

def make_strictly_increasing_np(t: np.ndarray, eps: float = 1e-9) -> np.ndarray:
    t = np.asarray(t, dtype=float).copy()
    for i in range(1, len(t)):
        if not (t[i] > t[i-1]):
            t[i] = t[i-1] + eps
    return t

def collapse_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    # average duplicates at identical t_sec
    gb = df.groupby("t_sec", as_index=False).agg({
        "T_C": "mean",
        "rho_rel": "mean",
        "pressure_MPa": "mean",
        "atmosphere": "first",
        "T_profile_type": "first",
        "material": "first",
        "process_route": "first",
        "sample_id": "first",
        "stage_label": "first",
        "source": "first",
        "notes": "first"
    })
    return gb

class SinterODE(torch.nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.R = float(cfg["physics"]["R"])
        self.logA0 = torch.nn.Parameter(torch.tensor(-3.0))
        self.n     = torch.nn.Parameter(torch.tensor(2.0))
        self.Q_kJ  = torch.nn.Parameter(torch.tensor(float(cfg["params_priors"]["Q_kJmol"])))

    def forward(self, ti, rhoi, t, T_K):
        T = interp1_scalar(ti, t, T_K)
        return drho_dt_simple(rhoi, T, self.Q_kJ*1e3, self.logA0, self.n, self.R)

def monotonicity_penalty(rho_traj):
    diffs = rho_traj[1:] - rho_traj[:-1]
    return torch.relu(-diffs).mean()

def clamp_bounds_penalty(rho_traj, rho_min=0.0, rho_max=0.999):
    over = torch.relu(rho_traj - rho_max).mean()
    under = torch.relu(rho_min - rho_traj).mean()
    return over + under

def train(config_path, data_path):
    with open(config_path, 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    df = pd.read_csv(data_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    sid, g = list(df.groupby("sample_id"))[0]
    g = g.dropna(subset=["t_sec","T_C","rho_rel"]).sort_values("t_sec")
    g = collapse_duplicates(g)

    # strictly increasing time
    t_np = make_strictly_increasing_np(g["t_sec"].values.astype(float), eps=1e-9)
    T_C_np = g["T_C"].values.astype(float)
    y_np = g["rho_rel"].values.astype(float)

    t = torch.tensor(t_np, dtype=torch.float32, device=device)
    T = torch.tensor(T_C_np + 273.15, dtype=torch.float32, device=device)
    y = torch.tensor(y_np, dtype=torch.float32, device=device)

    model = SinterODE(cfg).to(device)
    lr = float(cfg["training"].get("lr", 1e-3))
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    rho0 = torch.tensor([float(cfg["physics"]["rho0"])], dtype=torch.float32, device=device)
    rho_min = float(cfg["physics"]["rho0"]) * 0.9
    rho_max = float(cfg["physics"]["rho_max"])
    epochs = int(cfg["training"].get("epochs", 3000))
    solver = str(cfg["training"].get("ode_solver", "dopri5"))

    def rhs(ti, rhoi):
        return model(ti, rhoi, t, T)

    for epoch in range(epochs):
        opt.zero_grad()
        rho_traj = odeint(rhs, rho0, t, method=solver).squeeze(-1)
        data_loss = torch.nn.functional.mse_loss(rho_traj, y)
        mono = monotonicity_penalty(rho_traj)
        clamp = clamp_bounds_penalty(rho_traj, rho_min, rho_max)
        loss = (float(cfg["physics"]["data_penalty"]) * data_loss
                + float(cfg["physics"]["monotonic_penalty"]) * mono
                + 0.5 * clamp)
        loss.backward()
        opt.step()
        if epoch % 500 == 0:
            print(f"Epoch {epoch:4d} | loss={loss.item():.6f} data={data_loss.item():.6f} mono={mono.item():.6f}")

    out = pd.DataFrame({"t_sec": t.detach().cpu().numpy(),
                        "rho_pred": rho_traj.detach().cpu().numpy(),
                        "rho_true": y.detach().cpu().numpy()})
    out.to_csv("reports/tables/trajectory_fit.csv", index=False)
    print("Saved: reports/tables/trajectory_fit.csv")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--data", required=True)
    args = ap.parse_args()
    train(args.config, args.data)
