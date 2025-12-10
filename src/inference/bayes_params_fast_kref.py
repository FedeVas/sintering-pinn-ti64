
"""
bayes_params_fast_kref.py (fixed)
---------------------------------
Fast Bayesian identification with reparameterization:
  log_kref := log( A0 * exp(-Q/(R*T_ref)) ), T_ref fixed in YAML (e.g., 1300 °C).
SVI / NUTS / MAP supported. No local pandas import (avoids UnboundLocalError).

Run:
  python -m src.inference.bayes_params_fast_kref --config configs/model.yaml --data data/processed/msc_collapsed_Q170_strict.csv
"""
from __future__ import annotations
import argparse, yaml, pandas as pd, torch, pyro, pyro.distributions as dist

pyro.enable_validation(True)
torch.set_default_dtype(torch.float64)

def euler_simulate(t, T, rho0, log_kref, n, Q_kJ, T_ref_C, R=8.3145):
    t = torch.as_tensor(t, dtype=torch.float64)
    T = torch.as_tensor(T, dtype=torch.float64) + 273.15
    rho = torch.empty_like(t, dtype=torch.float64)
    rho[0] = rho0.to(torch.float64)
    Tref = torch.as_tensor(T_ref_C + 273.15, dtype=torch.float64)
    Q = torch.as_tensor(Q_kJ, dtype=torch.float64) * 1e3
    logA0 = torch.as_tensor(log_kref, dtype=torch.float64) + Q/(R*Tref)
    n = torch.as_tensor(n, dtype=torch.float64)
    for i in range(len(t)-1):
        dt = t[i+1] - t[i]
        Ti = T[i]
        dr = torch.exp(logA0) * torch.exp(-Q/(R*Ti)) * torch.clamp(1.0 - rho[i], 0.0, 1.0)**n
        rho[i+1] = torch.clamp(rho[i] + dr * dt, 0.0, 0.999)
    return rho

def rk4_simulate(t, T, rho0, log_kref, n, Q_kJ, T_ref_C, step_size=5.0, R=8.3145):
    t = torch.as_tensor(t, dtype=torch.float64)
    T = torch.as_tensor(T, dtype=torch.float64) + 273.15
    rho = torch.empty_like(t, dtype=torch.float64)
    rho[0] = rho0.to(torch.float64)
    Tref = torch.as_tensor(T_ref_C + 273.15, dtype=torch.float64)
    Q = torch.as_tensor(Q_kJ, dtype=torch.float64) * 1e3
    logA0 = torch.as_tensor(log_kref, dtype=torch.float64) + Q/(R*Tref)
    n = torch.as_tensor(n, dtype=torch.float64)

    def f(ti, ri):
        idx = torch.searchsorted(t, ti.clamp(min=t[0], max=t[-1])).clamp(1, t.numel()-1) - 1
        Tk = T[idx]
        return torch.exp(logA0) * torch.exp(-Q/(R*Tk)) * torch.clamp(1.0 - ri, 0.0, 1.0)**n

    for k in range(len(t)-1):
        ti, tf = t[k], t[k+1]
        h = torch.as_tensor(step_size, dtype=torch.float64)
        r = rho[k]
        tt = ti.clone()
        while tt < tf:
            h_eff = torch.minimum(h, tf - tt)
            k1 = f(tt, r)
            k2 = f(tt + 0.5*h_eff, r + 0.5*h_eff*k1)
            k3 = f(tt + 0.5*h_eff, r + 0.5*h_eff*k2)
            k4 = f(tt + h_eff, r + h_eff*k3)
            r = r + (h_eff/6.0)*(k1 + 2*k2 + 2*k3 + k4)
            r = torch.clamp(r, 0.0, 0.999)
            tt = tt + h_eff
        rho[k+1] = r
    return rho

def thin_series(t, T, y, max_points: int):
    if max_points is None or len(t) <= max_points:
        return t, T, y
    import numpy as np
    idx = np.linspace(0, len(t)-1, int(max_points), dtype=int)
    return t[idx], T[idx], y[idx]

def run_bayes(config_path, data_path):
    with open(config_path, 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    df = pd.read_csv(data_path).sort_values(["sample_id","t_sec"])
    sid, g = list(df.groupby("sample_id"))[0]

    t = g["t_sec"].values
    T = g["T_C"].values
    y = g["rho_rel"].values
    rho0 = torch.tensor([float(cfg["physics"]["rho0"])], dtype=torch.float64)
    R = float(cfg["physics"]["R"])

    bayes_cfg = cfg.get("bayes", {})
    t, T, y = thin_series(t, T, y, bayes_cfg.get("max_points", None))

    solver = bayes_cfg.get("solver", "euler").lower()
    step_size = float(cfg.get("training", {}).get("rk4_step_size_sec", 5.0))
    T_ref_C = float(bayes_cfg.get("T_ref_C", 1300.0))

    pri = bayes_cfg.get("priors", {})
    log_kref_mean = float(pri.get("log_kref_mean", -6.0))
    log_kref_std  = float(pri.get("log_kref_std",  2.0))
    n_mean = float(pri.get("n_mean", 2.0))
    n_std  = float(pri.get("n_std",  0.4))
    Q_mean_kJ = float(pri.get("Q_mean_kJ", 170.0))
    Q_std_kJ  = float(pri.get("Q_std_kJ",  15.0))
    sigma_log_mean = float(pri.get("sigma_log_mean", -3.5))
    sigma_log_std  = float(pri.get("sigma_log_std",  0.5))

    def simulate(log_kref, n, Q_kJ):
        if solver == "euler":
            return euler_simulate(t, T, rho0, log_kref, n, Q_kJ, T_ref_C, R=R)
        else:
            return rk4_simulate(t, T, rho0, log_kref, n, Q_kJ, T_ref_C, step_size=step_size, R=R)

    def model():
        log_kref = pyro.sample("log_kref", dist.Normal(log_kref_mean, log_kref_std))
        n        = pyro.sample("n", dist.Normal(n_mean, n_std))
        Q_kJ     = pyro.sample("Q_kJmol", dist.Normal(Q_mean_kJ, Q_std_kJ))
        sigma    = pyro.sample("sigma", dist.LogNormal(sigma_log_mean, sigma_log_std))
        rho_pred = simulate(log_kref, n, Q_kJ)
        with pyro.plate("data", len(t)):
            pyro.sample("obs", dist.Normal(rho_pred, sigma), obs=torch.as_tensor(y, dtype=torch.float64))

    method = bayes_cfg.get("method", "svi").lower()

    if method == "nuts":
        nuts = pyro.infer.NUTS(
            model,
            target_accept_prob=float(bayes_cfg.get("target_accept_prob", 0.85)),
            max_tree_depth=int(bayes_cfg.get("max_tree_depth", 8)),
        )
        mcmc = pyro.infer.MCMC(
            nuts,
            num_samples=int(bayes_cfg.get("num_samples", 200)),
            warmup_steps=int(bayes_cfg.get("warmup_steps", 200)),
        )
        mcmc.run()
        samples = mcmc.get_samples()

    elif method == "svi":
        guide = pyro.infer.autoguide.AutoDiagonalNormal(model)
        optim = pyro.optim.Adam({"lr": 1e-2})
        svi = pyro.infer.SVI(model, guide, optim, loss=pyro.infer.Trace_ELBO())
        num_steps = int(bayes_cfg.get("svi_num_steps", 3000))
        pyro.clear_param_store()
        for i in range(num_steps):
            loss = svi.step()
            if i % 200 == 0:
                print(f"SVI step {i}: loss={loss:.4f}")
        num_draws = int(bayes_cfg.get("svi_num_draws", 600))
        predictive = pyro.infer.Predictive(model, guide=guide, num_samples=num_draws,
                                           return_sites=["log_kref","n","Q_kJmol","sigma"])
        samples = predictive()

    else:  # MAP
        pyro.clear_param_store()
        guide = pyro.infer.autoguide.AutoDelta(model)
        optim = pyro.optim.Adam({"lr": 1e-2})
        svi = pyro.infer.SVI(model, guide, optim, loss=pyro.infer.Trace_ELBO())
        for i in range(2000):
            svi.step()
            if i % 200 == 0:
                print(f"MAP step {i}")
        samples = {k: torch.as_tensor(v).unsqueeze(0) for k,v in guide.median().items()
                   if k in ["log_kref","n","Q_kJmol","sigma"]}

    out = {}
    for k in ["log_kref","n","Q_kJmol","sigma"]:
        v = samples[k]
        out[k] = v.detach().cpu().reshape(-1).numpy()
    pd.DataFrame(out).to_csv("reports/tables/bayes_params_kref.csv", index=False)
    print("Saved: reports/tables/bayes_params_kref.csv")
    print(f"Bayes method={method}, solver={solver}, points={len(t)}, T_ref_C={T_ref_C}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--data", required=True)
    args = ap.parse_args()
    run_bayes(args.config, args.data)
