
import argparse, yaml, pandas as pd, torch, pyro, pyro.distributions as dist
from torchdiffeq import odeint
from src.physics.sovs_core import interp1_scalar, drho_dt_simple

def run_bayes(config_path, data_path):
    cfg = yaml.safe_load(open(config_path))
    df = pd.read_csv(data_path).sort_values(["sample_id","t_sec"])
    sid, g = list(df.groupby("sample_id"))[0]
    t = torch.tensor(g["t_sec"].values, dtype=torch.float32)
    T = torch.tensor(g["T_C"].values + 273.15, dtype=torch.float32)
    y = torch.tensor(g["rho_rel"].values, dtype=torch.float32)
    rho0 = torch.tensor([float(cfg["physics"]["rho0"])], dtype=torch.float32)
    R = float(cfg["physics"]["R"])
    ode_solver = str(cfg["training"].get("ode_solver", "dopri5"))

    def simulate(logA0, n, Q_kJmol, sigma):
        def f(ti, ri):
            Tk = interp1_scalar(ti, t, T)
            return drho_dt_simple(ri, Tk, Q_kJmol*1e3, logA0, n, R)
        rho_traj = odeint(f, rho0, t, method=ode_solver).squeeze(-1)
        return rho_traj

    def model():
        logA0 = pyro.sample("logA0", dist.Normal(-3.0, 3.0))
        n     = pyro.sample("n", dist.Normal(2.0, 0.5))
        Q_kJ  = pyro.sample("Q_kJmol", dist.Normal(cfg["params_priors"]["Q_kJmol"], 20.0))
        sigma = pyro.sample("sigma", dist.LogNormal(-3.0, 0.5))
        rho_pred = simulate(logA0, n, Q_kJ, sigma)
        with pyro.plate("data", len(t)):
            pyro.sample("obs", dist.Normal(rho_pred, sigma), obs=y)

    nuts = pyro.infer.NUTS(model)
    mcmc = pyro.infer.MCMC(nuts, num_samples=200, warmup_steps=200)
    mcmc.run()
    samples = mcmc.get_samples()
    pd.DataFrame({k: v.detach().numpy().ravel() for k,v in samples.items()}).to_csv("reports/tables/bayes_params.csv", index=False)
    print("Saved: reports/tables/bayes_params.csv")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--data", required=True)
    args = ap.parse_args()
    run_bayes(args.config, args.data)
