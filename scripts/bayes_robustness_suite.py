from __future__ import annotations
import argparse
import copy
from pathlib import Path
import tempfile
import sys

def _find_repo_root(start: Path) -> Path:
    for p in [start] + list(start.parents):
        if (p / "src").exists() and (p / "configs").exists():
            return p
    return start.parent

REPO_ROOT = _find_repo_root(Path(__file__).resolve())
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from src.inference.bayes_params_fast_kref import run_bayes

R = 8.3145


def euler_simulate_kref(t, T, rho0, log_kref, n, Q_kJ, T_ref_C):
    t = np.asarray(t, float)
    T = np.asarray(T, float) + 273.15
    rho = np.empty_like(t, float)
    rho[0] = float(rho0)
    Tref = float(T_ref_C) + 273.15
    Q = float(Q_kJ) * 1000.0
    n = float(n)
    logA0 = float(log_kref) + Q / (R * Tref)
    for i in range(len(t) - 1):
        dt = float(t[i + 1] - t[i])
        dr = np.exp(logA0) * np.exp(-Q / (R * T[i])) * max(0.0, 1.0 - rho[i]) ** n
        rho[i + 1] = min(0.999, max(0.0, rho[i] + dr * dt))
    return rho


def rk4_simulate_kref(t, T, rho0, log_kref, n, Q_kJ, T_ref_C, step_size_sec=10.0):
    t = np.asarray(t, float)
    T = np.asarray(T, float) + 273.15
    rho = np.empty_like(t, float)
    rho[0] = float(rho0)
    Tref = float(T_ref_C) + 273.15
    Q = float(Q_kJ) * 1000.0
    n = float(n)
    logA0 = float(log_kref) + Q / (R * Tref)

    def f(tt, rr):
        idx = np.searchsorted(t, np.clip(tt, t[0], t[-1]), side="right") - 1
        idx = int(np.clip(idx, 0, len(t) - 1))
        Tk = T[idx]
        return np.exp(logA0) * np.exp(-Q / (R * Tk)) * max(0.0, 1.0 - rr) ** n

    for k in range(len(t) - 1):
        ti, tf = t[k], t[k + 1]
        r = rho[k]
        tt = ti
        while tt < tf:
            h = min(float(step_size_sec), float(tf - tt))
            k1 = f(tt, r)
            k2 = f(tt + 0.5 * h, r + 0.5 * h * k1)
            k3 = f(tt + 0.5 * h, r + 0.5 * h * k2)
            k4 = f(tt + h, r + h * k3)
            r = r + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
            r = min(0.999, max(0.0, r))
            tt = tt + h
        rho[k + 1] = r
    return rho


def simulate(t, T, rho0, log_kref, n, Q_kJ, T_ref_C, solver="euler", step_size_sec=10.0):
    if str(solver).lower() == "rk4":
        return rk4_simulate_kref(t, T, rho0, log_kref, n, Q_kJ, T_ref_C, step_size_sec=step_size_sec)
    return euler_simulate_kref(t, T, rho0, log_kref, n, Q_kJ, T_ref_C)


def load_sample(data_fp, sample_id="first"):
    df = pd.read_csv(data_fp).sort_values(["sample_id", "t_sec"])
    groups = list(df.groupby("sample_id"))
    if not groups:
        raise SystemExit(f"[ERROR] empty data file: {data_fp}")
    if sample_id == "first":
        sid, g = groups[0]
    else:
        found = [(sid, g) for sid, g in groups if sid == sample_id]
        if not found:
            raise SystemExit(f"[ERROR] sample_id={sample_id} not found; available={[sid for sid, _ in groups]}")
        sid, g = found[0]
    return sid, g["t_sec"].to_numpy(), g["T_C"].to_numpy(), g["rho_rel"].to_numpy()


def interval_coverage(samples, y, levels=(0.5, 0.8, 0.9, 0.95)):
    rows = []
    for lvl in levels:
        alpha = 1.0 - float(lvl)
        lo = np.quantile(samples, alpha / 2.0, axis=0)
        hi = np.quantile(samples, 1.0 - alpha / 2.0, axis=0)
        rows.append((lvl, float(np.mean((y >= lo) & (y <= hi))), float(np.mean(hi - lo))))
    return rows


def summarize_run(label, post_fp, t, T, y, rho0, T_ref_C, solver, step_size_sec, max_draws=300, seed=42):
    post = pd.read_csv(post_fp).dropna().copy()
    if len(post) > max_draws:
        post = post.sample(max_draws, random_state=seed)
    rho_draws, sigmas = [], []
    for _, r in post.iterrows():
        rho = simulate(t, T, rho0, r.log_kref, r.n, r.Q_kJmol, T_ref_C, solver=solver, step_size_sec=step_size_sec)
        rho_draws.append(rho)
        sigmas.append(float(r.sigma))

    RHO = np.vstack(rho_draws)
    SIG = np.asarray(sigmas, float)
    rng = np.random.default_rng(seed)
    YOBS = RHO + rng.normal(0.0, SIG[:, None], size=RHO.shape)

    lat50 = np.median(RHO, axis=0)
    obs50 = np.median(YOBS, axis=0)
    cov = interval_coverage(YOBS, y)
    cov_dict = {f"cov_{int(100*lvl)}": emp for lvl, emp, _ in cov}
    width_dict = {f"width_{int(100*lvl)}": wid for lvl, _, wid in cov}
    params = post[["log_kref", "n", "Q_kJmol", "sigma"]]
    row = {
        "label": label,
        "solver": solver,
        "n_draws": int(len(post)),
        "rmse_latent_p50": float(np.sqrt(np.mean((lat50 - y) ** 2))),
        "rmse_obs_p50": float(np.sqrt(np.mean((obs50 - y) ** 2))),
        "mae_latent_p50": float(np.mean(np.abs(lat50 - y))),
        "sigma_mean": float(SIG.mean()),
        "sigma_sd": float(SIG.std(ddof=1)) if len(SIG) > 1 else 0.0,
        "log_kref_p05": float(np.percentile(params["log_kref"], 5)),
        "log_kref_p50": float(np.percentile(params["log_kref"], 50)),
        "log_kref_p95": float(np.percentile(params["log_kref"], 95)),
        "n_p05": float(np.percentile(params["n"], 5)),
        "n_p50": float(np.percentile(params["n"], 50)),
        "n_p95": float(np.percentile(params["n"], 95)),
        "Q_p05": float(np.percentile(params["Q_kJmol"], 5)),
        "Q_p50": float(np.percentile(params["Q_kJmol"], 50)),
        "Q_p95": float(np.percentile(params["Q_kJmol"], 95)),
        "sigma_p05": float(np.percentile(params["sigma"], 5)),
        "sigma_p50": float(np.percentile(params["sigma"], 50)),
        "sigma_p95": float(np.percentile(params["sigma"], 95)),
    }
    row.update(cov_dict)
    row.update(width_dict)
    return row


def plot_param_intervals(summary_df, fig_fp):
    params = [
        ("log_kref", "log_kref"),
        ("n", "n"),
        ("Q", "Q_kJmol"),
        ("sigma", "sigma"),
    ]
    fig, axes = plt.subplots(len(params), 1, figsize=(8, 10), sharex=True)
    labels = summary_df["label"].tolist()
    y = np.arange(len(labels))
    for ax, (base, title) in zip(axes, params):
        lo = summary_df[f"{base}_p05"]
        md = summary_df[f"{base}_p50"]
        hi = summary_df[f"{base}_p95"]
        ax.hlines(y, lo, hi, lw=2)
        ax.plot(md, y, "o")
        ax.set_yticks(y)
        ax.set_yticklabels(labels)
        ax.set_title(title)
        ax.grid(True, axis="x", alpha=0.3)
    fig.tight_layout()
    Path(fig_fp).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_fp, dpi=180)
    plt.close(fig)


def plot_metric_bars(summary_df, fig_fp):
    labels = summary_df["label"].tolist()
    x = np.arange(len(labels))
    width = 0.35
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(x - width/2, summary_df["rmse_latent_p50"], width=width, label="RMSE latent p50")
    ax.bar(x + width/2, summary_df["cov_90"], width=width, label="coverage 90%")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.legend()
    ax.set_title("Robustness summary")
    fig.tight_layout()
    Path(fig_fp).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_fp, dpi=180)
    plt.close(fig)


def make_config(base_cfg, updates):
    cfg = copy.deepcopy(base_cfg)
    cfg.setdefault("bayes", {})
    cfg.setdefault("training", {})
    for key, value in updates.items():
        parts = key.split(".")
        obj = cfg
        for p in parts[:-1]:
            obj = obj.setdefault(p, {})
        obj[parts[-1]] = value
    return cfg


def scenario_definitions(include_rk4=False, run_nuts=False, nuts_num_samples=150, nuts_warmup=150):
    scens = [
        {"label": "svi_euler", "method": "svi", "solver": "euler", "cfg_updates": {}},
        {"label": "map_euler", "method": "map", "solver": "euler", "cfg_updates": {}},
    ]
    if include_rk4:
        scens.append({"label": "svi_rk4", "method": "svi", "solver": "rk4", "cfg_updates": {"bayes.solver": "rk4"}})
    if run_nuts:
        scens.append({
            "label": "nuts_euler",
            "method": "nuts",
            "solver": "euler",
            "cfg_updates": {
                "bayes.num_samples": int(nuts_num_samples),
                "bayes.warmup_steps": int(nuts_warmup),
                "bayes.target_accept_prob": 0.85,
                "bayes.max_tree_depth": 8,
            },
        })
    return scens


def main(config_fp, data_fp, out_dir, sample_id="first", include_rk4=False, run_nuts=False,
         nuts_num_samples=150, nuts_warmup=150, max_draws_eval=300,
         max_points=80, svi_steps=800, map_steps=800, svi_draws=400, rk4_step_size_sec=10.0):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    post_dir = out_dir / "posteriors"
    post_dir.mkdir(parents=True, exist_ok=True)

    with open(config_fp, "r", encoding="utf-8") as f:
        base_cfg = yaml.safe_load(f)
    rho0 = float(base_cfg["physics"]["rho0"])
    T_ref_C = float(base_cfg.get("bayes", {}).get("T_ref_C", 1300.0))

    sid, t, T, y = load_sample(data_fp, sample_id=sample_id)

    rows = []
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        for scen in scenario_definitions(include_rk4=include_rk4, run_nuts=run_nuts,
                                         nuts_num_samples=nuts_num_samples, nuts_warmup=nuts_warmup):
            cfg_updates = {
                "bayes.max_points": int(max_points),
                "bayes.svi_num_steps": int(svi_steps),
                "bayes.svi_num_draws": int(svi_draws),
                "bayes.map_num_steps": int(map_steps),
                "training.rk4_step_size_sec": float(rk4_step_size_sec),
            }
            cfg_updates.update(scen["cfg_updates"])
            cfg = make_config(base_cfg, cfg_updates)
            cfg_fp = td / f"cfg_{scen['label']}.yaml"
            out_post = post_dir / f"{scen['label']}.csv"
            with open(cfg_fp, "w", encoding="utf-8") as f:
                yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)
            print(f"[RUN] {scen['label']}  max_points={max_points}  svi_steps={svi_steps}  map_steps={map_steps}")
            run_bayes(
                str(cfg_fp),
                data_fp,
                sample_ids=sample_id,
                method_override=scen["method"],
                solver_override=scen["solver"],
                step_size_override=float(rk4_step_size_sec),
                out_csv=str(out_post),
            )
            row = summarize_run(
                scen["label"], out_post, t, T, y, rho0, T_ref_C,
                solver=scen["solver"], step_size_sec=float(rk4_step_size_sec),
                max_draws=max_draws_eval,
            )
            rows.append(row)

    summary = pd.DataFrame(rows).sort_values("rmse_latent_p50")
    summary.to_csv(out_dir / "robustness_summary.csv", index=False)
    plot_param_intervals(summary, out_dir / "robustness_params.png")
    plot_metric_bars(summary, out_dir / "robustness_metrics.png")
    print(f"Saved: {out_dir / 'robustness_summary.csv'}")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out_dir", default="reports/robustness")
    ap.add_argument("--sample_id", default="first")
    ap.add_argument("--include_rk4", action="store_true")
    ap.add_argument("--run_nuts", action="store_true")
    ap.add_argument("--nuts_num_samples", type=int, default=150)
    ap.add_argument("--nuts_warmup", type=int, default=150)
    ap.add_argument("--max_draws_eval", type=int, default=300)
    ap.add_argument("--max_points", type=int, default=80)
    ap.add_argument("--svi_steps", type=int, default=800)
    ap.add_argument("--map_steps", type=int, default=800)
    ap.add_argument("--svi_draws", type=int, default=400)
    ap.add_argument("--rk4_step_size_sec", type=float, default=10.0)
    args = ap.parse_args()
    main(
        args.config,
        args.data,
        args.out_dir,
        sample_id=args.sample_id,
        include_rk4=args.include_rk4,
        run_nuts=args.run_nuts,
        nuts_num_samples=args.nuts_num_samples,
        nuts_warmup=args.nuts_warmup,
        max_draws_eval=args.max_draws_eval,
        max_points=args.max_points,
        svi_steps=args.svi_steps,
        map_steps=args.map_steps,
        svi_draws=args.svi_draws,
        rk4_step_size_sec=args.rk4_step_size_sec,
    )
