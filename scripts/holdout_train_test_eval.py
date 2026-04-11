from __future__ import annotations
import argparse
from pathlib import Path

import sys

def _find_repo_root(start: Path) -> Path:
    for p in [start] + list(start.parents):
        if (p / "src").exists() and (p / "configs").exists():
            return p
    return start.parent

REPO_ROOT = _find_repo_root(Path(__file__).resolve())
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import pandas as pd
import yaml

from src.inference.bayes_params_fast_kref import run_bayes


R = 8.3145


def main(config_fp, data_fp, train_id, test_id, out_dir,
         bayes_method="svi", bayes_solver="euler", step_size_sec=None):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(config_fp, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    rho0 = float(cfg["physics"]["rho0"])
    T_ref_C = float(cfg.get("bayes", {}).get("T_ref_C", 1300.0))
    if step_size_sec is None:
        step_size_sec = float(cfg.get("training", {}).get("rk4_step_size_sec", 5.0))

    bayes_fp = out_dir / f"bayes_train_{train_id}.csv"
    det_fp = out_dir / f"deterministic_train_{train_id}.csv"
    cmp_fp = out_dir / f"holdout_{train_id}_to_{test_id}_comparison.csv"

    run_bayes(
        config_fp,
        data_fp,
        sample_ids=train_id,
        method_override=bayes_method,
        solver_override=bayes_solver,
        step_size_override=step_size_sec,
        out_csv=str(bayes_fp),
    )

    # Deterministic fit
    from scripts.fit_deterministic_kref import main as fit_det_main
    fit_det_main(
        data_fp,
        rho0,
        T_ref_C,
        str(det_fp),
        sample_id=train_id,
    )

    from scripts.compare_bayes_vs_deterministic import main as compare_main
    compare_main(
        data_fp,
        str(bayes_fp),
        str(det_fp),
        rho0,
        T_ref_C,
        str(cmp_fp),
        n_draws_max=600,
        sample_id=test_id,
    )

    print(f"Saved: {cmp_fp}")
    print(pd.read_csv(cmp_fp).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--train_id", required=True)
    ap.add_argument("--test_id", required=True)
    ap.add_argument("--out_dir", default="reports/holdout")
    ap.add_argument("--bayes_method", default="svi", choices=["svi", "map", "nuts"])
    ap.add_argument("--bayes_solver", default="euler", choices=["euler", "rk4"])
    ap.add_argument("--step_size_sec", type=float, default=None)
    args = ap.parse_args()
    main(
        args.config,
        args.data,
        args.train_id,
        args.test_id,
        args.out_dir,
        bayes_method=args.bayes_method,
        bayes_solver=args.bayes_solver,
        step_size_sec=args.step_size_sec,
    )
