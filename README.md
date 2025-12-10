
# Sintering-PINN–Ti64: Physics-informed calibration of MBJ sintering with Bayesian uncertainty

This repository contains a compact, reproducible pipeline to calibrate **sintering kinetics** for Ti‑6Al‑4V from
dilatometry data, estimate **Bayesian uncertainty** of the kinetic parameters, and **plan thermal schedules**
with Pareto trade-offs (final density ↑ / linear shrinkage ↓ / total time ↓).

The code is CPU-friendly and uses a minimal Arrhenius ODE model plus a robust extraction of the thermal baseline
from cooling data.

---

## Highlights

- **Physics:** Arrhenius rate law, effective stage exponent `n`, isotropic linear shrinkage  
  \\( \dot \rho = k(T) (1-\rho)^n, \quad
     k(T) = k_{ref}\exp\{-Q/R(1/T-1/T_{ref})\} \\).

- **Data-efficient:** one heating trajectory \\(T(t),\rho(t)\\) + a **cooling** curve \\((\Delta L/L_0)(T)\\) are enough.

- **Uncertainty-aware:** Bayesian (SVI/MAP) estimation of \\( \{ \log k_{ref}, n, Q, \sigma \} \\), posterior bands for
  \\(\rho(t)\\), shrinkage \\(s(t)\\), and the **total dilatometry** curve \\(\Delta L/L_0^{total}(t)\\).

- **Process planning:** grid-scan of schedules (\\(T_{max}\\), heating rate, hold) with Pareto front selection.

---

## Repository layout

```
configs/
  model.yaml                # main configuration (physics, priors, training, bayes)

data/
  raw/                      # digitized CSVs + README_data_sources.txt (+ optional templates)
  interim/                  # merged/cleaned intermediate tables (ignored by git)
  processed/                # MSC & strict time tables (ignored by git)

reports/
  figures/                  # generated plots (ignored by git)
  tables/                   # generated CSVs (ignored by git)

scripts/                    # single-purpose CLI utilities
  merge_digitized_wpd.py            # merge TimeRelativeDensity + TimeTemperature -> rho_curves.csv
  compute_msc.py                    # build MSC variable; Q sweep support
  fix_strict_time.py                # enforce strictly increasing t (float32-safe)
  check_plot.py                     # quick sanity plot for merged data
  alpha_from_cooling_fit.py         # robust baseline ΔL/L0(T) from cooling (monotone + smooth + α(T))
  posterior_predictive_kref_plus_shrink.py  # posterior predictive for ρ(t) + shrinkage bands
  compose_total_displacement.py     # ΔL/L0_total(t) = thermal(T(t)) - shrink(t)
  scan_pareto_schedule.py           # grid scan over Tmax/rate/hold with posterior uncertainty
  pareto_select.py                  # non-dominated set and top-K candidates
  plot_pareto.py                    # labeled scatter for Pareto results
  diagnose_k_profile.py             # optional diagnostic of k(T) and ρ(t)

src/
  physics/sovs_core.py              # core physics helpers
  models/pinn_strict.py             # optional PINN fit of the trajectory
  inference/bayes_params_fast_kref.py  # SVI/MAP inference for {log kref, n, Q, sigma}

requirements.txt
environment.yml
README.md
```

> **Note on cleaning up**: older prototypes (`*_v2.py`, `*_v3_1.py`, `posterior_predictive_v2.py`, legacy inference variants)
> were removed to keep the repo focused and predictable. See the _Migration_ section below if you still need them.

---

## Installation (CPU)

```powershell
# Windows PowerShell
python -m venv .venv
.venv\Scripts\activate
pip install --upgrade pip

# Install PyTorch CPU (if needed)
pip install torch --index-url https://download.pytorch.org/whl/cpu

# Dependencies
pip install -r requirements.txt
```

> If you prefer Conda/Mamba, use `environment.yml` instead of `requirements.txt`.

---

## Quick start (end‑to‑end)

**1) Put raw digitized CSVs in `data/raw/`**  
Files expected (semicolon as separator `;`, comma as decimal `,`):
- `TimeRelativeDensity.csv`  — two columns: time (min or s) ; relative density
- `TimeTemperature.csv`      — two columns: time (min or s) ; temperature (°C)
- `TemperatureRelativeDisplacement.csv` — two columns: temperature (°C) ; ΔL/L0 (cooling)

**2) Merge and normalize units**
```powershell
python scripts\merge_digitized_wpd.py `
  --rho_csv data\raw\TimeRelativeDensity.csv `
  --temp_csv data\raw\TimeTemperature.csv `
  --rho_x_unit min --temp_x_unit min `
  --rho_y_unit auto --T_unit C `
  --sep ";" --decimal "," `
  --sample_id Ti64_SER1 --material "Ti-6Al-4V" `
  --process_route MBJ_sintering --atmosphere Ar --pressure 0.0 `
  --out data\interim\rho_curves.csv
```

**3) Build MSC and strict time table**
```powershell
python scripts\compute_msc.py --in data\interim\rho_curves.csv --out data\processed\msc_collapsed_Q170.csv --Q_kJmol 170
python scripts\fix_strict_time.py --in data\processed\msc_collapsed_Q170.csv --out data\processed\msc_collapsed_Q170_strict.csv --eps_min 0.05
```

**4) Bayesian inference (SVI/MAP, kref‑parametrization)**
```powershell
python -m src.inference.bayes_params_fast_kref --config configs\model.yaml --data data\processed\msc_collapsed_Q170_strict.csv
# Produces: reports\tables\bayes_params_kref.csv
```

**5) Posterior predictive: ρ(t) + shrinkage bands**
```powershell
python scripts\posterior_predictive_kref_plus_shrink.py `
  --data data\processed\msc_collapsed_Q170_strict.csv `
  --post reports\tables\bayes_params_kref.csv `
  --rho0 0.60 --T_ref_C 1300 `
  --save_fig_rho reports\figures\posterior_band_rho.png `
  --save_fig_shrink reports\figures\posterior_band_shrink.png
```

**6) Thermal baseline from cooling (ΔL/L0(T))**
```powershell
python scripts\alpha_from_cooling_fit.py `
  --cool_csv data\raw\TemperatureRelativeDisplacement.csv `
  --header none --sep ";" --decimal "," `
  --round_T_decimals 2 --mad_k 8 --smooth_win_frac 0.03 --min_dT 0.5 `
  --out_dir reports\tables --save_fig reports\figures\alpha_baseline.png
```

**7) Compose total dilatometry ΔL/L0(t)**
```powershell
python scripts\compose_total_displacement.py `
  --data data\processed\msc_collapsed_Q170_strict.csv `
  --rho_band reports\tables\posterior_band_rho.csv `
  --alpha_csv reports\tables\alpha_baseline.csv `
  --rho0 0.60 `
  --out_csv reports\tables\total_displacement_band.csv `
  --save_fig reports\figures\total_displacement_band.png
```

**8) Process planning: grid‑scan + Pareto**
```powershell
python scripts\scan_pareto_schedule.py ^
  --post reports\tables\bayes_params_kref.csv ^
  --rho0 0.60 ^
  --Tmax_from 1275 --Tmax_to 1375 --Tmax_step 25 ^
  --rate_list "5,10,15" ^
  --hold_list "15,30,60,90,120" ^
  --dt_sec 2 --n_draws 120 --target_rho 0.94 --T_ref_C 1300 ^
  --out_csv reports\tables\pareto_scan.csv ^
  --save_fig reports\figures\pareto_scan.png

python scripts\pareto_select.py ^
  --in_csv reports\tables\pareto_scan.csv ^
  --min_rho 0.94 --max_Tmax 1350 --max_hold 60 --max_rate 15 ^
  --top_k 10 ^
  --out_front reports\tables\pareto_front.csv ^
  --out_top reports\tables\pareto_top10.csv
```

---

## Troubleshooting

- **`AssertionError: t must be strictly increasing`** — прогоните `fix_strict_time.py` с `--eps_min 0.05…0.2`.
- **`underflow in dt 0.0` (dopri5)** — используйте RK4/Эйлер или предварительно выровняйте шаг по времени (см. выше).
- **Странные α(T)** — убедитесь, что скрипт `alpha_from_cooling_fit.py` запускается с `--min_dT >= 0.5` и корректным `--decimal ","`.
- **UTF‑8 в YAML** (Windows): сохраните `configs/model.yaml` в UTF‑8 без BOM (иначе возможен `UnicodeDecodeError: cp1251`).

---

## Migration / what was removed

To keep the repository focused, the following historical prototypes were removed:
- `alpha_from_cooling_fit_v2.py`, `alpha_from_cooling_fit_v3_1.py` (superseded by `alpha_from_cooling_fit.py`);
- `merge_digitized_wpd.py` (old) in favor of `merge_digitized_wpd.py` (current v2 logic);
- `posterior_predictive_v2.py` (superseded by `posterior_predictive_kref_plus_shrink.py`);
- legacy inference runners under `src/inference/*_fast*.py`, `*_rk4.py`, `*_safe.py`, `mobo_botorch.py`.
If you still need any of these, place them in `experiments/_legacy/` outside of the main pipeline.

---

## Contributing / License

If this is a course project, keep the repo **public read‑only** and add your advisor as a collaborator.  
Choose a license (MIT/BSD‑3/Apache‑2) as appropriate for your case.

---

## Citation (optional)
> Author(s), *Physics‑informed calibration of sintering kinetics for MBJ Ti‑6Al‑4V with Bayesian uncertainty*, 2025.
