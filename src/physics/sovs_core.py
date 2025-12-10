
from __future__ import annotations
import torch

def arrhenius_factor(T_K: torch.Tensor, Q_Jmol: float, R: float = 8.3145) -> torch.Tensor:
    return torch.exp(-Q_Jmol / (R * T_K))

def theta_integral(t_s: torch.Tensor, T_K: torch.Tensor, Q_Jmol: float, use_1_over_T: bool = True) -> torch.Tensor:
    fT = arrhenius_factor(T_K, Q_Jmol)
    if use_1_over_T:
        fT = fT / T_K
    dt = torch.diff(t_s, prepend=t_s[:1])
    return torch.cumsum(fT * dt, dim=0)

def interp1_scalar(tq: torch.Tensor, t: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    idx = torch.searchsorted(t, tq).clamp(1, t.numel()-1)
    t0 = t[idx-1]; t1 = t[idx]
    y0 = y[idx-1]; y1 = y[idx]
    w = (tq - t0) / (t1 - t0 + 1e-9)
    return y0 + w * (y1 - y0)

def drho_dt_simple(rho: torch.Tensor, T_K: torch.Tensor, Q_Jmol: float, logA0: torch.Tensor, n: torch.Tensor, R: float=8.3145):
    return torch.exp(logA0) * torch.exp(-Q_Jmol/(R*T_K)) * torch.clamp(1.0 - rho, 0.0, 1.0)**n
