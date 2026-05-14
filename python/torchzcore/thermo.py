import torch
from torch import Tensor

from .vertical import (
    bottom_pressure_integral,
    center_pressure_integral,
    masked_bottom_pressure_integral,
    masked_center_pressure_integral,
)


def density_anomaly(T: Tensor, S: Tensor, alpha: Tensor, beta: Tensor, rho0: float, t_ref: float, s_ref: float) -> Tensor:
    """Linear equation-of-state density anomaly."""

    return rho0 * (-alpha * (T - t_ref) + beta * (S - s_ref))


def hydrostatic_pressure_accel(
    T: Tensor,
    S: Tensor,
    h: Tensor,
    alpha: Tensor,
    beta: Tensor,
    gravity: float,
    rho0: float,
    t_ref: float,
    s_ref: float,
) -> Tensor:
    """Layer-bottom hydrostatic pressure acceleration from linear EOS anomaly."""

    rho_anomaly = density_anomaly(T, S, alpha, beta, rho0, t_ref, s_ref)
    pressure = gravity * bottom_pressure_integral(rho_anomaly, h)
    return pressure / rho0


def hydrostatic_center_pressure_accel(
    T: Tensor,
    S: Tensor,
    h: Tensor,
    alpha: Tensor,
    beta: Tensor,
    gravity: float,
    rho0: float,
    t_ref: float,
    s_ref: float,
) -> Tensor:
    """Layer-center hydrostatic pressure acceleration from linear EOS anomaly."""

    rho_anomaly = density_anomaly(T, S, alpha, beta, rho0, t_ref, s_ref)
    pressure = gravity * center_pressure_integral(rho_anomaly, h)
    return pressure / rho0


def masked_hydrostatic_pressure_accel(
    T: Tensor,
    S: Tensor,
    h: Tensor,
    wet_mask: Tensor,
    alpha: Tensor,
    beta: Tensor,
    gravity: float,
    rho0: float,
    t_ref: float,
    s_ref: float,
) -> Tensor:
    """Layer-bottom hydrostatic pressure acceleration over wet cells."""

    rho_anomaly = density_anomaly(T * wet_mask, S * wet_mask, alpha, beta, rho0, t_ref, s_ref) * wet_mask
    pressure = gravity * masked_bottom_pressure_integral(rho_anomaly, h, wet_mask)
    return pressure / rho0


def masked_hydrostatic_center_pressure_accel(
    T: Tensor,
    S: Tensor,
    h: Tensor,
    wet_mask: Tensor,
    alpha: Tensor,
    beta: Tensor,
    gravity: float,
    rho0: float,
    t_ref: float,
    s_ref: float,
) -> Tensor:
    """Layer-center hydrostatic pressure acceleration over wet cells."""

    rho_anomaly = density_anomaly(T * wet_mask, S * wet_mask, alpha, beta, rho0, t_ref, s_ref) * wet_mask
    pressure = gravity * masked_center_pressure_integral(rho_anomaly, h, wet_mask)
    return pressure / rho0
