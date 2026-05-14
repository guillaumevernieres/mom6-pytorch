from __future__ import annotations

from typing import NamedTuple, Tuple

import torch
from torch import Tensor


AtmosphericForcing = Tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]
SurfaceFluxes = Tuple[Tensor, Tensor, Tensor, Tensor]


class CoareLikeConfig(NamedTuple):
    """Compact differentiable COARE-like bulk parameterization settings.

    The resulting flux sign conventions are:

    - ``tau_x`` and ``tau_y``: positive eastward and northward stress.
    - ``heat_flux``: positive downward into the ocean (warming).
    - ``salt_flux``: positive increases salinity; precipitation therefore drives
      negative salt flux (freshening).
    """

    rho_air_ref: float = 1.225
    rho_fw: float = 1000.0
    cp_air: float = 1004.0
    lv: float = 2.5e6
    rd: float = 287.05
    sigma: float = 5.670374419e-8
    emissivity_ocean: float = 0.97
    shortwave_albedo: float = 0.06
    salinity_reference: float = 35.0
    cd0: float = 1.1e-3
    cd1: float = 7.0e-5
    ce0: float = 1.1e-3
    ce1: float = 5.0e-5
    ch0: float = 9.0e-4
    ch1: float = 5.0e-5
    c_min: float = 5.0e-4
    c_max: float = 3.0e-3
    wind_epsilon: float = 1.0e-8


def _to_tensor_like(value: float, like: Tensor) -> Tensor:
    return torch.tensor(value, dtype=like.dtype, device=like.device)


def _ensure_same_shape(reference: Tensor, field: Tensor, name: str) -> Tensor:
    out = field.to(dtype=reference.dtype, device=reference.device)
    if out.shape != reference.shape:
        raise ValueError(f"{name} must have shape {tuple(reference.shape)}")
    return out


def _saturation_specific_humidity(sst_kelvin: Tensor, p_air: Tensor) -> Tensor:
    # Tetens-like saturation vapor pressure over water.
    sst_celsius = sst_kelvin - 273.15
    exponent = 17.625 * sst_celsius / (sst_celsius + 243.04)
    e_sat = 610.94 * torch.exp(exponent)
    e_sat = torch.minimum(e_sat, 0.98 * p_air)
    return 0.622 * e_sat / (p_air - 0.378 * e_sat)


def coare_like_surface_fluxes(
    atmospheric_forcing: AtmosphericForcing,
    sst_kelvin: Tensor,
    config: CoareLikeConfig | None = None,
) -> SurfaceFluxes:
    """Return differentiable surface fluxes from atmospheric forcing fields.

    Args:
        atmospheric_forcing: ``(u10, v10, t_air, q_air, p_air, sw_down, lw_down, precip)``.
        sst_kelvin: Surface ocean temperature in Kelvin with the same shape as
            atmospheric fields.
        config: Optional coefficient and constant overrides.
    """

    cfg = CoareLikeConfig() if config is None else config
    u10, v10, t_air, q_air, p_air, sw_down, lw_down, precip = atmospheric_forcing
    sst = sst_kelvin

    v10 = _ensure_same_shape(u10, v10, "v10")
    t_air = _ensure_same_shape(u10, t_air, "t_air")
    q_air = _ensure_same_shape(u10, q_air, "q_air")
    p_air = _ensure_same_shape(u10, p_air, "p_air")
    sw_down = _ensure_same_shape(u10, sw_down, "sw_down")
    lw_down = _ensure_same_shape(u10, lw_down, "lw_down")
    precip = _ensure_same_shape(u10, precip, "precip")
    sst = _ensure_same_shape(u10, sst, "sst_kelvin")

    zero = torch.zeros_like(u10)
    wind_speed = torch.sqrt(u10.square() + v10.square() + _to_tensor_like(cfg.wind_epsilon, u10))

    cd = torch.clamp(_to_tensor_like(cfg.cd0, u10) + _to_tensor_like(cfg.cd1, u10) * wind_speed, min=cfg.c_min, max=cfg.c_max)
    ce = torch.clamp(_to_tensor_like(cfg.ce0, u10) + _to_tensor_like(cfg.ce1, u10) * wind_speed, min=cfg.c_min, max=cfg.c_max)
    ch = torch.clamp(_to_tensor_like(cfg.ch0, u10) + _to_tensor_like(cfg.ch1, u10) * wind_speed, min=cfg.c_min, max=cfg.c_max)

    # Virtual-temperature correction keeps density responsive to humidity.
    t_virtual = torch.maximum(t_air * (1.0 + 0.61 * q_air), _to_tensor_like(150.0, u10))
    rho_air = p_air / (_to_tensor_like(cfg.rd, u10) * t_virtual)
    rho_air = torch.maximum(rho_air, _to_tensor_like(0.2 * cfg.rho_air_ref, u10))

    tau_x = rho_air * cd * wind_speed * u10
    tau_y = rho_air * cd * wind_speed * v10

    q_sat = _saturation_specific_humidity(sst, p_air)
    evap_mass_flux = rho_air * ce * wind_speed * (q_sat - q_air)
    sensible = rho_air * _to_tensor_like(cfg.cp_air, u10) * ch * wind_speed * (t_air - sst)
    latent = -_to_tensor_like(cfg.lv, u10) * evap_mass_flux

    shortwave_net = (1.0 - _to_tensor_like(cfg.shortwave_albedo, u10)) * sw_down
    longwave_up = _to_tensor_like(cfg.emissivity_ocean * cfg.sigma, u10) * sst.pow(4)
    longwave_net = lw_down - longwave_up
    heat_flux = shortwave_net + longwave_net + sensible + latent

    evap = evap_mass_flux / _to_tensor_like(cfg.rho_fw, u10)
    freshwater = precip - evap
    salt_flux = -_to_tensor_like(cfg.salinity_reference, u10) * freshwater
    salt_flux = torch.where(torch.isfinite(salt_flux), salt_flux, zero)

    return tau_x, tau_y, heat_flux, salt_flux


def atmospheric_to_surface_fluxes(
    atmospheric_forcing: AtmosphericForcing,
    sst_kelvin: Tensor,
    config: CoareLikeConfig | None = None,
) -> SurfaceFluxes:
    """Alias for COARE-like atmospheric to surface flux conversion."""

    return coare_like_surface_fluxes(atmospheric_forcing, sst_kelvin, config)
