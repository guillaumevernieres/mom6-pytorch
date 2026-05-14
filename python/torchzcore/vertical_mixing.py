from __future__ import annotations

from typing import NamedTuple

import torch
from torch import Tensor

from .autodiff import CGridOceanParams, CGridOceanState
from .cgrid_core import CGridForcing, CGridVerticalMixing
from .vertical import interface_depth
from .vertical_diagnostics import (
    interface_buoyancy_frequency,
    interface_velocity_shear,
    mixed_layer_depth_from_threshold,
)


class KppLikeConfig(NamedTuple):
    """Configuration for the compact differentiable KPP-like mixing closure."""

    K_background: float = 5.0e-5
    K_surface: float = 5.0e-3
    ri_critical: float = 0.25
    transition_thickness: float = 10.0
    n2_threshold: float = 1.0e-5
    momentum_multiplier: float = 1.0
    tracer_multiplier: float = 1.0
    shear_epsilon: float = 1.0e-12
    buoyancy_flux_scale: float = 1.0e5
    wind_mixing_scale: float = 0.2
    rho0: float = 1025.0


def _state_wet_mask(h: Tensor, wet_mask: Tensor | None) -> Tensor:
    if wet_mask is None:
        return torch.ones_like(h)
    return wet_mask.to(dtype=h.dtype, device=h.device)


def _v_interface_to_face(k_cell: Tensor, wet: Tensor) -> Tensor:
    wet_interface = torch.cat((torch.zeros_like(wet[0:1]), wet[0:-1] * wet[1:], torch.zeros_like(wet[0:1])), dim=0)
    ny = k_cell.size(-2)
    if ny == 1:
        inner = torch.empty_like(k_cell[..., 0:0, :])
    else:
        inner = 0.5 * (k_cell[..., 0 : ny - 1, :] + k_cell[..., 1:ny, :])
    zero = torch.zeros_like(k_cell[..., 0:1, :])
    k_v = torch.cat((zero, inner, zero), dim=-2)

    if ny == 1:
        wet_inner = torch.empty_like(wet_interface[..., 0:0, :])
    else:
        wet_inner = wet_interface[..., 0 : ny - 1, :] * wet_interface[..., 1:ny, :]
    wet_zero = torch.zeros_like(wet_interface[..., 0:1, :])
    wet_v = torch.cat((wet_zero, wet_inner, wet_zero), dim=-2)
    return k_v * wet_v


def _surface_v_to_cell(field: Tensor, ny: int) -> Tensor:
    if field.size(-2) == ny:
        return field
    return 0.5 * (field[0:-1, :] + field[1:, :])


def surface_buoyancy_flux(
    T: Tensor,
    S: Tensor,
    heat_flux: Tensor,
    salt_flux: Tensor,
    alpha: Tensor,
    beta: Tensor,
    gravity: Tensor,
    h_eps: float,
) -> Tensor:
    """Return a compact surface buoyancy-flux proxy from tracer surface fluxes."""

    top_h_shape = T.shape[-2:]
    heat = heat_flux.to(dtype=T.dtype, device=T.device)
    salt = salt_flux.to(dtype=T.dtype, device=T.device)
    if heat.shape != top_h_shape:
        heat = heat[0, ...]
    if salt.shape != top_h_shape:
        salt = salt[0, ...]
    return gravity.to(dtype=T.dtype, device=T.device) * (
        alpha.to(dtype=T.dtype, device=T.device) * heat - beta.to(dtype=T.dtype, device=T.device) * salt
    )


def surface_friction_velocity(tau_x: Tensor, tau_y: Tensor, rho0: float) -> Tensor:
    """Return a differentiable friction-velocity proxy from surface wind stress."""

    ny = tau_x.size(-2)
    tau_y_cell = _surface_v_to_cell(tau_y.to(dtype=tau_x.dtype, device=tau_x.device), ny)
    tau_mag = torch.sqrt(tau_x.square() + tau_y_cell.square())
    return torch.sqrt(tau_mag / rho0)


def kpp_like_vertical_mixing(
    state: CGridOceanState,
    params: CGridOceanParams,
    forcing: CGridForcing | None,
    wet_mask: Tensor | None,
    periodic_x: bool,
    t_ref: float,
    s_ref: float,
    h_eps: float,
    config: KppLikeConfig | None = None,
) -> CGridVerticalMixing:
    """Return a compact differentiable KPP-like prescribed vertical mixing tuple."""

    cfg = KppLikeConfig() if config is None else config
    u_face, v_face, h, T, S, _ = state
    _, _, _, _, alpha, beta, gravity = params
    wet = _state_wet_mask(h, wet_mask)
    dtype = h.dtype
    device = h.device
    zero = torch.zeros((), dtype=dtype, device=device)

    N2 = interface_buoyancy_frequency(T, S, h, wet, alpha, beta, gravity, t_ref, s_ref, h_eps)
    shear2 = interface_velocity_shear(u_face, v_face, h, wet, periodic_x, h_eps)
    mld = mixed_layer_depth_from_threshold(N2, h, wet, torch.tensor(cfg.n2_threshold, dtype=dtype, device=device))
    z_interface = interface_depth(h)

    transition = torch.tensor(cfg.transition_thickness, dtype=dtype, device=device)
    background = torch.tensor(cfg.K_background, dtype=dtype, device=device)
    surface = torch.tensor(cfg.K_surface, dtype=dtype, device=device)
    ri_critical = torch.tensor(cfg.ri_critical, dtype=dtype, device=device)
    shear_eps = torch.tensor(cfg.shear_epsilon, dtype=dtype, device=device)
    momentum_multiplier = torch.tensor(cfg.momentum_multiplier, dtype=dtype, device=device)
    tracer_multiplier = torch.tensor(cfg.tracer_multiplier, dtype=dtype, device=device)
    buoyancy_flux_scale = torch.tensor(cfg.buoyancy_flux_scale, dtype=dtype, device=device)
    wind_mixing_scale = torch.tensor(cfg.wind_mixing_scale, dtype=dtype, device=device)

    mixed_layer_weight = torch.sigmoid((mld.unsqueeze(0) - z_interface) / transition)
    stable_n2 = torch.maximum(N2, zero)
    richardson = stable_n2 / (shear2 + shear_eps)
    stability = torch.sigmoid(8.0 * (ri_critical - richardson) / ri_critical)
    wet_interface = torch.cat((torch.zeros_like(wet[0:1]), wet[0:-1] * wet[1:], torch.zeros_like(wet[0:1])), dim=0)
    forcing_boost = torch.zeros_like(mixed_layer_weight)
    forcing_damping = torch.ones_like(mixed_layer_weight)

    if forcing is not None:
        tau_x, tau_y, heat_flux, salt_flux = forcing
        bflux = surface_buoyancy_flux(T, S, heat_flux, salt_flux, alpha, beta, gravity, h_eps) * (wet[0] > 0.0).to(dtype=dtype)
        ustar = surface_friction_velocity(tau_x.to(dtype=dtype, device=device), tau_y.to(dtype=dtype, device=device), rho0=cfg.rho0)
        destabilizing = torch.relu(bflux)
        stabilizing = torch.relu(-bflux)
        surface_boost = wind_mixing_scale * ustar + buoyancy_flux_scale * destabilizing
        surface_damping = 1.0 / (1.0 + buoyancy_flux_scale * stabilizing)
        forcing_boost = surface_boost.unsqueeze(0) * mixed_layer_weight
        forcing_damping = 1.0 + (surface_damping.unsqueeze(0) - 1.0) * mixed_layer_weight

    k_cell = (background + surface * mixed_layer_weight * (stability + forcing_boost) * forcing_damping) * wet_interface
    k_momentum = k_cell * momentum_multiplier
    k_tracer = k_cell * tracer_multiplier
    K_u = k_momentum
    K_v = _v_interface_to_face(k_momentum, wet)
    K_T = k_tracer
    K_S = k_tracer

    return K_u, K_v, K_T, K_S
