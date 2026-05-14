from __future__ import annotations

import torch
from torch import Tensor

from .cgrid import cgrid_u_face_to_cell, cgrid_v_face_to_cell
from .vertical import interface_depth


def buoyancy(T: Tensor, S: Tensor, alpha: Tensor, beta: Tensor, gravity: Tensor, t_ref: float, s_ref: float) -> Tensor:
    """Linear-EOS buoyancy anomaly, positive for light water."""

    return gravity * (alpha * (T - t_ref) - beta * (S - s_ref))


def interface_buoyancy_frequency(
    T: Tensor,
    S: Tensor,
    h: Tensor,
    wet_mask: Tensor,
    alpha: Tensor,
    beta: Tensor,
    gravity: Tensor,
    t_ref: float,
    s_ref: float,
    h_eps: float,
) -> Tensor:
    """Return interface ``N2`` using positive-down depth and zero boundary values."""

    nz = T.size(0)
    if nz == 1:
        return torch.zeros((2,) + tuple(T.shape[1:]), dtype=T.dtype, device=T.device)

    wet = wet_mask.to(dtype=T.dtype, device=T.device)
    b = buoyancy(T * wet, S * wet, alpha, beta, gravity, t_ref, s_ref) * wet
    dz = 0.5 * (h[0 : nz - 1, ...] + h[1:nz, ...]) + h_eps
    wet_interface = wet[0 : nz - 1, ...] * wet[1:nz, ...]
    n2_inner = ((b[0 : nz - 1, ...] - b[1:nz, ...]) / dz) * wet_interface
    zero = torch.zeros_like(T[0:1, ...])
    return torch.cat((zero, n2_inner, zero), dim=0)


def interface_velocity_shear(
    u_face: Tensor,
    v_face: Tensor,
    h: Tensor,
    wet_mask: Tensor,
    periodic_x: bool,
    h_eps: float,
) -> Tensor:
    """Return cell-centered squared vertical shear on vertical interfaces."""

    nz = h.size(0)
    if nz == 1:
        return torch.zeros((2,) + tuple(h.shape[1:]), dtype=h.dtype, device=h.device)

    wet = wet_mask.to(dtype=h.dtype, device=h.device)
    u_cell = cgrid_u_face_to_cell(u_face, periodic_x) * wet
    v_cell = cgrid_v_face_to_cell(v_face) * wet
    dz = 0.5 * (h[0 : nz - 1, ...] + h[1:nz, ...]) + h_eps
    wet_interface = wet[0 : nz - 1, ...] * wet[1:nz, ...]
    du_dz = (u_cell[1:nz, ...] - u_cell[0 : nz - 1, ...]) / dz
    dv_dz = (v_cell[1:nz, ...] - v_cell[0 : nz - 1, ...]) / dz
    shear_inner = (du_dz.square() + dv_dz.square()) * wet_interface
    zero = torch.zeros_like(h[0:1, ...])
    return torch.cat((zero, shear_inner, zero), dim=0)


def mixed_layer_depth_from_threshold(N2: Tensor, h: Tensor, wet_mask: Tensor, threshold: Tensor) -> Tensor:
    """Return first interface depth where ``N2`` exceeds ``threshold``, or bottom depth."""

    interfaces = interface_depth(h)
    wet = wet_mask.to(dtype=h.dtype, device=h.device)
    wet_column = (wet.sum(dim=0) > 0.0).to(dtype=h.dtype, device=h.device)
    bottom = torch.sum(h * wet, dim=0)
    if h.size(0) == 1:
        return bottom * wet_column

    interior_depth = interfaces[1:-1, ...]
    interior_n2 = N2[1:-1, ...].to(dtype=h.dtype, device=h.device)
    wet_interface = wet[0:-1, ...] * wet[1:, ...]
    inf_depth = torch.full_like(interior_depth, torch.inf)
    crossing_depth = torch.where((interior_n2 > threshold.to(dtype=h.dtype, device=h.device)) & (wet_interface > 0.0), interior_depth, inf_depth)
    first_crossing = torch.min(crossing_depth, dim=0).values
    return torch.where(torch.isfinite(first_crossing), first_crossing, bottom) * wet_column
