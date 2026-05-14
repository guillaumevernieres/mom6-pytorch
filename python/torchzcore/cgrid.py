from __future__ import annotations

from typing import NamedTuple, Tuple

import torch
from torch import Tensor


CGridMetrics = Tuple[Tensor, Tensor, Tensor, Tensor, Tensor]


class StructuredCGrid(NamedTuple):
    """Structured C-grid metric container."""

    area_t: Tensor
    dx_u: Tensor
    dy_u: Tensor
    dx_v: Tensor
    dy_v: Tensor
    periodic_x: bool = False


def structured_cgrid(
    area_t: Tensor,
    dx_u: Tensor,
    dy_u: Tensor,
    dx_v: Tensor,
    dy_v: Tensor,
    periodic_x: bool = False,
) -> StructuredCGrid:
    """Validate and return a structured C-grid metric container."""

    _validate_2d_metric("area_t", area_t)
    _validate_2d_metric("dx_u", dx_u)
    _validate_2d_metric("dy_u", dy_u)
    _validate_2d_metric("dx_v", dx_v, allow_zero=True)
    _validate_2d_metric("dy_v", dy_v)
    if dx_u.shape != area_t.shape:
        raise ValueError("dx_u shape must match area_t shape")
    if dy_u.shape != area_t.shape:
        raise ValueError("dy_u shape must match area_t shape")
    if dx_v.shape[-2] != area_t.shape[-2] + 1 or dx_v.shape[-1] != area_t.shape[-1]:
        raise ValueError("dx_v shape must be (ny + 1, nx)")
    if dy_v.shape != dx_v.shape:
        raise ValueError("dy_v shape must match dx_v shape")
    return StructuredCGrid(area_t, dx_u, dy_u, dx_v, dy_v, periodic_x)


def spherical_cgrid_metrics(
    longitude: Tensor,
    latitude: Tensor,
    radius: float = 6_371_000.0,
    degrees: bool = True,
) -> CGridMetrics:
    """Return cell and face metrics for a regular spherical C-grid.

    Returned tensors are ``(area_t, dx_u, dy_u, dx_v, dy_v)``. ``area_t`` has
    cell-center shape ``(ny, nx)``, zonal-velocity face metrics ``dx_u`` and
    ``dy_u`` have shape ``(ny, nx)``, and meridional-velocity face metrics
    ``dx_v`` and ``dy_v`` have shape ``(ny + 1, nx)``.
    """

    if longitude.dim() != 1:
        raise ValueError("longitude must be 1D")
    if latitude.dim() != 1:
        raise ValueError("latitude must be 1D")
    if longitude.numel() == 0:
        raise ValueError("longitude must not be empty")
    if latitude.numel() == 0:
        raise ValueError("latitude must not be empty")

    lon = longitude
    lat = latitude
    if degrees:
        scale = torch.pi / 180.0
        lon = lon * scale
        lat = lat * scale

    if lon.numel() == 1:
        dlon = torch.ones((), dtype=lon.dtype, device=lon.device)
    else:
        dlon = torch.mean(torch.abs(lon[1:] - lon[:-1]))
    if lat.numel() == 1:
        dlat = torch.pi
    else:
        dlat = torch.mean(torch.abs(lat[1:] - lat[:-1]))

    lat_south = torch.clamp(lat - 0.5 * dlat, min=-0.5 * torch.pi, max=0.5 * torch.pi)
    lat_north = torch.clamp(lat + 0.5 * dlat, min=-0.5 * torch.pi, max=0.5 * torch.pi)
    lat_faces = torch.cat((lat_south[0:1], lat_north), dim=0)

    one_lon = torch.ones_like(lon)
    cos_center = torch.clamp(torch.cos(lat), min=1.0e-6)
    cos_faces = torch.clamp(torch.cos(lat_faces), min=0.0)

    area_1d = radius * radius * dlon * (torch.sin(lat_north) - torch.sin(lat_south))
    area_t = area_1d[:, None] * one_lon[None, :]
    dx_u = (radius * cos_center * dlon)[:, None] * one_lon[None, :]
    dy_u = torch.full_like(dx_u, radius * dlat)
    dx_v = (radius * cos_faces * dlon)[:, None] * one_lon[None, :]
    dy_v = torch.full_like(dx_v, radius * dlat)
    return area_t, dx_u, dy_u, dx_v, dy_v


def regular_spherical_cgrid(
    longitude: Tensor,
    latitude: Tensor,
    radius: float = 6_371_000.0,
    degrees: bool = True,
    periodic_x: bool = False,
) -> StructuredCGrid:
    """Create a structured C-grid from regular 1D spherical longitude/latitude."""

    area_t, dx_u, dy_u, dx_v, dy_v = spherical_cgrid_metrics(longitude, latitude, radius, degrees)
    return structured_cgrid(area_t, dx_u, dy_u, dx_v, dy_v, periodic_x)


def cell_to_u(q: Tensor, wet_mask: Tensor | None = None, periodic_longitude: bool = False) -> Tensor:
    """Interpolate cell-centered values to east faces with optional wet-face masking."""

    nx = q.size(-1)
    if nx == 1:
        out = q
        wet_u = wet_mask if wet_mask is not None else None
    elif periodic_longitude:
        east = torch.roll(q, shifts=-1, dims=-1)
        out = 0.5 * (q + east)
        wet_u = wet_mask * torch.roll(wet_mask, shifts=-1, dims=-1) if wet_mask is not None else None
    else:
        inner = 0.5 * (q[..., 0 : nx - 1] + q[..., 1:nx])
        left = q[..., 0:1]
        out = torch.cat((inner, left), dim=-1)
        if wet_mask is None:
            wet_u = None
        else:
            inner_wet = wet_mask[..., 0 : nx - 1] * wet_mask[..., 1:nx]
            zero = torch.zeros_like(wet_mask[..., 0:1])
            wet_u = torch.cat((inner_wet, zero), dim=-1)
    return out if wet_u is None else out * wet_u


def cell_to_v(q: Tensor, wet_mask: Tensor | None = None) -> Tensor:
    """Interpolate cell-centered values to meridional faces with closed polar edges."""

    ny = q.size(-2)
    if ny == 1:
        inner = torch.empty_like(q[..., 0:0, :])
    else:
        inner = 0.5 * (q[..., 0 : ny - 1, :] + q[..., 1:ny, :])
    zero = torch.zeros_like(q[..., 0:1, :])
    out = torch.cat((zero, inner, zero), dim=-2)
    if wet_mask is None:
        return out
    if ny == 1:
        wet_inner = torch.empty_like(wet_mask[..., 0:0, :])
    else:
        wet_inner = wet_mask[..., 0 : ny - 1, :] * wet_mask[..., 1:ny, :]
    wet_zero = torch.zeros_like(wet_mask[..., 0:1, :])
    wet_v = torch.cat((wet_zero, wet_inner, wet_zero), dim=-2)
    return out * wet_v


def cell_gradient_to_u(
    q: Tensor,
    dx_u: Tensor,
    wet_mask: Tensor | None = None,
    periodic_longitude: bool = False,
) -> Tensor:
    """Gradient of cell-centered ``q`` onto zonal velocity faces."""

    metric = dx_u.to(dtype=q.dtype, device=q.device)
    nx = q.size(-1)
    if nx == 1:
        out = torch.zeros_like(q)
        wet_u = wet_mask if wet_mask is not None else None
    elif periodic_longitude:
        out = (torch.roll(q, shifts=-1, dims=-1) - q) / metric
        wet_u = wet_mask * torch.roll(wet_mask, shifts=-1, dims=-1) if wet_mask is not None else None
    else:
        inner = (q[..., 1:nx] - q[..., 0 : nx - 1]) / metric[..., 0 : nx - 1]
        zero = torch.zeros_like(q[..., 0:1])
        out = torch.cat((inner, zero), dim=-1)
        wet_u = None
        if wet_mask is not None:
            inner_wet = wet_mask[..., 0 : nx - 1] * wet_mask[..., 1:nx]
            wet_u = torch.cat((inner_wet, zero), dim=-1)
    return out if wet_u is None else out * wet_u


def cell_gradient_to_v(q: Tensor, dy_v: Tensor, wet_mask: Tensor | None = None) -> Tensor:
    """Gradient of cell-centered ``q`` onto meridional velocity faces."""

    metric = dy_v.to(dtype=q.dtype, device=q.device)
    ny = q.size(-2)
    if ny == 1:
        inner = torch.empty_like(q[..., 0:0, :])
    else:
        inner = (q[..., 1:ny, :] - q[..., 0 : ny - 1, :]) / metric[..., 1:ny, :]
    zero = torch.zeros_like(q[..., 0:1, :])
    out = torch.cat((zero, inner, zero), dim=-2)
    if wet_mask is None:
        return out
    if ny == 1:
        wet_inner = torch.empty_like(wet_mask[..., 0:0, :])
    else:
        wet_inner = wet_mask[..., 0 : ny - 1, :] * wet_mask[..., 1:ny, :]
    wet_zero = torch.zeros_like(wet_mask[..., 0:1, :])
    wet_v = torch.cat((wet_zero, wet_inner, wet_zero), dim=-2)
    return out * wet_v


def cgrid_divergence(
    transport_u: Tensor,
    transport_v: Tensor,
    area_t: Tensor,
    dy_u: Tensor,
    dx_v: Tensor,
    wet_mask: Tensor | None = None,
    periodic_longitude: bool = False,
) -> Tensor:
    """Finite-volume divergence from C-grid face-normal transports."""

    area = area_t.to(dtype=transport_u.dtype, device=transport_u.device)
    dy_face = dy_u.to(dtype=transport_u.dtype, device=transport_u.device)
    dx_face = dx_v.to(dtype=transport_u.dtype, device=transport_u.device)
    u_flux = transport_u * dy_face
    v_flux = transport_v * dx_face
    if wet_mask is not None:
        wet = wet_mask.to(dtype=transport_u.dtype, device=transport_u.device)
        u_flux = u_flux * _u_face_mask(wet, periodic_longitude)
        v_flux = v_flux * _v_face_mask(wet)
    elif not periodic_longitude and transport_u.size(-1) > 1:
        open_face = torch.cat(
            (torch.ones_like(u_flux[..., 0:-1]), torch.zeros_like(u_flux[..., -1:])),
            dim=-1,
        )
        u_flux = u_flux * open_face
    if transport_v.size(-2) > 1:
        v_open_face = torch.cat(
            (
                torch.zeros_like(v_flux[..., 0:1, :]),
                torch.ones_like(v_flux[..., 1:-1, :]),
                torch.zeros_like(v_flux[..., -1:, :]),
            ),
            dim=-2,
        )
        v_flux = v_flux * v_open_face

    nx = transport_u.size(-1)
    if nx == 1:
        div_x = torch.zeros_like(transport_u)
    elif periodic_longitude:
        div_x = u_flux - torch.roll(u_flux, shifts=1, dims=-1)
    else:
        zero = torch.zeros_like(u_flux[..., 0:1])
        west = torch.cat((zero, u_flux[..., 0 : nx - 1]), dim=-1)
        east = u_flux
        div_x = east - west

    div_y = v_flux[..., 1:, :] - v_flux[..., 0:-1, :]
    out = (div_x + div_y) / area
    return out if wet_mask is None else out * wet


def cgrid_thickness_flux_divergence(
    u_face: Tensor,
    v_face: Tensor,
    h: Tensor,
    cgrid: StructuredCGrid,
    wet_mask: Tensor | None = None,
) -> Tensor:
    """Divergence of C-grid thickness fluxes from face-normal velocities."""

    wet = torch.ones_like(h) if wet_mask is None else wet_mask.to(dtype=h.dtype, device=h.device)
    h_u = cell_to_u(h, wet, cgrid.periodic_x)
    h_v = cell_to_v(h, wet)
    transport_u = u_face * h_u
    transport_v = v_face * h_v
    return cgrid_divergence(
        transport_u,
        transport_v,
        cgrid.area_t,
        cgrid.dy_u,
        cgrid.dx_v,
        wet,
        cgrid.periodic_x,
    )


def cgrid_tracer_flux_divergence(
    q: Tensor,
    u_face: Tensor,
    v_face: Tensor,
    h: Tensor,
    cgrid: StructuredCGrid,
    h_eps: float,
    wet_mask: Tensor | None = None,
) -> Tensor:
    """Tracer flux divergence divided by local layer thickness on a C-grid."""

    wet = torch.ones_like(h) if wet_mask is None else wet_mask.to(dtype=h.dtype, device=h.device)
    q_wet = q * wet
    h_eff = h * wet
    q_u = cell_to_u(q_wet, wet, cgrid.periodic_x)
    q_v = cell_to_v(q_wet, wet)
    h_u = cell_to_u(h_eff, wet, cgrid.periodic_x)
    h_v = cell_to_v(h_eff, wet)
    transport_u = u_face * h_u * q_u
    transport_v = v_face * h_v * q_v
    div = cgrid_divergence(
        transport_u,
        transport_v,
        cgrid.area_t,
        cgrid.dy_u,
        cgrid.dx_v,
        wet,
        cgrid.periodic_x,
    )
    denom = h_eff + h_eps * (1.0 - wet)
    return div / denom * wet


def cgrid_tracer_flux_divergence_plm(
    q: Tensor,
    u_face: Tensor,
    v_face: Tensor,
    h: Tensor,
    cgrid: StructuredCGrid,
    h_eps: float,
    wet_mask: Tensor | None = None,
) -> Tensor:
    """Monotone PLM tracer flux divergence divided by local layer thickness."""

    wet = torch.ones_like(h) if wet_mask is None else wet_mask.to(dtype=h.dtype, device=h.device)
    q_wet = q * wet
    h_eff = h * wet
    q_u = _plm_tracer_to_u(q_wet, u_face, wet, cgrid.periodic_x)
    q_v = _plm_tracer_to_v(q_wet, v_face, wet)
    h_u = cell_to_u(h_eff, wet, cgrid.periodic_x)
    h_v = cell_to_v(h_eff, wet)
    transport_u = u_face * h_u * q_u
    transport_v = v_face * h_v * q_v
    div = cgrid_divergence(
        transport_u,
        transport_v,
        cgrid.area_t,
        cgrid.dy_u,
        cgrid.dx_v,
        wet,
        cgrid.periodic_x,
    )
    denom = h_eff + h_eps * (1.0 - wet)
    return div / denom * wet


def cgrid_laplacian(
    q: Tensor,
    cgrid: StructuredCGrid,
    wet_mask: Tensor | None = None,
) -> Tensor:
    """Flux-form horizontal Laplacian for cell-centered C-grid fields."""

    wet = torch.ones_like(q) if wet_mask is None else wet_mask.to(dtype=q.dtype, device=q.device)
    q_wet = q * wet
    grad_u = cell_gradient_to_u(q_wet, cgrid.dx_u, wet, cgrid.periodic_x)
    grad_v = cell_gradient_to_v(q_wet, cgrid.dy_v, wet)
    return cgrid_divergence(
        grad_u,
        grad_v,
        cgrid.area_t,
        cgrid.dy_u,
        cgrid.dx_v,
        wet,
        cgrid.periodic_x,
    )


def cgrid_kinetic_energy(u_face: Tensor, v_face: Tensor, periodic_x: bool = False) -> Tensor:
    """Cell-centered kinetic energy from C-grid face-normal velocities."""

    u_cell = _u_face_to_cell(u_face, periodic_x)
    v_cell = _v_face_to_cell(v_face)
    return 0.5 * (u_cell.square() + v_cell.square())


def cgrid_depth_integrated_transport(
    u_face: Tensor,
    v_face: Tensor,
    h: Tensor,
    cgrid: StructuredCGrid,
    wet_mask: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Depth-integrated normal transports on C-grid velocity faces."""

    wet = torch.ones_like(h) if wet_mask is None else wet_mask.to(dtype=h.dtype, device=h.device)
    h_u = cell_to_u(h, wet, cgrid.periodic_x)
    h_v = cell_to_v(h, wet)
    return torch.sum(u_face * h_u, dim=0), torch.sum(v_face * h_v, dim=0)


def cgrid_depth_mean_velocity(
    u_face: Tensor,
    v_face: Tensor,
    h: Tensor,
    cgrid: StructuredCGrid,
    wet_mask: Tensor | None = None,
    h_eps: float = 1.0e-6,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Depth-mean face velocities and face depths."""

    wet = torch.ones_like(h) if wet_mask is None else wet_mask.to(dtype=h.dtype, device=h.device)
    h_u = cell_to_u(h, wet, cgrid.periodic_x)
    h_v = cell_to_v(h, wet)
    depth_u = torch.sum(h_u, dim=0)
    depth_v = torch.sum(h_v, dim=0)
    transport_u = torch.sum(u_face * h_u, dim=0)
    transport_v = torch.sum(v_face * h_v, dim=0)
    wet_u = (depth_u > 0.0).to(dtype=h.dtype, device=h.device)
    wet_v = (depth_v > 0.0).to(dtype=h.dtype, device=h.device)
    u_bar = transport_u / (depth_u + h_eps * (1.0 - wet_u)) * wet_u
    v_bar = transport_v / (depth_v + h_eps * (1.0 - wet_v)) * wet_v
    return u_bar, v_bar, depth_u, depth_v


def cgrid_baroclinic_velocity_anomaly(
    u_face: Tensor,
    v_face: Tensor,
    h: Tensor,
    cgrid: StructuredCGrid,
    wet_mask: Tensor | None = None,
    h_eps: float = 1.0e-6,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Split face velocities into depth-mean and baroclinic anomaly parts."""

    wet = torch.ones_like(h) if wet_mask is None else wet_mask.to(dtype=h.dtype, device=h.device)
    u_bar, v_bar, depth_u, depth_v = cgrid_depth_mean_velocity(u_face, v_face, h, cgrid, wet, h_eps)
    u_wet = cell_to_u(torch.ones_like(wet), wet, cgrid.periodic_x)
    v_wet = cell_to_v(torch.ones_like(wet), wet)
    u_prime = (u_face - u_bar.unsqueeze(0)) * u_wet
    v_prime = (v_face - v_bar.unsqueeze(0)) * v_wet
    return u_bar, v_bar, u_prime, v_prime, depth_u, depth_v


def cgrid_reconstruct_velocity_from_split(
    u_bar: Tensor,
    v_bar: Tensor,
    u_prime: Tensor,
    v_prime: Tensor,
    wet_mask: Tensor,
    periodic_x: bool = False,
) -> tuple[Tensor, Tensor]:
    """Reconstruct 3D face velocities from barotropic velocity and anomaly."""

    wet = wet_mask.to(dtype=u_prime.dtype, device=u_prime.device)
    u_wet = cell_to_u(torch.ones_like(wet), wet, periodic_x)
    v_wet = cell_to_v(torch.ones_like(wet), wet)
    u_face = (u_prime + u_bar.unsqueeze(0)) * u_wet
    v_face = (v_prime + v_bar.unsqueeze(0)) * v_wet
    return u_face, v_face


def cgrid_barotropic_transport_velocity(
    uhbt: Tensor,
    vhbt: Tensor,
    depth_u: Tensor,
    depth_v: Tensor,
    h_eps: float = 1.0e-6,
) -> tuple[Tensor, Tensor]:
    """Convert depth-integrated barotropic transports into face velocities."""

    wet_u = (depth_u > 0.0).to(dtype=uhbt.dtype, device=uhbt.device)
    wet_v = (depth_v > 0.0).to(dtype=vhbt.dtype, device=vhbt.device)
    u_bar = uhbt / (depth_u + h_eps * (1.0 - wet_u)) * wet_u
    v_bar = vhbt / (depth_v + h_eps * (1.0 - wet_v)) * wet_v
    return u_bar, v_bar


def cgrid_transport_consistent_velocity(
    uhbt: Tensor,
    vhbt: Tensor,
    u_prime: Tensor,
    v_prime: Tensor,
    depth_u: Tensor,
    depth_v: Tensor,
    wet_mask: Tensor,
    periodic_x: bool = False,
    h_eps: float = 1.0e-6,
) -> tuple[Tensor, Tensor]:
    """Build 3D transport velocity whose vertical integral matches barotropic transport."""

    u_bar, v_bar = cgrid_barotropic_transport_velocity(uhbt, vhbt, depth_u, depth_v, h_eps)
    return cgrid_reconstruct_velocity_from_split(u_bar, v_bar, u_prime, v_prime, wet_mask, periodic_x)


def cgrid_barotropic_transport_residual(
    u_face: Tensor,
    v_face: Tensor,
    h: Tensor,
    cgrid: StructuredCGrid,
    uhbt: Tensor,
    vhbt: Tensor,
    wet_mask: Tensor | None = None,
) -> Tensor:
    """Maximum residual between 3D depth-integrated and prescribed barotropic transports."""

    transport_u, transport_v = cgrid_depth_integrated_transport(u_face, v_face, h, cgrid, wet_mask)
    return torch.maximum(torch.max(torch.abs(transport_u - uhbt)), torch.max(torch.abs(transport_v - vhbt)))


def cgrid_baroclinic_transport_residual(
    u_prime: Tensor,
    v_prime: Tensor,
    h: Tensor,
    cgrid: StructuredCGrid,
    wet_mask: Tensor | None = None,
) -> Tensor:
    """Maximum depth-integrated transport magnitude in baroclinic anomalies."""

    transport_u, transport_v = cgrid_depth_integrated_transport(u_prime, v_prime, h, cgrid, wet_mask)
    return torch.maximum(torch.max(torch.abs(transport_u)), torch.max(torch.abs(transport_v)))


def cgrid_barotropic_eta_tendency(
    u_bar: Tensor,
    v_bar: Tensor,
    depth_t: Tensor,
    cgrid: StructuredCGrid,
    wet_column: Tensor | None = None,
) -> Tensor:
    """Free-surface tendency from depth-mean C-grid velocity."""

    h_bar = depth_t.unsqueeze(0)
    wet = None if wet_column is None else wet_column.unsqueeze(0).to(dtype=depth_t.dtype, device=depth_t.device)
    return cgrid_free_surface_tendency(u_bar.unsqueeze(0), v_bar.unsqueeze(0), h_bar, cgrid, wet)


def cgrid_barotropic_substep(
    u_bar: Tensor,
    v_bar: Tensor,
    eta: Tensor,
    depth_t: Tensor,
    cgrid: StructuredCGrid,
    dt: Tensor,
    gravity: Tensor,
    damping: float = 0.0,
    wet_column: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Advance one differentiable barotropic substep."""

    if wet_column is None:
        wet_col = torch.ones_like(depth_t)
    else:
        wet_col = wet_column.to(dtype=depth_t.dtype, device=depth_t.device)
    grad_u, grad_v = cgrid_surface_pressure_gradient(eta, cgrid, wet_col.unsqueeze(0))
    wet_u = cell_to_u(wet_col.unsqueeze(0), wet_col.unsqueeze(0), cgrid.periodic_x)[0]
    wet_v = cell_to_v(wet_col.unsqueeze(0), wet_col.unsqueeze(0))[0]
    g = gravity.to(dtype=eta.dtype, device=eta.device) if isinstance(gravity, Tensor) else gravity
    u_next = (u_bar - dt * (g * grad_u + damping * u_bar)) * wet_u
    v_next = (v_bar - dt * (g * grad_v + damping * v_bar)) * wet_v
    eta_next = (eta + dt * cgrid_barotropic_eta_tendency(u_next, v_next, depth_t, cgrid, wet_col)) * wet_col
    return u_next, v_next, eta_next


def cgrid_barotropic_subcycle(
    u_bar: Tensor,
    v_bar: Tensor,
    eta: Tensor,
    depth_t: Tensor,
    cgrid: StructuredCGrid,
    dt: Tensor,
    gravity: Tensor,
    substeps: int,
    damping: float = 0.0,
    wet_column: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Advance the 2D external mode and return final state plus mean transports."""

    if substeps < 1:
        raise ValueError("substeps must be at least 1")
    sub_dt = dt / float(substeps)
    current_u = u_bar
    current_v = v_bar
    current_eta = eta
    transport_u_sum = torch.zeros_like(u_bar)
    transport_v_sum = torch.zeros_like(v_bar)
    depth_faces = depth_t.unsqueeze(0)
    wet = None if wet_column is None else wet_column.unsqueeze(0).to(dtype=depth_t.dtype, device=depth_t.device)
    depth_u = cell_to_u(depth_faces, wet, cgrid.periodic_x)[0]
    depth_v = cell_to_v(depth_faces, wet)[0]
    for _ in range(substeps):
        current_u, current_v, current_eta = cgrid_barotropic_substep(
            current_u,
            current_v,
            current_eta,
            depth_t,
            cgrid,
            sub_dt,
            gravity,
            damping,
            wet_column,
        )
        transport_u_sum = transport_u_sum + current_u * depth_u
        transport_v_sum = transport_v_sum + current_v * depth_v
    return current_u, current_v, current_eta, transport_u_sum / float(substeps), transport_v_sum / float(substeps)


def cgrid_barotropic_cfl(
    depth_t: Tensor,
    cgrid: StructuredCGrid,
    dt: Tensor,
    gravity: Tensor,
    substeps: int = 1,
    wet_column: Tensor | None = None,
) -> Tensor:
    """External gravity-wave CFL estimate for the barotropic substep."""

    if substeps < 1:
        raise ValueError("substeps must be at least 1")
    wet_col = torch.ones_like(depth_t) if wet_column is None else wet_column.to(dtype=depth_t.dtype, device=depth_t.device)
    g = gravity.to(dtype=depth_t.dtype, device=depth_t.device) if isinstance(gravity, Tensor) else gravity
    wave_speed = torch.sqrt(torch.clamp(g * depth_t, min=0.0))
    sub_dt = dt / float(substeps)
    dx = cgrid.dx_u.to(dtype=depth_t.dtype, device=depth_t.device)
    dy = cgrid.dy_v.to(dtype=depth_t.dtype, device=depth_t.device)
    wave_x = cell_to_u(wave_speed.unsqueeze(0), wet_col.unsqueeze(0), cgrid.periodic_x)[0]
    wave_y = cell_to_v(wave_speed.unsqueeze(0), wet_col.unsqueeze(0))[0]
    cfl_x = torch.max(wave_x * sub_dt / dx)
    cfl_y = torch.max(wave_y * sub_dt / dy)
    return torch.maximum(cfl_x, cfl_y)


def cgrid_apply_barotropic_correction(
    u_face: Tensor,
    v_face: Tensor,
    delta_u_bar: Tensor,
    delta_v_bar: Tensor,
    wet_mask: Tensor,
    periodic_x: bool = False,
) -> tuple[Tensor, Tensor]:
    """Apply a depth-mean velocity correction uniformly to 3D face velocities."""

    wet = wet_mask.to(dtype=u_face.dtype, device=u_face.device)
    u_wet = cell_to_u(torch.ones_like(wet), wet, periodic_x)
    v_wet = cell_to_v(torch.ones_like(wet), wet)
    u_new = (u_face + delta_u_bar.unsqueeze(0)) * u_wet
    v_new = (v_face + delta_v_bar.unsqueeze(0)) * v_wet
    return u_new, v_new


def cgrid_free_surface_tendency(
    u_face: Tensor,
    v_face: Tensor,
    h: Tensor,
    cgrid: StructuredCGrid,
    wet_mask: Tensor | None = None,
) -> Tensor:
    """Vertically integrated C-grid free-surface tendency."""

    div = cgrid_thickness_flux_divergence(u_face, v_face, h, cgrid, wet_mask)
    return -torch.sum(div, dim=0)


def cgrid_advance_eta(
    eta: Tensor,
    u_face: Tensor,
    v_face: Tensor,
    h: Tensor,
    cgrid: StructuredCGrid,
    dt: Tensor,
    wet_mask: Tensor | None = None,
) -> Tensor:
    """Advance sea-surface height using C-grid continuity."""

    if wet_mask is None:
        surface_mask = torch.ones_like(eta)
    else:
        wet = wet_mask.to(dtype=eta.dtype, device=eta.device)
        surface_mask = (wet.sum(dim=0) > 0).to(dtype=eta.dtype, device=eta.device)
    return (eta + dt * cgrid_free_surface_tendency(u_face, v_face, h, cgrid, wet_mask)) * surface_mask


def cgrid_surface_pressure_gradient(
    eta: Tensor,
    cgrid: StructuredCGrid,
    wet_mask: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Gradient of cell-centered sea-surface height on C-grid velocity faces."""

    if wet_mask is None:
        surface_mask = torch.ones_like(eta)
    else:
        wet = wet_mask.to(dtype=eta.dtype, device=eta.device)
        surface_mask = (wet.sum(dim=0) > 0).to(dtype=eta.dtype, device=eta.device)
    eta_wet = eta * surface_mask
    grad_u = cell_gradient_to_u(eta_wet, cgrid.dx_u, surface_mask, cgrid.periodic_x)
    grad_v = cell_gradient_to_v(eta_wet, cgrid.dy_v, surface_mask)
    return grad_u, grad_v


def cgrid_coriolis_tendency(
    u_face: Tensor,
    v_face: Tensor,
    coriolis_t: Tensor,
    cgrid: StructuredCGrid,
    wet_mask: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Linear C-grid Coriolis tendency using simple opposite-face interpolation."""

    wet = torch.ones_like(u_face) if wet_mask is None else wet_mask.to(dtype=u_face.dtype, device=u_face.device)
    f = coriolis_t.to(dtype=u_face.dtype, device=u_face.device)
    v_cell = _v_face_to_cell(v_face)
    u_cell = _u_face_to_cell(u_face, cgrid.periodic_x)
    v_on_u = cell_to_u(v_cell, wet, cgrid.periodic_x)
    u_on_v = cell_to_v(u_cell, wet)
    f_u = cell_to_u(f, None, cgrid.periodic_x)
    f_v = cell_to_v(f, None)
    du = f_u.unsqueeze(0) * v_on_u
    dv = -f_v.unsqueeze(0) * u_on_v
    if wet_mask is None:
        return du, dv
    return du * _u_face_mask(wet, cgrid.periodic_x), dv * _v_face_mask(wet)


def cgrid_linear_drag_tendency(
    u_face: Tensor,
    v_face: Tensor,
    drag: Tensor,
    wet_mask: Tensor | None = None,
    periodic_x: bool = False,
) -> tuple[Tensor, Tensor]:
    """Linear drag tendency on C-grid velocity faces."""

    du = -drag * u_face
    dv = -drag * v_face
    if wet_mask is None:
        return du, dv
    wet = wet_mask.to(dtype=u_face.dtype, device=u_face.device)
    return du * _u_face_mask(wet, periodic_x), dv * _v_face_mask(wet)


def cgrid_momentum_tendency(
    u_face: Tensor,
    v_face: Tensor,
    eta: Tensor,
    coriolis_t: Tensor,
    drag: Tensor,
    gravity: Tensor,
    cgrid: StructuredCGrid,
    wet_mask: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Minimal C-grid momentum tendency from surface pressure, Coriolis, and drag."""

    grad_eta_u, grad_eta_v = cgrid_surface_pressure_gradient(eta, cgrid, wet_mask)
    du_coriolis, dv_coriolis = cgrid_coriolis_tendency(u_face, v_face, coriolis_t, cgrid, wet_mask)
    du_drag, dv_drag = cgrid_linear_drag_tendency(u_face, v_face, drag, wet_mask, cgrid.periodic_x)
    g = gravity.to(dtype=u_face.dtype, device=u_face.device) if isinstance(gravity, Tensor) else gravity
    du = -g * grad_eta_u.unsqueeze(0) + du_coriolis + du_drag
    dv = -g * grad_eta_v.unsqueeze(0) + dv_coriolis + dv_drag
    if wet_mask is None:
        return du, dv
    wet = wet_mask.to(dtype=u_face.dtype, device=u_face.device)
    return du * _u_face_mask(wet, cgrid.periodic_x), dv * _v_face_mask(wet)


def _u_face_mask(wet_mask: Tensor, periodic_longitude: bool) -> Tensor:
    nx = wet_mask.size(-1)
    if nx == 1:
        return wet_mask
    if periodic_longitude:
        return wet_mask * torch.roll(wet_mask, shifts=-1, dims=-1)
    inner = wet_mask[..., 0 : nx - 1] * wet_mask[..., 1:nx]
    zero = torch.zeros_like(wet_mask[..., 0:1])
    return torch.cat((inner, zero), dim=-1)


def _v_face_mask(wet_mask: Tensor) -> Tensor:
    ny = wet_mask.size(-2)
    if ny == 1:
        inner = torch.empty_like(wet_mask[..., 0:0, :])
    else:
        inner = wet_mask[..., 0 : ny - 1, :] * wet_mask[..., 1:ny, :]
    zero = torch.zeros_like(wet_mask[..., 0:1, :])
    return torch.cat((zero, inner, zero), dim=-2)


def _minmod(a: Tensor, b: Tensor) -> Tensor:
    same_sign = a * b > 0.0
    limited = torch.sign(a) * torch.minimum(torch.abs(a), torch.abs(b))
    return torch.where(same_sign, limited, torch.zeros_like(a))


def _plm_slope_x(q: Tensor, wet_mask: Tensor, periodic_longitude: bool) -> Tensor:
    nx = q.size(-1)
    if nx == 1:
        return torch.zeros_like(q)
    if periodic_longitude:
        west = torch.roll(q, shifts=1, dims=-1)
        east = torch.roll(q, shifts=-1, dims=-1)
        wet_west = torch.roll(wet_mask, shifts=1, dims=-1)
        wet_east = torch.roll(wet_mask, shifts=-1, dims=-1)
    else:
        west = torch.cat((q[..., 0:1], q[..., 0 : nx - 1]), dim=-1)
        east = torch.cat((q[..., 1:nx], q[..., -1:]), dim=-1)
        wet_west = torch.cat((torch.zeros_like(wet_mask[..., 0:1]), wet_mask[..., 0 : nx - 1]), dim=-1)
        wet_east = torch.cat((wet_mask[..., 1:nx], torch.zeros_like(wet_mask[..., -1:])), dim=-1)
    backward = (q - west) * wet_mask * wet_west
    forward = (east - q) * wet_mask * wet_east
    return _minmod(backward, forward) * wet_mask


def _plm_slope_y(q: Tensor, wet_mask: Tensor) -> Tensor:
    ny = q.size(-2)
    if ny == 1:
        return torch.zeros_like(q)
    south = torch.cat((q[..., 0:1, :], q[..., 0 : ny - 1, :]), dim=-2)
    north = torch.cat((q[..., 1:ny, :], q[..., -1:, :]), dim=-2)
    wet_south = torch.cat((torch.zeros_like(wet_mask[..., 0:1, :]), wet_mask[..., 0 : ny - 1, :]), dim=-2)
    wet_north = torch.cat((wet_mask[..., 1:ny, :], torch.zeros_like(wet_mask[..., -1:, :])), dim=-2)
    backward = (q - south) * wet_mask * wet_south
    forward = (north - q) * wet_mask * wet_north
    return _minmod(backward, forward) * wet_mask


def _plm_tracer_to_u(q: Tensor, u_face: Tensor, wet_mask: Tensor, periodic_longitude: bool) -> Tensor:
    nx = q.size(-1)
    if nx == 1:
        return q * wet_mask
    slope = _plm_slope_x(q, wet_mask, periodic_longitude)
    left_value = q + 0.5 * slope
    if periodic_longitude:
        east_q = torch.roll(q, shifts=-1, dims=-1)
        east_slope = torch.roll(slope, shifts=-1, dims=-1)
        right_value = east_q - 0.5 * east_slope
        wet_u = wet_mask * torch.roll(wet_mask, shifts=-1, dims=-1)
    else:
        east_q = torch.cat((q[..., 1:nx], q[..., -1:]), dim=-1)
        east_slope = torch.cat((slope[..., 1:nx], slope[..., -1:]), dim=-1)
        right_value = east_q - 0.5 * east_slope
        inner_wet = wet_mask[..., 0 : nx - 1] * wet_mask[..., 1:nx]
        wet_u = torch.cat((inner_wet, torch.zeros_like(wet_mask[..., -1:])), dim=-1)
    return torch.where(u_face >= 0.0, left_value, right_value) * wet_u


def _plm_tracer_to_v(q: Tensor, v_face: Tensor, wet_mask: Tensor) -> Tensor:
    ny = q.size(-2)
    slope = _plm_slope_y(q, wet_mask)
    if ny == 1:
        inner = torch.empty_like(q[..., 0:0, :])
        wet_inner = torch.empty_like(wet_mask[..., 0:0, :])
    else:
        south_value = q[..., 0 : ny - 1, :] + 0.5 * slope[..., 0 : ny - 1, :]
        north_value = q[..., 1:ny, :] - 0.5 * slope[..., 1:ny, :]
        inner = torch.where(v_face[..., 1:ny, :] >= 0.0, south_value, north_value)
        wet_inner = wet_mask[..., 0 : ny - 1, :] * wet_mask[..., 1:ny, :]
    zero = torch.zeros_like(q[..., 0:1, :])
    wet_zero = torch.zeros_like(wet_mask[..., 0:1, :])
    return torch.cat((zero, inner, zero), dim=-2) * torch.cat((wet_zero, wet_inner, wet_zero), dim=-2)


def _u_face_to_cell(u_face: Tensor, periodic_x: bool) -> Tensor:
    nx = u_face.size(-1)
    if nx == 1:
        return u_face
    if periodic_x:
        return 0.5 * (torch.roll(u_face, shifts=1, dims=-1) + u_face)
    west_zero = torch.zeros_like(u_face[..., 0:1])
    west = torch.cat((west_zero, u_face[..., 0:-1]), dim=-1)
    return 0.5 * (west + u_face)


def _v_face_to_cell(v_face: Tensor) -> Tensor:
    return 0.5 * (v_face[..., 0:-1, :] + v_face[..., 1:, :])


def cgrid_u_face_to_cell(u_face: Tensor, periodic_x: bool = False) -> Tensor:
    """Interpolate zonal face velocity to tracer cells for diagnostics."""

    return _u_face_to_cell(u_face, periodic_x)


def cgrid_v_face_to_cell(v_face: Tensor) -> Tensor:
    """Interpolate meridional face velocity to tracer cells for diagnostics."""

    return _v_face_to_cell(v_face)


def _validate_2d_metric(name: str, tensor: Tensor, allow_zero: bool = False) -> None:
    if tensor.dim() != 2:
        raise ValueError(f"{name} must be a 2D tensor")
    if tensor.numel() == 0:
        raise ValueError(f"{name} must not be empty")
    if not torch.isfinite(tensor).all():
        raise ValueError(f"{name} must be finite")
    if allow_zero:
        valid = torch.all(tensor >= 0.0)
    else:
        valid = torch.all(tensor > 0.0)
    if not valid:
        raise ValueError(f"{name} must be nonnegative" if allow_zero else f"{name} must be positive")
