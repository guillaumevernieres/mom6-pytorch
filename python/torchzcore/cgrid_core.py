from __future__ import annotations

from pathlib import Path
from typing import Tuple

import torch
from torch import Tensor, nn

from .bulk_forcing import CoareLikeConfig, coare_like_surface_fluxes

from .cgrid import (
    StructuredCGrid,
    cell_gradient_to_u,
    cell_gradient_to_v,
    cell_to_u,
    cell_to_v,
    cgrid_advance_eta,
    cgrid_baroclinic_velocity_anomaly,
    cgrid_barotropic_subcycle,
    cgrid_transport_consistent_velocity,
    cgrid_laplacian,
    cgrid_momentum_tendency,
    cgrid_tracer_flux_divergence,
    cgrid_tracer_flux_divergence_plm,
    structured_cgrid,
)
from .mom6_hgrid import (
    Mom6HGrid,
    load_mom6_hgrid,
    load_mom6_restart,
    load_mom6_topog,
    mom6_hgrid_coriolis,
    mom6_hgrid_to_structured_cgrid,
    mom6_restart_to_cgrid_state,
)
from .thermo import masked_hydrostatic_pressure_accel
from .vertical import constant_vertical_diffusivity_interface, fixed_z_wet_mask, masked_implicit_vertical_diffusion


CGridState = Tuple[Tensor, Tensor, Tensor, Tensor]
CGridOceanState = Tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]
CGridForcing = Tuple[Tensor, Tensor, Tensor, Tensor]
CGridAtmosphericForcing = Tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]
CGridVerticalMixing = Tuple[Tensor, Tensor, Tensor, Tensor]
CGridBarotropicState = Tuple[Tensor, Tensor, Tensor]


def _surface_field(field: Tensor, h: Tensor) -> Tensor:
    if field.dim() == h.dim() - 1:
        return field
    return field[0, ...]


def _surface_v_field(field: Tensor, h: Tensor, wet_mask: Tensor) -> Tensor:
    surface = _surface_field(field, h)
    if surface.size(-2) == h.size(-2) + 1 and surface.size(-1) == h.size(-1):
        return surface
    return cell_to_v(surface.unsqueeze(0), wet_mask[0:1, ...])[0]


def cgrid_surface_forcing_tendency(
    h: Tensor,
    wet_mask: Tensor,
    tau_x: Tensor,
    tau_y: Tensor,
    heat_flux: Tensor,
    salt_flux: Tensor,
    rho0: float,
    h_eps: float,
    periodic_x: bool,
) -> CGridOceanState:
    """Return top-layer C-grid surface forcing tendencies."""

    wet = wet_mask.to(dtype=h.dtype, device=h.device)
    top_h = h[0:1, ...]
    top_wet = wet[0:1, ...]
    h_u = cell_to_u(top_h, top_wet, periodic_x)[0]
    h_v = cell_to_v(top_h, top_wet)[0]
    wet_u = cell_to_u(torch.ones_like(top_h), top_wet, periodic_x)[0]
    wet_v = cell_to_v(torch.ones_like(top_h), top_wet)[0]

    tau_x_s = _surface_field(tau_x, h).to(dtype=h.dtype, device=h.device)
    tau_y_s = _surface_v_field(tau_y, h, wet).to(dtype=h.dtype, device=h.device)
    heat_s = _surface_field(heat_flux, h).to(dtype=h.dtype, device=h.device)
    salt_s = _surface_field(salt_flux, h).to(dtype=h.dtype, device=h.device)

    u_top = wet_u * tau_x_s / (rho0 * (h_u + h_eps * (1.0 - wet_u)))
    v_top = wet_v * tau_y_s / (rho0 * (h_v + h_eps * (1.0 - wet_v)))
    T_top = top_wet[0] * heat_s / (top_h[0] + h_eps * (1.0 - top_wet[0]))
    S_top = top_wet[0] * salt_s / (top_h[0] + h_eps * (1.0 - top_wet[0]))

    h_t = torch.zeros_like(h)
    eta_t = torch.zeros_like(h[0])
    zeros_below = torch.zeros_like(h[1:, ...])
    u_t = torch.cat((u_top.unsqueeze(0), zeros_below), dim=0)
    v_t = torch.cat((v_top.unsqueeze(0), torch.zeros((h.size(0) - 1, h.size(1) + 1, h.size(2)), dtype=h.dtype, device=h.device)), dim=0)
    T_t = torch.cat((T_top.unsqueeze(0), zeros_below), dim=0)
    S_t = torch.cat((S_top.unsqueeze(0), zeros_below), dim=0)
    return u_t, v_t, h_t, T_t, S_t, eta_t


def apply_cgrid_surface_forcing(
    state: CGridOceanState,
    dt: Tensor,
    wet_mask: Tensor,
    rho0: float,
    h_eps: float,
    periodic_x: bool,
    tau_x: Tensor,
    tau_y: Tensor,
    heat_flux: Tensor,
    salt_flux: Tensor,
) -> CGridOceanState:
    """Apply explicit C-grid surface forcing before one model step."""

    u_face, v_face, h, T, S, eta = state
    u_t, v_t, _, T_t, S_t, _ = cgrid_surface_forcing_tendency(
        h,
        wet_mask,
        tau_x,
        tau_y,
        heat_flux,
        salt_flux,
        rho0,
        h_eps,
        periodic_x,
    )
    return u_face + dt * u_t, v_face + dt * v_t, h, T + dt * T_t, S + dt * S_t, eta


class CGridFreeSurfaceCore(nn.Module):
    """One-step native C-grid free-surface and face-velocity core.

    State tensors are ``(u_face, v_face, h, eta)``. ``u_face`` and ``h`` use
    shape ``(nz, ny, nx)``, ``v_face`` uses ``(nz, ny + 1, nx)``, and ``eta``
    uses ``(ny, nx)``. The explicit step first updates face velocities from
    surface pressure, Coriolis, and linear drag tendencies, then advances
    ``eta`` from C-grid continuity using the updated velocities. Fixed
    z-layer thickness ``h`` is returned unchanged.
    """

    periodic_x: bool
    area_t: Tensor
    dx_u: Tensor
    dy_u: Tensor
    dx_v: Tensor
    dy_v: Tensor
    coriolis: Tensor
    wet_mask: Tensor

    def __init__(
        self,
        cgrid: StructuredCGrid,
        coriolis: Tensor,
        wet_mask: Tensor | None = None,
    ) -> None:
        super().__init__()
        self.periodic_x = cgrid.periodic_x
        self.register_buffer("area_t", cgrid.area_t.clone().detach())
        self.register_buffer("dx_u", cgrid.dx_u.clone().detach())
        self.register_buffer("dy_u", cgrid.dy_u.clone().detach())
        self.register_buffer("dx_v", cgrid.dx_v.clone().detach())
        self.register_buffer("dy_v", cgrid.dy_v.clone().detach())
        self.register_buffer("coriolis", coriolis.clone().detach())
        if wet_mask is None:
            self.register_buffer("wet_mask", torch.empty(0))
        else:
            if wet_mask.dim() != 3:
                raise ValueError("wet_mask must have shape (nz, ny, nx)")
            self.register_buffer("wet_mask", wet_mask.clone().detach())

    @classmethod
    def from_mom6_hgrid(
        cls,
        hgrid: Mom6HGrid,
        wet_mask: Tensor | None = None,
    ) -> "CGridFreeSurfaceCore":
        """Construct the core from native MOM6/FRE ``ocean_hgrid`` metrics."""

        cgrid = mom6_hgrid_to_structured_cgrid(hgrid)
        return cls(cgrid, mom6_hgrid_coriolis(hgrid), wet_mask)

    def forward(
        self,
        u_face: Tensor,
        v_face: Tensor,
        h: Tensor,
        eta: Tensor,
        dt: Tensor,
        drag: Tensor,
        gravity: Tensor,
    ) -> CGridState:
        """Advance one explicit timestep and return ``(u_face, v_face, h, eta)``."""

        self._check_shapes(u_face, v_face, h, eta)
        wet_mask = self._runtime_wet_mask(h)
        cgrid = self._runtime_cgrid()

        du, dv = cgrid_momentum_tendency(
            u_face,
            v_face,
            eta,
            self.coriolis,
            drag,
            gravity,
            cgrid,
            wet_mask,
        )
        u_new = u_face + dt * du
        v_new = v_face + dt * dv

        one = torch.ones_like(h)
        u_new = u_new * cell_to_u(one, wet_mask, self.periodic_x)
        v_new = v_new * cell_to_v(one, wet_mask)
        eta_new = cgrid_advance_eta(eta, u_new, v_new, h, cgrid, dt, wet_mask)
        return u_new, v_new, h, eta_new

    def _runtime_cgrid(self) -> StructuredCGrid:
        return structured_cgrid(
            self.area_t,
            self.dx_u,
            self.dy_u,
            self.dx_v,
            self.dy_v,
            self.periodic_x,
        )

    def _runtime_wet_mask(self, h: Tensor) -> Tensor:
        if self.wet_mask.numel() == 0:
            return torch.ones_like(h)
        if (
            self.wet_mask.size(0) != h.size(0)
            or self.wet_mask.size(1) != h.size(1)
            or self.wet_mask.size(2) != h.size(2)
        ):
            raise RuntimeError("wet_mask shape must match h shape")
        return self.wet_mask.to(dtype=h.dtype, device=h.device)

    def _check_shapes(self, u_face: Tensor, v_face: Tensor, h: Tensor, eta: Tensor) -> None:
        if h.dim() != 3:
            raise RuntimeError("h must have shape (nz, ny, nx)")
        if u_face.shape != h.shape:
            raise RuntimeError("u_face shape must match h shape")
        if (
            v_face.dim() != 3
            or v_face.size(0) != h.size(0)
            or v_face.size(1) != h.size(1) + 1
            or v_face.size(2) != h.size(2)
        ):
            raise RuntimeError("v_face shape must be (nz, ny + 1, nx)")
        if eta.dim() != 2 or eta.size(0) != h.size(1) or eta.size(1) != h.size(2):
            raise RuntimeError("eta shape must be (ny, nx)")
        if self.area_t.size(0) != h.size(1) or self.area_t.size(1) != h.size(2):
            raise RuntimeError("C-grid horizontal shape must match h")
        if self.coriolis.size(0) != h.size(1) or self.coriolis.size(1) != h.size(2):
            raise RuntimeError("coriolis shape must be (ny, nx)")


class CGridOceanCore(CGridFreeSurfaceCore):
    """One-step native C-grid fixed-z ocean core with cell-centered tracers."""

    gravity: float
    rho0: float
    t_ref: float
    s_ref: float
    h_eps: float
    vertical_diffusivity: float
    barotropic_substeps: int
    barotropic_damping: float
    tracer_advection: str

    def __init__(
        self,
        cgrid: StructuredCGrid,
        coriolis: Tensor,
        wet_mask: Tensor | None = None,
        gravity: float = 9.81,
        rho0: float = 1025.0,
        t_ref: float = 10.0,
        s_ref: float = 35.0,
        h_eps: float = 1.0e-6,
        vertical_diffusivity: float = 0.0,
        barotropic_substeps: int = 1,
        barotropic_damping: float = 0.0,
        tracer_advection: str = "centered",
    ) -> None:
        if barotropic_substeps < 1:
            raise ValueError("barotropic_substeps must be at least 1")
        if tracer_advection not in ("centered", "plm"):
            raise ValueError("tracer_advection must be 'centered' or 'plm'")
        super().__init__(cgrid, coriolis, wet_mask)
        self.gravity = gravity
        self.rho0 = rho0
        self.t_ref = t_ref
        self.s_ref = s_ref
        self.h_eps = h_eps
        self.vertical_diffusivity = vertical_diffusivity
        self.barotropic_substeps = barotropic_substeps
        self.barotropic_damping = barotropic_damping
        self.tracer_advection = tracer_advection

    @classmethod
    def from_mom6_hgrid(
        cls,
        hgrid: Mom6HGrid,
        wet_mask: Tensor | None = None,
        gravity: float = 9.81,
        rho0: float = 1025.0,
        t_ref: float = 10.0,
        s_ref: float = 35.0,
        h_eps: float = 1.0e-6,
        vertical_diffusivity: float = 0.0,
        barotropic_substeps: int = 1,
        barotropic_damping: float = 0.0,
        tracer_advection: str = "centered",
    ) -> "CGridOceanCore":
        """Construct the full C-grid core from native MOM6/FRE hgrid metrics."""

        cgrid = mom6_hgrid_to_structured_cgrid(hgrid)
        return cls(
            cgrid,
            mom6_hgrid_coriolis(hgrid),
            wet_mask,
            gravity,
            rho0,
            t_ref,
            s_ref,
            h_eps,
            vertical_diffusivity,
            barotropic_substeps,
            barotropic_damping,
            tracer_advection,
        )

    @classmethod
    def from_mom6_files(
        cls,
        hgrid_path: str | Path,
        topog_path: str | Path,
        z_interfaces: Tensor,
        wet_mask: Tensor | None = None,
        gravity: float = 9.81,
        rho0: float = 1025.0,
        t_ref: float = 10.0,
        s_ref: float = 35.0,
        h_eps: float = 1.0e-6,
        vertical_diffusivity: float = 0.0,
        barotropic_substeps: int = 1,
        barotropic_damping: float = 0.0,
        tracer_advection: str = "centered",
        dtype: torch.dtype = torch.float64,
        device: torch.device | str | None = None,
        periodic_x: bool = True,
    ) -> "CGridOceanCore":
        """Construct the full C-grid core from MOM6 hgrid/topography files."""

        hgrid = load_mom6_hgrid(hgrid_path, dtype=dtype, device=device, periodic_x=periodic_x)
        topog = load_mom6_topog(topog_path, dtype=dtype, device=device)
        cgrid = mom6_hgrid_to_structured_cgrid(hgrid)
        if topog.depth.shape != cgrid.area_t.shape:
            raise ValueError("topography depth shape must match MOM6 hgrid model-cell shape")
        mask = fixed_z_wet_mask(topog.depth, z_interfaces) if wet_mask is None else wet_mask
        return cls(
            cgrid,
            mom6_hgrid_coriolis(hgrid),
            mask,
            gravity,
            rho0,
            t_ref,
            s_ref,
            h_eps,
            vertical_diffusivity,
            barotropic_substeps,
            barotropic_damping,
            tracer_advection,
        )

    @classmethod
    def from_mom6_dataset_files(
        cls,
        hgrid_path: str | Path,
        topog_path: str | Path,
        restart_path: str | Path,
        wet_mask: Tensor | None = None,
        gravity: float = 9.81,
        rho0: float = 1025.0,
        t_ref: float = 10.0,
        s_ref: float = 35.0,
        h_eps: float = 1.0e-6,
        vertical_diffusivity: float = 0.0,
        barotropic_substeps: int = 1,
        barotropic_damping: float = 0.0,
        tracer_advection: str = "centered",
        dtype: torch.dtype = torch.float64,
        device: torch.device | str | None = None,
        periodic_x: bool = True,
        time_index: int = 0,
    ) -> tuple["CGridOceanCore", CGridOceanState]:
        """Construct a C-grid core and initial state from MOM6 hgrid/topography/restart files."""

        hgrid = load_mom6_hgrid(hgrid_path, dtype=dtype, device=device, periodic_x=periodic_x)
        topog = load_mom6_topog(topog_path, dtype=dtype, device=device)
        restart = load_mom6_restart(restart_path, dtype=dtype, device=device, time_index=time_index)
        cgrid = mom6_hgrid_to_structured_cgrid(hgrid)
        if topog.depth.shape != cgrid.area_t.shape:
            raise ValueError("topography depth shape must match MOM6 hgrid model-cell shape")
        if restart.h.shape[1:] != cgrid.area_t.shape:
            raise ValueError("restart horizontal shape must match MOM6 hgrid model-cell shape")
        mask = fixed_z_wet_mask(topog.depth, restart.interface) if wet_mask is None else wet_mask
        model = cls(
            cgrid,
            mom6_hgrid_coriolis(hgrid),
            mask,
            gravity,
            rho0,
            t_ref,
            s_ref,
            h_eps,
            vertical_diffusivity,
            barotropic_substeps,
            barotropic_damping,
            tracer_advection,
        )
        state = mom6_restart_to_cgrid_state(restart, mask, hgrid.periodic_x)
        model._check_ocean_shapes(*state)
        return model, state

    def forward(
        self,
        u_face: Tensor,
        v_face: Tensor,
        h: Tensor,
        T: Tensor,
        S: Tensor,
        eta: Tensor,
        dt: Tensor,
        viscosity: Tensor,
        diffusivity: Tensor,
        drag: Tensor,
        alpha: Tensor,
        beta: Tensor,
        gravity: Tensor,
    ) -> CGridOceanState:
        """Advance one explicit timestep and return ``(u_face, v_face, h, T, S, eta)``."""

        return self._forward_impl(
            u_face,
            v_face,
            h,
            T,
            S,
            eta,
            dt,
            viscosity,
            diffusivity,
            drag,
            alpha,
            beta,
            gravity,
            None,
        )

    def forward_mixed(
        self,
        u_face: Tensor,
        v_face: Tensor,
        h: Tensor,
        T: Tensor,
        S: Tensor,
        eta: Tensor,
        dt: Tensor,
        viscosity: Tensor,
        diffusivity: Tensor,
        drag: Tensor,
        alpha: Tensor,
        beta: Tensor,
        gravity: Tensor,
        K_u: Tensor,
        K_v: Tensor,
        K_T: Tensor,
        K_S: Tensor,
    ) -> CGridOceanState:
        """Advance one timestep using prescribed vertical mixing coefficients."""

        return self._forward_impl(
            u_face,
            v_face,
            h,
            T,
            S,
            eta,
            dt,
            viscosity,
            diffusivity,
            drag,
            alpha,
            beta,
            gravity,
            (K_u, K_v, K_T, K_S),
        )

    def _forward_impl(
        self,
        u_face: Tensor,
        v_face: Tensor,
        h: Tensor,
        T: Tensor,
        S: Tensor,
        eta: Tensor,
        dt: Tensor,
        viscosity: Tensor,
        diffusivity: Tensor,
        drag: Tensor,
        alpha: Tensor,
        beta: Tensor,
        gravity: Tensor,
        vertical_mixing: CGridVerticalMixing | None,
    ) -> CGridOceanState:
        self._check_ocean_shapes(u_face, v_face, h, T, S, eta)
        wet_mask = self._runtime_wet_mask(h)
        cgrid = self._runtime_cgrid()
        wet = wet_mask.to(dtype=h.dtype, device=h.device)
        if vertical_mixing is not None:
            self._check_vertical_mixing_shapes(vertical_mixing, h)

        T_wet = T * wet
        S_wet = S * wet
        if self.barotropic_substeps == 1:
            surface_pressure_gravity = gravity
        else:
            surface_pressure_gravity = torch.zeros((), dtype=u_face.dtype, device=u_face.device)
        du, dv = cgrid_momentum_tendency(u_face, v_face, eta, self.coriolis, drag, surface_pressure_gravity, cgrid, wet)

        pressure = masked_hydrostatic_pressure_accel(
            T_wet,
            S_wet,
            h,
            wet,
            alpha,
            beta,
            gravity,
            self.rho0,
            self.t_ref,
            self.s_ref,
        )
        du = du - self._pressure_gradient_u(pressure, cgrid, wet)
        dv = dv - self._pressure_gradient_v(pressure, cgrid, wet)
        u_wet = cell_to_u(torch.ones_like(h), wet, self.periodic_x)
        v_wet = cell_to_v(torch.ones_like(h), wet)
        v_cell = 0.5 * (v_face[..., 0:-1, :] + v_face[..., 1:, :])
        du = du + viscosity * cgrid_laplacian(u_face, cgrid, u_wet)
        dv = dv + viscosity * cell_to_v(cgrid_laplacian(v_cell, cgrid, wet), wet)

        h_u = cell_to_u(h, wet, self.periodic_x)
        h_v = cell_to_v(h, wet)

        u_new = u_face + dt * du
        v_new = v_face + dt * dv
        if vertical_mixing is None:
            if self.vertical_diffusivity != 0.0:
                K_u = constant_vertical_diffusivity_interface(u_face, self.vertical_diffusivity)
                K_v = constant_vertical_diffusivity_interface(v_face, self.vertical_diffusivity)
                u_new = masked_implicit_vertical_diffusion(u_new, h_u, u_wet, K_u, dt, self.h_eps)
                v_new = masked_implicit_vertical_diffusion(v_new, h_v, v_wet, K_v, dt, self.h_eps)
        else:
            K_u, K_v, _, _ = vertical_mixing
            u_new = masked_implicit_vertical_diffusion(u_new, h_u, u_wet, K_u, dt, self.h_eps)
            v_new = masked_implicit_vertical_diffusion(v_new, h_v, v_wet, K_v, dt, self.h_eps)
        one = torch.ones_like(h)
        u_new = u_new * cell_to_u(one, wet, self.periodic_x)
        v_new = v_new * cell_to_v(one, wet)
        u_transport = u_new
        v_transport = v_new

        if self.barotropic_substeps == 1:
            eta_new = cgrid_advance_eta(eta, u_new, v_new, h, cgrid, dt, wet)
            self._last_barotropic_transport = None
            self._last_transport_velocity = None
        else:
            wet_column = (wet.sum(dim=0) > 0.0).to(dtype=h.dtype, device=h.device)
            depth_t = torch.sum(h * wet, dim=0)
            u_bar0, v_bar0, u_prime, v_prime, depth_u, depth_v = cgrid_baroclinic_velocity_anomaly(
                u_new,
                v_new,
                h,
                cgrid,
                wet,
                self.h_eps,
            )
            eta_new = eta * wet_column
            u_bar, v_bar, eta_new, uhbt_mean, vhbt_mean = cgrid_barotropic_subcycle(
                u_bar0,
                v_bar0,
                eta_new,
                depth_t,
                cgrid,
                dt,
                gravity,
                self.barotropic_substeps,
                self.barotropic_damping,
                wet_column,
            )
            u_new = (u_prime + u_bar.unsqueeze(0)) * cell_to_u(one, wet, self.periodic_x)
            v_new = (v_prime + v_bar.unsqueeze(0)) * cell_to_v(one, wet)
            u_transport, v_transport = cgrid_transport_consistent_velocity(
                uhbt_mean,
                vhbt_mean,
                u_prime,
                v_prime,
                depth_u,
                depth_v,
                wet,
                self.periodic_x,
                self.h_eps,
            )
            self._last_barotropic_transport = (uhbt_mean, vhbt_mean)
            self._last_transport_velocity = (u_transport, v_transport)

        if self.tracer_advection == "plm":
            T_tendency = -cgrid_tracer_flux_divergence_plm(T_wet, u_transport, v_transport, h, cgrid, self.h_eps, wet)
            S_tendency = -cgrid_tracer_flux_divergence_plm(S_wet, u_transport, v_transport, h, cgrid, self.h_eps, wet)
        else:
            T_tendency = -cgrid_tracer_flux_divergence(T_wet, u_transport, v_transport, h, cgrid, self.h_eps, wet)
            S_tendency = -cgrid_tracer_flux_divergence(S_wet, u_transport, v_transport, h, cgrid, self.h_eps, wet)
        T_tendency = T_tendency + diffusivity * cgrid_laplacian(T_wet, cgrid, wet)
        S_tendency = S_tendency + diffusivity * cgrid_laplacian(S_wet, cgrid, wet)

        T_new = (T_wet + dt * T_tendency) * wet
        S_new = (S_wet + dt * S_tendency) * wet
        if vertical_mixing is None:
            if self.vertical_diffusivity != 0.0:
                K_T = constant_vertical_diffusivity_interface(T_wet, self.vertical_diffusivity)
                K_S = constant_vertical_diffusivity_interface(S_wet, self.vertical_diffusivity)
                T_new = masked_implicit_vertical_diffusion(T_new, h, wet, K_T, dt, self.h_eps)
                S_new = masked_implicit_vertical_diffusion(S_new, h, wet, K_S, dt, self.h_eps)
        else:
            _, _, K_T, K_S = vertical_mixing
            T_new = masked_implicit_vertical_diffusion(T_new, h, wet, K_T, dt, self.h_eps)
            S_new = masked_implicit_vertical_diffusion(S_new, h, wet, K_S, dt, self.h_eps)
        return u_new, v_new, h, T_new, S_new, eta_new

    def forward_forced(
        self,
        u_face: Tensor,
        v_face: Tensor,
        h: Tensor,
        T: Tensor,
        S: Tensor,
        eta: Tensor,
        dt: Tensor,
        viscosity: Tensor,
        diffusivity: Tensor,
        drag: Tensor,
        alpha: Tensor,
        beta: Tensor,
        gravity: Tensor,
        tau_x: Tensor,
        tau_y: Tensor,
        heat_flux: Tensor,
        salt_flux: Tensor,
    ) -> CGridOceanState:
        """Apply surface forcing, then advance one native C-grid ocean step."""

        wet_mask = self._runtime_wet_mask(h)
        forced = apply_cgrid_surface_forcing(
            (u_face, v_face, h, T, S, eta),
            dt,
            wet_mask,
            self.rho0,
            self.h_eps,
            self.periodic_x,
            tau_x,
            tau_y,
            heat_flux,
            salt_flux,
        )
        return self(*forced, dt, viscosity, diffusivity, drag, alpha, beta, gravity)

    def forward_forced_mixed(
        self,
        u_face: Tensor,
        v_face: Tensor,
        h: Tensor,
        T: Tensor,
        S: Tensor,
        eta: Tensor,
        dt: Tensor,
        viscosity: Tensor,
        diffusivity: Tensor,
        drag: Tensor,
        alpha: Tensor,
        beta: Tensor,
        gravity: Tensor,
        tau_x: Tensor,
        tau_y: Tensor,
        heat_flux: Tensor,
        salt_flux: Tensor,
        K_u: Tensor,
        K_v: Tensor,
        K_T: Tensor,
        K_S: Tensor,
    ) -> CGridOceanState:
        """Apply surface forcing, then advance with prescribed vertical mixing."""

        wet_mask = self._runtime_wet_mask(h)
        forced = apply_cgrid_surface_forcing(
            (u_face, v_face, h, T, S, eta),
            dt,
            wet_mask,
            self.rho0,
            self.h_eps,
            self.periodic_x,
            tau_x,
            tau_y,
            heat_flux,
            salt_flux,
        )
        return self.forward_mixed(*forced, dt, viscosity, diffusivity, drag, alpha, beta, gravity, K_u, K_v, K_T, K_S)

    def forward_forced_atmos(
        self,
        u_face: Tensor,
        v_face: Tensor,
        h: Tensor,
        T: Tensor,
        S: Tensor,
        eta: Tensor,
        dt: Tensor,
        viscosity: Tensor,
        diffusivity: Tensor,
        drag: Tensor,
        alpha: Tensor,
        beta: Tensor,
        gravity: Tensor,
        u10: Tensor,
        v10: Tensor,
        t_air: Tensor,
        q_air: Tensor,
        p_air: Tensor,
        sw_down: Tensor,
        lw_down: Tensor,
        precip: Tensor,
    ) -> CGridOceanState:
        """Apply atmospheric forcing, then advance one native C-grid ocean step."""

        sst_kelvin = T[0, ...] + 273.15
        tau_x, tau_y, heat_flux, salt_flux = coare_like_surface_fluxes(
            (u10, v10, t_air, q_air, p_air, sw_down, lw_down, precip),
            sst_kelvin,
            CoareLikeConfig(salinity_reference=self.s_ref),
        )
        return self.forward_forced(
            u_face,
            v_face,
            h,
            T,
            S,
            eta,
            dt,
            viscosity,
            diffusivity,
            drag,
            alpha,
            beta,
            gravity,
            tau_x,
            tau_y,
            heat_flux,
            salt_flux,
        )

    def forward_forced_atmos_mixed(
        self,
        u_face: Tensor,
        v_face: Tensor,
        h: Tensor,
        T: Tensor,
        S: Tensor,
        eta: Tensor,
        dt: Tensor,
        viscosity: Tensor,
        diffusivity: Tensor,
        drag: Tensor,
        alpha: Tensor,
        beta: Tensor,
        gravity: Tensor,
        u10: Tensor,
        v10: Tensor,
        t_air: Tensor,
        q_air: Tensor,
        p_air: Tensor,
        sw_down: Tensor,
        lw_down: Tensor,
        precip: Tensor,
        K_u: Tensor,
        K_v: Tensor,
        K_T: Tensor,
        K_S: Tensor,
    ) -> CGridOceanState:
        """Apply atmospheric forcing, then advance with prescribed vertical mixing."""

        sst_kelvin = T[0, ...] + 273.15
        tau_x, tau_y, heat_flux, salt_flux = coare_like_surface_fluxes(
            (u10, v10, t_air, q_air, p_air, sw_down, lw_down, precip),
            sst_kelvin,
            CoareLikeConfig(salinity_reference=self.s_ref),
        )
        return self.forward_forced_mixed(
            u_face,
            v_face,
            h,
            T,
            S,
            eta,
            dt,
            viscosity,
            diffusivity,
            drag,
            alpha,
            beta,
            gravity,
            tau_x,
            tau_y,
            heat_flux,
            salt_flux,
            K_u,
            K_v,
            K_T,
            K_S,
        )

    def _pressure_gradient_u(self, pressure: Tensor, cgrid: StructuredCGrid, wet_mask: Tensor) -> Tensor:
        return cell_gradient_to_u(pressure, cgrid.dx_u, wet_mask, cgrid.periodic_x)

    def _pressure_gradient_v(self, pressure: Tensor, cgrid: StructuredCGrid, wet_mask: Tensor) -> Tensor:
        return cell_gradient_to_v(pressure, cgrid.dy_v, wet_mask)

    def _check_vertical_mixing_shapes(self, vertical_mixing: CGridVerticalMixing, h: Tensor) -> None:
        K_u, K_v, K_T, K_S = vertical_mixing
        if K_u.shape != (h.size(0) + 1, h.size(1), h.size(2)):
            raise RuntimeError("K_u shape must be (nz + 1, ny, nx)")
        if K_v.shape != (h.size(0) + 1, h.size(1) + 1, h.size(2)):
            raise RuntimeError("K_v shape must be (nz + 1, ny + 1, nx)")
        if K_T.shape != (h.size(0) + 1, h.size(1), h.size(2)):
            raise RuntimeError("K_T shape must be (nz + 1, ny, nx)")
        if K_S.shape != (h.size(0) + 1, h.size(1), h.size(2)):
            raise RuntimeError("K_S shape must be (nz + 1, ny, nx)")

    def _check_ocean_shapes(self, u_face: Tensor, v_face: Tensor, h: Tensor, T: Tensor, S: Tensor, eta: Tensor) -> None:
        self._check_shapes(u_face, v_face, h, eta)
        if T.shape != h.shape:
            raise RuntimeError("T shape must match h shape")
        if S.shape != h.shape:
            raise RuntimeError("S shape must match h shape")
