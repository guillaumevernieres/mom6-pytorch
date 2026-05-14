from __future__ import annotations

from typing import Callable, NamedTuple, Sequence

import torch
from torch import Tensor, nn

from .autodiff import CGridOceanParams, CGridOceanState
from .bulk_forcing import CoareLikeConfig, coare_like_surface_fluxes
from .cgrid import (
    StructuredCGrid,
    cell_to_u,
    cell_to_v,
    cgrid_baroclinic_transport_residual,
    cgrid_baroclinic_velocity_anomaly,
    cgrid_barotropic_cfl,
    cgrid_barotropic_transport_residual,
    cgrid_depth_mean_velocity,
    cgrid_u_face_to_cell,
    cgrid_v_face_to_cell,
    structured_cgrid,
)
from .cgrid_core import CGridForcing, CGridVerticalMixing
from .cgrid_core import CGridAtmosphericForcing
from .validation import cgrid_dry_state_max_abs, cgrid_tracer_mass

VerticalMixingProvider = Callable[[nn.Module, CGridOceanState, CGridOceanParams, CGridForcing | None, int], CGridVerticalMixing]


class CGridRunResult(NamedTuple):
    """Final state and sampled diagnostics from a C-grid ocean run."""

    state: CGridOceanState
    diagnostics: tuple[dict[str, Tensor], ...]


def _runtime_cgrid(model: nn.Module) -> StructuredCGrid:
    return structured_cgrid(model.area_t, model.dx_u, model.dy_u, model.dx_v, model.dy_v, model.periodic_x)  # type: ignore[attr-defined]


def _runtime_wet_mask(model: nn.Module, h: Tensor) -> Tensor:
    wet_mask = model.wet_mask  # type: ignore[attr-defined]
    if wet_mask.numel() == 0:
        return torch.ones_like(h)
    return wet_mask.to(dtype=h.dtype, device=h.device)


def cgrid_horizontal_cfl(
    state: CGridOceanState,
    cgrid: StructuredCGrid,
    dt: Tensor,
    wet_mask: Tensor | None = None,
) -> Tensor:
    """Return a conservative max horizontal CFL estimate for C-grid face velocities."""

    u_face, v_face, h, _, _, _ = state
    wet = torch.ones_like(h) if wet_mask is None else wet_mask.to(dtype=h.dtype, device=h.device)
    u_wet = cell_to_u(torch.ones_like(wet), wet, cgrid.periodic_x)
    v_wet = cell_to_v(torch.ones_like(wet), wet)
    dx_u = cgrid.dx_u.to(dtype=h.dtype, device=h.device)
    dy_v = cgrid.dy_v.to(dtype=h.dtype, device=h.device)
    u_cfl = torch.max(torch.abs(u_face) * dt / dx_u.unsqueeze(0) * u_wet)
    v_cfl = torch.max(torch.abs(v_face) * dt / dy_v.unsqueeze(0) * v_wet)
    return torch.maximum(u_cfl, v_cfl)


def cgrid_vertical_mixing_cfl(
    h: Tensor,
    dt: Tensor,
    vertical_mixing: CGridVerticalMixing | None,
    wet_mask: Tensor | None = None,
    h_eps: float = 1.0e-6,
) -> Tensor:
    """Return a conservative explicit vertical mixing CFL estimate."""

    if vertical_mixing is None:
        return torch.zeros((), dtype=h.dtype, device=h.device)
    wet = torch.ones_like(h) if wet_mask is None else wet_mask.to(dtype=h.dtype, device=h.device)
    h_wet = h * wet
    wet_count = torch.sum(wet)
    min_h = torch.min(torch.where(wet > 0.0, h_wet, torch.full_like(h_wet, torch.inf)))
    max_k = torch.zeros((), dtype=h.dtype, device=h.device)
    for tensor in vertical_mixing:
        max_k = torch.maximum(max_k, torch.max(tensor.to(dtype=h.dtype, device=h.device)))
    cfl = max_k * dt / (min_h + h_eps).square()
    return torch.where(wet_count > 0.0, cfl, torch.zeros_like(cfl))


def cgrid_state_diagnostics(
    state: CGridOceanState,
    cgrid: StructuredCGrid,
    wet_mask: Tensor | None = None,
    dt: Tensor | None = None,
    gravity: Tensor | None = None,
    barotropic_substeps: int = 1,
    step: int = 0,
    vertical_mixing: CGridVerticalMixing | None = None,
    tracer_advection: str | None = None,
    barotropic_transport: tuple[Tensor, Tensor] | None = None,
    transport_velocity: tuple[Tensor, Tensor] | None = None,
) -> dict[str, Tensor]:
    """Return scalar diagnostics for a C-grid ocean state."""

    u_face, v_face, h, T, S, eta = state
    wet = torch.ones_like(h) if wet_mask is None else wet_mask.to(dtype=h.dtype, device=h.device)
    wet_column = (wet.sum(dim=0) > 0.0).to(dtype=h.dtype, device=h.device)
    u_cell = cgrid_u_face_to_cell(u_face, cgrid.periodic_x)
    v_cell = cgrid_v_face_to_cell(v_face)
    speed = torch.sqrt(u_cell.square() + v_cell.square()) * wet
    wet_count = torch.clamp(torch.sum(wet), min=torch.ones((), dtype=h.dtype, device=h.device))
    diagnostics = {
        "step": torch.tensor(step, dtype=torch.int64, device=h.device),
        "max_speed": torch.max(speed),
        "max_abs_eta": torch.max(torch.abs(eta * wet_column)),
        "T_min": torch.min(torch.where(wet > 0.0, T, torch.full_like(T, torch.inf))),
        "T_max": torch.max(torch.where(wet > 0.0, T, torch.full_like(T, -torch.inf))),
        "S_min": torch.min(torch.where(wet > 0.0, S, torch.full_like(S, torch.inf))),
        "S_max": torch.max(torch.where(wet > 0.0, S, torch.full_like(S, -torch.inf))),
        "T_mean": torch.sum(T * wet) / wet_count,
        "S_mean": torch.sum(S * wet) / wet_count,
        "T_mass": cgrid_tracer_mass(T, h, cgrid.area_t, wet),
        "S_mass": cgrid_tracer_mass(S, h, cgrid.area_t, wet),
        "eta_volume": torch.sum(eta * wet_column * cgrid.area_t.to(dtype=h.dtype, device=h.device)),
        "dry_state_max_abs": cgrid_dry_state_max_abs(state, wet, cgrid.periodic_x),
    }
    if tracer_advection is not None:
        diagnostics["tracer_advection_code"] = torch.tensor(1 if tracer_advection == "plm" else 0, dtype=torch.int64, device=h.device)
    u_bar, v_bar, _, _ = cgrid_depth_mean_velocity(u_face, v_face, h, cgrid, wet)
    _, _, u_prime, v_prime, _, _ = cgrid_baroclinic_velocity_anomaly(u_face, v_face, h, cgrid, wet)
    diagnostics["barotropic_substeps"] = torch.tensor(barotropic_substeps, dtype=torch.int64, device=h.device)
    diagnostics["u_bar_max"] = torch.max(torch.abs(u_bar))
    diagnostics["v_bar_max"] = torch.max(torch.abs(v_bar))
    diagnostics["baroclinic_transport_residual"] = cgrid_baroclinic_transport_residual(u_prime, v_prime, h, cgrid, wet)
    if barotropic_transport is not None:
        uhbt_mean, vhbt_mean = barotropic_transport
        diagnostics["uhbt_mean_max"] = torch.max(torch.abs(uhbt_mean))
        diagnostics["vhbt_mean_max"] = torch.max(torch.abs(vhbt_mean))
        if transport_velocity is not None:
            diagnostics["barotropic_transport_residual"] = cgrid_barotropic_transport_residual(
                transport_velocity[0],
                transport_velocity[1],
                h,
                cgrid,
                uhbt_mean,
                vhbt_mean,
                wet,
            )
    if dt is not None:
        diagnostics["max_cfl"] = cgrid_horizontal_cfl(state, cgrid, dt, wet)
        if gravity is not None:
            diagnostics["barotropic_cfl"] = cgrid_barotropic_cfl(
                torch.sum(h * wet, dim=0),
                cgrid,
                dt,
                gravity,
                barotropic_substeps,
                wet_column,
            )
    if vertical_mixing is not None:
        kz_min = vertical_mixing[0].min()
        kz_max = vertical_mixing[0].max()
        kz_sum = torch.zeros((), dtype=vertical_mixing[0].dtype, device=vertical_mixing[0].device)
        kz_count = 0
        for tensor in vertical_mixing:
            kz_min = torch.minimum(kz_min, tensor.min())
            kz_max = torch.maximum(kz_max, tensor.max())
            kz_sum = kz_sum + tensor.sum()
            kz_count += tensor.numel()
        diagnostics["Kz_min"] = kz_min
        diagnostics["Kz_mean"] = kz_sum / float(kz_count)
        diagnostics["Kz_max"] = kz_max
        if dt is not None:
            diagnostics["vertical_mixing_cfl"] = cgrid_vertical_mixing_cfl(h, dt, vertical_mixing, wet)
    return diagnostics


def _is_forcing_tuple(forcing: object) -> bool:
    return isinstance(forcing, tuple) and len(forcing) == 8 and all(isinstance(item, Tensor) for item in forcing)


def _forcing_at(
    forcing: CGridAtmosphericForcing | Sequence[CGridAtmosphericForcing] | None,
    step: int,
) -> CGridAtmosphericForcing | None:
    if forcing is None:
        return None
    if _is_forcing_tuple(forcing):
        return forcing  # type: ignore[return-value]
    return forcing[step]  # type: ignore[index, return-value]


def _surface_fluxes_from_atmos(
    model: nn.Module,
    state: CGridOceanState,
    forcing: CGridAtmosphericForcing | None,
) -> CGridForcing | None:
    if forcing is None:
        return None
    s_ref = float(getattr(model, "s_ref", 35.0))
    sst_kelvin = state[3][0] + 273.15
    tau_x, tau_y, heat_flux, salt_flux = coare_like_surface_fluxes(
        forcing,
        sst_kelvin,
        CoareLikeConfig(salinity_reference=s_ref),
    )
    return (
        2.0e-2 * tau_x,
        2.0e-2 * tau_y,
        1.0e-7 * heat_flux,
        1.0e-7 * salt_flux,
    )


def _is_vertical_mixing_tuple(vertical_mixing: object) -> bool:
    return (
        isinstance(vertical_mixing, tuple)
        and len(vertical_mixing) == 4
        and all(isinstance(item, Tensor) for item in vertical_mixing)
    )


def _vertical_mixing_at(
    vertical_mixing: CGridVerticalMixing | Sequence[CGridVerticalMixing] | VerticalMixingProvider | None,
    model: nn.Module,
    state: CGridOceanState,
    params: CGridOceanParams,
    forcing: CGridForcing | None,
    step: int,
) -> CGridVerticalMixing | None:
    if vertical_mixing is None:
        return None
    if callable(vertical_mixing):
        return vertical_mixing(model, state, params, forcing, step)
    if _is_vertical_mixing_tuple(vertical_mixing):
        return vertical_mixing  # type: ignore[return-value]
    return vertical_mixing[step]  # type: ignore[index, return-value]


def run_cgrid_ocean(
    model: nn.Module,
    state: CGridOceanState,
    params: CGridOceanParams,
    steps: int,
    forcing: CGridAtmosphericForcing | Sequence[CGridAtmosphericForcing] | None = None,
    vertical_mixing: CGridVerticalMixing | Sequence[CGridVerticalMixing] | VerticalMixingProvider | None = None,
    diagnostic_interval: int = 1,
    stop_on_nonfinite: bool = True,
    max_cfl: float | None = None,
    max_barotropic_cfl: float | None = None,
    max_abs_eta: float | None = None,
    max_abs_tracer: float | None = None,
) -> CGridRunResult:
    """Run a C-grid ocean model with optional surface forcing and sampled diagnostics."""

    if steps < 0:
        raise ValueError("steps must be non-negative")
    if diagnostic_interval < 1:
        raise ValueError("diagnostic_interval must be at least one")
    if forcing is not None and not _is_forcing_tuple(forcing) and len(forcing) < steps:  # type: ignore[arg-type]
        raise ValueError("forcing sequence must contain at least one forcing tuple per step")
    if vertical_mixing is not None and not callable(vertical_mixing) and not _is_vertical_mixing_tuple(vertical_mixing) and len(vertical_mixing) < steps:  # type: ignore[arg-type]
        raise ValueError("vertical_mixing sequence must contain at least one mixing tuple per step")

    dt = params[0]
    current = state
    cgrid = _runtime_cgrid(model)
    wet = _runtime_wet_mask(model, current[2])
    initial_forcing = _forcing_at(forcing, 0) if steps > 0 else None
    initial_surface_flux = _surface_fluxes_from_atmos(model, current, initial_forcing)
    initial_vertical_mixing = _vertical_mixing_at(vertical_mixing, model, current, params, initial_surface_flux, 0) if steps > 0 else None
    barotropic_substeps = int(getattr(model, "barotropic_substeps", 1))
    tracer_advection = getattr(model, "tracer_advection", None)
    initial_barotropic_transport = None
    initial_transport_velocity = None
    diagnostics: list[dict[str, Tensor]] = [
        cgrid_state_diagnostics(
            current,
            cgrid,
            wet,
            dt,
            params[6],
            barotropic_substeps,
            step=0,
            vertical_mixing=initial_vertical_mixing,
            tracer_advection=tracer_advection,
            barotropic_transport=initial_barotropic_transport,
            transport_velocity=initial_transport_velocity,
        )
    ]

    for step in range(steps):
        current_forcing = _forcing_at(forcing, step)
        current_surface_flux = _surface_fluxes_from_atmos(model, current, current_forcing)
        current_vertical_mixing = _vertical_mixing_at(vertical_mixing, model, current, params, current_surface_flux, step)
        if current_surface_flux is None and current_vertical_mixing is None:
            current = model(*current, *params)  # type: ignore[misc]
        elif current_surface_flux is not None and current_vertical_mixing is None:
            current = model.forward_forced(*current, *params, *current_surface_flux)  # type: ignore[attr-defined]
        elif current_surface_flux is None and current_vertical_mixing is not None:
            current = model.forward_mixed(*current, *params, *current_vertical_mixing)  # type: ignore[attr-defined]
        else:
            current = model.forward_forced_mixed(*current, *params, *current_surface_flux, *current_vertical_mixing)  # type: ignore[attr-defined]
        barotropic_transport = getattr(model, "_last_barotropic_transport", None)
        transport_velocity = getattr(model, "_last_transport_velocity", None)

        next_forcing = _forcing_at(forcing, step + 1) if step + 1 < steps else current_forcing
        next_surface_flux = _surface_fluxes_from_atmos(model, current, next_forcing)
        if callable(vertical_mixing):
            next_vertical_mixing = _vertical_mixing_at(vertical_mixing, model, current, params, next_surface_flux, step + 1)
        elif step + 1 < steps:
            next_vertical_mixing = _vertical_mixing_at(vertical_mixing, model, current, params, next_surface_flux, step + 1)
        else:
            next_vertical_mixing = current_vertical_mixing
        record = cgrid_state_diagnostics(
            current,
            cgrid,
            wet,
            dt,
            params[6],
            barotropic_substeps,
            step=step + 1,
            vertical_mixing=next_vertical_mixing,
            tracer_advection=tracer_advection,
            barotropic_transport=barotropic_transport,
            transport_velocity=transport_velocity,
        )
        should_sample = (step + 1) % diagnostic_interval == 0 or step + 1 == steps
        if should_sample:
            diagnostics.append(record)
        if stop_on_nonfinite and not all(torch.isfinite(tensor).all() for tensor in current):
            raise FloatingPointError(f"non-finite state after step {step + 1}")
        if max_cfl is not None and record["max_cfl"].item() > max_cfl:
            raise FloatingPointError(f"max CFL exceeded {max_cfl} after step {step + 1}")
        if max_barotropic_cfl is not None and "barotropic_cfl" in record and record["barotropic_cfl"].item() > max_barotropic_cfl:
            raise FloatingPointError(f"barotropic CFL exceeded {max_barotropic_cfl} after step {step + 1}")
        if max_abs_eta is not None and record["max_abs_eta"].item() > max_abs_eta:
            raise FloatingPointError(f"max |eta| exceeded {max_abs_eta} after step {step + 1}")
        if max_abs_tracer is not None:
            tracer_bound = torch.maximum(torch.max(torch.abs(current[3])), torch.max(torch.abs(current[4])))
            if tracer_bound.item() > max_abs_tracer:
                raise FloatingPointError(f"max tracer magnitude exceeded {max_abs_tracer} after step {step + 1}")

    return CGridRunResult(current, tuple(diagnostics))
