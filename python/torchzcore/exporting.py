from __future__ import annotations

from typing import Tuple

import torch
from torch import Tensor, nn

from .autodiff import CGridOceanParams, CGridOceanState
from .cgrid import StructuredCGrid, regular_spherical_cgrid
from .metrics import global_latlon_grid


def example_cgrid(
    ny: int = 3,
    nx: int = 4,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str | None = None,
) -> StructuredCGrid:
    """Deterministic regular spherical C-grid for examples/tests."""

    dev = torch.device("cpu") if device is None else torch.device(device)
    longitude = torch.linspace(-2.0, 2.0, nx, dtype=dtype, device=dev)
    latitude = torch.linspace(30.0, 32.0, ny, dtype=dtype, device=dev)
    return regular_spherical_cgrid(longitude, latitude)


def example_cgrid_global(
    ny: int = 6,
    nx: int = 12,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str | None = None,
) -> Tuple[StructuredCGrid, Tensor]:
    """Deterministic global cyclic C-grid plus cell-centered Coriolis."""

    longitude, latitude = global_latlon_grid(ny, nx, dtype, device)
    cgrid = regular_spherical_cgrid(longitude, latitude, periodic_x=True)
    omega = 7.2921159e-5
    coriolis = 2.0 * omega * torch.sin(latitude[:, None] * torch.pi / 180.0) * torch.ones_like(cgrid.area_t)
    return cgrid, coriolis


def example_cgrid_ocean_state(
    shape: Tuple[int, int, int] = (3, 3, 4),
    dtype: torch.dtype = torch.float64,
    device: torch.device | str | None = None,
) -> CGridOceanState:
    """Deterministic C-grid ocean state for examples/tests."""

    dev = torch.device("cpu") if device is None else torch.device(device)
    nz, ny, nx = shape
    count = nz * ny * nx
    base = torch.arange(count, dtype=dtype, device=dev).reshape(shape)
    u_face = 1.0e-3 * torch.sin(base)
    v_count = nz * (ny + 1) * nx
    v_base = torch.arange(v_count, dtype=dtype, device=dev).reshape(nz, ny + 1, nx)
    v_face = 1.0e-3 * torch.cos(v_base)
    h = torch.full(shape, 4.0, dtype=dtype, device=dev) + 1.0e-3 * torch.remainder(base, 5.0)
    T = torch.full(shape, 10.0, dtype=dtype, device=dev) + 1.0e-2 * torch.sin(0.5 * base)
    S = torch.full(shape, 35.0, dtype=dtype, device=dev) + 1.0e-2 * torch.cos(0.25 * base)
    eta = 1.0e-4 * torch.sin(torch.arange(ny * nx, dtype=dtype, device=dev).reshape(ny, nx))
    return u_face, v_face, h, T, S, eta


def example_cgrid_ocean_params(
    dtype: torch.dtype = torch.float64,
    device: torch.device | str | None = None,
) -> CGridOceanParams:
    """Representative C-grid tensor parameters for examples/tests."""

    dev = torch.device("cpu") if device is None else torch.device(device)
    return (
        torch.tensor(0.03, dtype=dtype, device=dev),
        torch.tensor(8.0e-4, dtype=dtype, device=dev),
        torch.tensor(4.0e-4, dtype=dtype, device=dev),
        torch.tensor(1.0e-4, dtype=dtype, device=dev),
        torch.tensor(2.0e-4, dtype=dtype, device=dev),
        torch.tensor(8.0e-4, dtype=dtype, device=dev),
        torch.tensor(9.81, dtype=dtype, device=dev),
    )


def export_cgrid_ocean_core(model: nn.Module, state: CGridOceanState, params: CGridOceanParams):
    """Export one C-grid ocean timestep with the stable tensor tuple ABI."""

    if not hasattr(torch, "export") or not hasattr(torch.export, "export"):
        raise RuntimeError("torch.export.export is not available in this PyTorch installation")
    return torch.export.export(model, tuple(state) + tuple(params))
