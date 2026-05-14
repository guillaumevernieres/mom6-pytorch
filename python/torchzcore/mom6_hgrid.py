from __future__ import annotations

from pathlib import Path
from typing import NamedTuple

import torch
from torch import Tensor

from .cgrid import StructuredCGrid, cell_to_u, cell_to_v, cgrid_u_face_to_cell, cgrid_v_face_to_cell, structured_cgrid


class Mom6HGrid(NamedTuple):
    """MOM6/FRE horizontal supergrid tensors with model-cell area."""

    x: Tensor
    y: Tensor
    area: Tensor
    dx: Tensor
    dy: Tensor
    angle_dx: Tensor
    periodic_x: bool = True


class Mom6Topog(NamedTuple):
    """MOM6/FRE topography at tracer-cell centers."""

    depth: Tensor


class Mom6Restart(NamedTuple):
    """MOM6/FRE restart tensors needed for a C-grid ocean state."""

    u: Tensor
    v: Tensor
    h: Tensor
    T: Tensor
    S: Tensor
    eta: Tensor
    interface: Tensor
    layer: Tensor
    time: Tensor


def load_mom6_hgrid(
    path: str | Path,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str | None = None,
    periodic_x: bool = True,
) -> Mom6HGrid:
    """Load a MOM6/FRE ``ocean_hgrid.nc`` file into torch tensors."""

    try:
        from netCDF4 import Dataset
    except ImportError as exc:
        raise ImportError("load_mom6_hgrid requires the optional netCDF4 dependency") from exc

    dev = torch.device("cpu") if device is None else torch.device(device)
    required = ("x", "y", "area", "dx", "dy", "angle_dx")
    with Dataset(path) as dataset:
        missing = [name for name in required if name not in dataset.variables]
        if missing:
            raise ValueError(f"MOM6 hgrid is missing required variables: {', '.join(missing)}")
        tensors = {
            name: torch.as_tensor(dataset.variables[name][:], dtype=dtype, device=dev)
            for name in required
        }

    hgrid = Mom6HGrid(
        tensors["x"],
        tensors["y"],
        _coarsen_supergrid_area(tensors["area"]),
        tensors["dx"],
        tensors["dy"],
        tensors["angle_dx"],
        periodic_x,
    )
    _validate_hgrid(hgrid)
    return hgrid


def load_mom6_topog(
    path: str | Path,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str | None = None,
) -> Mom6Topog:
    """Load a MOM6/FRE ``ocean_topog.nc`` file with ``depth(ny, nx)``."""

    try:
        from netCDF4 import Dataset
    except ImportError as exc:
        raise ImportError("load_mom6_topog requires the optional netCDF4 dependency") from exc

    dev = torch.device("cpu") if device is None else torch.device(device)
    with Dataset(path) as dataset:
        if "depth" not in dataset.variables:
            raise ValueError("MOM6 topography is missing required variable: depth")
        depth = torch.as_tensor(dataset.variables["depth"][:], dtype=dtype, device=dev)

    topog = Mom6Topog(depth)
    _validate_topog(topog)
    return topog


def load_mom6_restart(
    path: str | Path,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str | None = None,
    time_index: int = 0,
) -> Mom6Restart:
    """Load MOM6/FRE ``MOM.res.nc`` tensors into a restart container."""

    try:
        from netCDF4 import Dataset
    except ImportError as exc:
        raise ImportError("load_mom6_restart requires the optional netCDF4 dependency") from exc

    dev = torch.device("cpu") if device is None else torch.device(device)
    required = ("u", "v", "h", "Temp", "Salt", "Interface", "Layer")
    with Dataset(path) as dataset:
        missing = [name for name in required if name not in dataset.variables]
        if "sfc" not in dataset.variables and "ave_ssh" not in dataset.variables:
            missing.append("sfc or ave_ssh")
        if missing:
            raise ValueError(f"MOM6 restart is missing required variables: {', '.join(missing)}")
        eta_name = "sfc" if "sfc" in dataset.variables else "ave_ssh"
        time = (
            torch.as_tensor(dataset.variables["Time"][time_index], dtype=dtype, device=dev)
            if "Time" in dataset.variables
            else torch.zeros((), dtype=dtype, device=dev)
        )
        restart = Mom6Restart(
            torch.as_tensor(dataset.variables["u"][time_index], dtype=dtype, device=dev),
            torch.as_tensor(dataset.variables["v"][time_index], dtype=dtype, device=dev),
            torch.as_tensor(dataset.variables["h"][time_index], dtype=dtype, device=dev),
            torch.as_tensor(dataset.variables["Temp"][time_index], dtype=dtype, device=dev),
            torch.as_tensor(dataset.variables["Salt"][time_index], dtype=dtype, device=dev),
            torch.as_tensor(dataset.variables[eta_name][time_index], dtype=dtype, device=dev),
            torch.as_tensor(dataset.variables["Interface"][:], dtype=dtype, device=dev),
            torch.as_tensor(dataset.variables["Layer"][:], dtype=dtype, device=dev),
            time,
        )
    _validate_restart(restart)
    return restart


def mom6_restart_to_cgrid_state(
    restart: Mom6Restart,
    wet_mask: Tensor | None = None,
    periodic_x: bool = True,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Return ``(u_face, v_face, h, T, S, eta)`` from a MOM6 restart."""

    u_face = restart.u
    v_face = torch.cat((torch.zeros_like(restart.v[:, 0:1, :]), restart.v), dim=1)
    h = restart.h
    T = restart.T
    S = restart.S
    eta = restart.eta
    if wet_mask is None:
        return u_face, v_face, h, T, S, eta

    wet = wet_mask.to(dtype=h.dtype, device=h.device)
    surface_wet = (wet.sum(dim=0) > 0.0).to(dtype=h.dtype, device=h.device)
    u_wet = cell_to_u(torch.ones_like(wet), wet, periodic_x)
    v_wet = cell_to_v(torch.ones_like(wet), wet)
    return u_face * u_wet, v_face * v_wet, h, T * wet, S * wet, eta * surface_wet


def mom6_hgrid_coriolis(
    hgrid: Mom6HGrid,
    omega: float = 7.2921159e-5,
) -> Tensor:
    """Return cell-centered Coriolis from native MOM6 hgrid latitude."""

    lat_center = 0.25 * (
        hgrid.y[0:-2:2, 0:-2:2]
        + hgrid.y[2::2, 0:-2:2]
        + hgrid.y[0:-2:2, 2::2]
        + hgrid.y[2::2, 2::2]
    )
    return 2.0 * omega * torch.sin(lat_center * (torch.pi / 180.0))


def mom6_hgrid_to_structured_cgrid(hgrid: Mom6HGrid) -> StructuredCGrid:
    """Convert a native MOM6 supergrid to the model-cell C-grid metric layout."""

    dx_cell = hgrid.dx[1::2, 0::2] + hgrid.dx[1::2, 1::2]
    dy_cell = hgrid.dy[0::2, 1::2] + hgrid.dy[1::2, 1::2]

    if dx_cell.size(-1) == 1:
        dx_u = dx_cell
    elif hgrid.periodic_x:
        dx_u = 0.5 * (dx_cell + torch.roll(dx_cell, shifts=-1, dims=-1))
    else:
        inner_dx_u = 0.5 * (dx_cell[:, 0:-1] + dx_cell[:, 1:])
        dx_u = torch.cat((inner_dx_u, dx_cell[:, -1:]), dim=-1)

    dy_u = hgrid.dy[0::2, 2::2] + hgrid.dy[1::2, 2::2]
    # Tripolar/bipolar grids can have dy_u == 0 at the north-fold seam.  Those
    # faces are always masked, but structured_cgrid requires strictly positive
    # metrics.  Clamp to a small positive floor so the validation passes.
    dy_u = torch.clamp(dy_u, min=torch.finfo(dy_u.dtype).eps)
    dx_v = hgrid.dx[0::2, 0::2] + hgrid.dx[0::2, 1::2]
    if dy_cell.size(0) == 1:
        inner_dy_v = torch.empty_like(dy_cell[0:0, :])
    else:
        inner_dy_v = 0.5 * (dy_cell[0:-1, :] + dy_cell[1:, :])
    dy_v = torch.cat((dy_cell[0:1, :], inner_dy_v, dy_cell[-1:, :]), dim=0)
    dy_v = torch.clamp(dy_v, min=torch.finfo(dy_v.dtype).eps)
    return structured_cgrid(hgrid.area, dx_u, dy_u, dx_v, dy_v, hgrid.periodic_x)


def mom6_hgrid_cell_angle(hgrid: Mom6HGrid, degrees: bool = False) -> Tensor:
    """Return cell-centered grid-x angle from native MOM6 supergrid vertices."""

    angle = 0.25 * (
        hgrid.angle_dx[0:-2:2, 0:-2:2]
        + hgrid.angle_dx[2::2, 0:-2:2]
        + hgrid.angle_dx[0:-2:2, 2::2]
        + hgrid.angle_dx[2::2, 2::2]
    )
    if degrees:
        return angle
    return angle * (torch.pi / 180.0)


def grid_to_geographic_velocity(u: Tensor, v: Tensor, angle: Tensor) -> tuple[Tensor, Tensor]:
    """Rotate grid-relative velocity components to geographic east/north."""

    cos_angle = torch.cos(angle).to(dtype=u.dtype, device=u.device)
    sin_angle = torch.sin(angle).to(dtype=u.dtype, device=u.device)
    v_grid = v.to(dtype=u.dtype, device=u.device)
    u_east = u * cos_angle - v_grid * sin_angle
    v_north = u * sin_angle + v_grid * cos_angle
    return u_east, v_north


def geographic_to_grid_velocity(u_east: Tensor, v_north: Tensor, angle: Tensor) -> tuple[Tensor, Tensor]:
    """Rotate geographic east/north velocity components to grid-relative components."""

    cos_angle = torch.cos(angle).to(dtype=u_east.dtype, device=u_east.device)
    sin_angle = torch.sin(angle).to(dtype=u_east.dtype, device=u_east.device)
    v_geo = v_north.to(dtype=u_east.dtype, device=u_east.device)
    u = u_east * cos_angle + v_geo * sin_angle
    v = -u_east * sin_angle + v_geo * cos_angle
    return u, v


def state_grid_to_geographic_velocity(state: tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor], angle: Tensor) -> tuple[Tensor, Tensor]:
    """Return geographic east/north velocity diagnostics from a C-grid ocean state."""

    u_face, v_face, _, _, _, _ = state
    u_cell = cgrid_u_face_to_cell(u_face)
    v_cell = cgrid_v_face_to_cell(v_face)
    return grid_to_geographic_velocity(u_cell, v_cell, angle)


def surface_geographic_speed(state: tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor], angle: Tensor) -> Tensor:
    """Return surface speed from geographic east/north diagnostic velocities."""

    u_east, v_north = state_grid_to_geographic_velocity(state, angle)
    return torch.sqrt(u_east[0].square() + v_north[0].square())


def state_with_geographic_velocity(
    state: tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor],
    angle: Tensor,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Return a diagnostic state tuple with geographic velocity components."""

    _, _, h, T, S, eta = state
    u_east, v_north = state_grid_to_geographic_velocity(state, angle)
    return u_east, v_north, h, T, S, eta


def _validate_hgrid(hgrid: Mom6HGrid) -> None:
    for name, tensor in (
        ("x", hgrid.x),
        ("y", hgrid.y),
        ("area", hgrid.area),
        ("dx", hgrid.dx),
        ("dy", hgrid.dy),
        ("angle_dx", hgrid.angle_dx),
    ):
        if tensor.dim() != 2:
            raise ValueError(f"{name} must be a 2D tensor")
        if tensor.numel() == 0:
            raise ValueError(f"{name} must not be empty")
        if not torch.isfinite(tensor).all():
            raise ValueError(f"{name} must be finite")

    ny, nx = hgrid.area.shape
    if hgrid.x.shape != (2 * ny + 1, 2 * nx + 1):
        raise ValueError("x shape must be (2 * ny + 1, 2 * nx + 1)")
    if hgrid.y.shape != hgrid.x.shape:
        raise ValueError("y shape must match x shape")
    if hgrid.angle_dx.shape != hgrid.x.shape:
        raise ValueError("angle_dx shape must match x shape")
    if hgrid.dx.shape != (2 * ny + 1, 2 * nx):
        raise ValueError("dx shape must be (2 * ny + 1, 2 * nx)")
    if hgrid.dy.shape != (2 * ny, 2 * nx + 1):
        raise ValueError("dy shape must be (2 * ny, 2 * nx + 1)")
    if not torch.all(hgrid.area > 0.0):
        raise ValueError("area must be positive")
    if not torch.all(hgrid.dx > 0.0):
        raise ValueError("dx must be positive")
    if not torch.all(hgrid.dy >= 0.0):
        raise ValueError("dy must be nonnegative")


def _coarsen_supergrid_area(area: Tensor) -> Tensor:
    if area.dim() != 2:
        raise ValueError("area must be a 2D tensor")
    if area.size(0) % 2 != 0 or area.size(1) % 2 != 0:
        raise ValueError("area shape must be even supergrid dimensions")
    return area[0::2, 0::2] + area[1::2, 0::2] + area[0::2, 1::2] + area[1::2, 1::2]


def _validate_topog(topog: Mom6Topog) -> None:
    if topog.depth.dim() != 2:
        raise ValueError("depth must be a 2D tensor")
    if topog.depth.numel() == 0:
        raise ValueError("depth must not be empty")
    if not torch.isfinite(topog.depth).all():
        raise ValueError("depth must be finite")
    if not torch.all(topog.depth >= 0.0):
        raise ValueError("depth must be nonnegative")


def _validate_restart(restart: Mom6Restart) -> None:
    for name, tensor in (
        ("u", restart.u),
        ("v", restart.v),
        ("h", restart.h),
        ("T", restart.T),
        ("S", restart.S),
        ("eta", restart.eta),
        ("interface", restart.interface),
        ("layer", restart.layer),
        ("time", restart.time),
    ):
        if tensor.numel() == 0:
            raise ValueError(f"{name} must not be empty")
        if not torch.isfinite(tensor).all():
            raise ValueError(f"{name} must be finite")

    if restart.h.dim() != 3:
        raise ValueError("h must have shape (nz, ny, nx)")
    if restart.u.shape != restart.h.shape:
        raise ValueError("u shape must match h shape")
    if restart.v.shape != restart.h.shape:
        raise ValueError("v shape must match h shape before C-grid padding")
    if restart.T.shape != restart.h.shape:
        raise ValueError("Temp shape must match h shape")
    if restart.S.shape != restart.h.shape:
        raise ValueError("Salt shape must match h shape")
    if restart.eta.shape != restart.h.shape[1:]:
        raise ValueError("eta shape must be (ny, nx)")
    if restart.interface.dim() != 1 or restart.interface.numel() != restart.h.size(0) + 1:
        raise ValueError("Interface must have length nz + 1")
    if restart.layer.dim() != 1 or restart.layer.numel() != restart.h.size(0):
        raise ValueError("Layer must have length nz")
