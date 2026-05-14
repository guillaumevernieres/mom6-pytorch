from __future__ import annotations

from typing import Tuple

import torch
from torch import Tensor


def spherical_metric_tensors(
    longitude: Tensor,
    latitude: Tensor,
    radius: float = 6_371_000.0,
    degrees: bool = True,
) -> Tuple[Tensor, Tensor, Tensor]:
    """Return ``(dx, dy, area)`` cell-center spherical metrics.

    ``longitude`` and ``latitude`` are 1D regular grid coordinates. Returned
    tensors have shape ``(ny, nx)`` and are intended to broadcast over a leading
    vertical dimension.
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
        dlat = torch.ones((), dtype=lat.dtype, device=lat.device)
    else:
        dlat = torch.mean(torch.abs(lat[1:] - lat[:-1]))

    lat_south = torch.clamp(lat - 0.5 * dlat, min=-0.5 * torch.pi, max=0.5 * torch.pi)
    lat_north = torch.clamp(lat + 0.5 * dlat, min=-0.5 * torch.pi, max=0.5 * torch.pi)
    cos_lat = torch.clamp(torch.cos(lat), min=1.0e-6)
    dx_1d = radius * cos_lat * dlon
    dy_1d = torch.full_like(lat, radius * dlat)
    dx = dx_1d[:, None] * torch.ones_like(lon)[None, :]
    dy = dy_1d[:, None] * torch.ones_like(lon)[None, :]
    area_1d = radius * radius * dlon * (torch.sin(lat_north) - torch.sin(lat_south))
    area = area_1d[:, None] * torch.ones_like(lon)[None, :]
    return dx, dy, area


def global_latlon_grid(
    ny: int,
    nx: int,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str | None = None,
) -> Tuple[Tensor, Tensor]:
    """Return regular global longitude/latitude cell centers.

    Longitude covers 360 degrees without duplicating the endpoint. Latitude
    centers exclude the exact poles.
    """

    if ny < 1:
        raise ValueError("ny must be positive")
    if nx < 1:
        raise ValueError("nx must be positive")
    dev = torch.device("cpu") if device is None else torch.device(device)
    longitude = (torch.arange(nx, dtype=dtype, device=dev) + 0.5) * (360.0 / float(nx))
    latitude = -90.0 + (torch.arange(ny, dtype=dtype, device=dev) + 0.5) * (180.0 / float(ny))
    return longitude, latitude


def coriolis_parameter(
    longitude: Tensor,
    latitude: Tensor,
    omega: float = 7.2921159e-5,
    degrees: bool = True,
) -> Tensor:
    """Return 2D planetary Coriolis parameter ``2 * omega * sin(latitude)``."""

    if longitude.dim() != 1:
        raise ValueError("longitude must be 1D")
    if latitude.dim() != 1:
        raise ValueError("latitude must be 1D")
    lat = latitude
    if degrees:
        lat = lat * (torch.pi / 180.0)
    f_1d = 2.0 * omega * torch.sin(lat)
    return f_1d[:, None] * torch.ones_like(longitude)[None, :]
