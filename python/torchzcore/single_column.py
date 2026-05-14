"""Single-column mode helpers for mom6torch.

A single-column ocean is represented as a 1×1 horizontal C-grid with
``periodic_x=False``.  For this geometry, all horizontal operators return
zero by construction:

- ``cell_gradient_to_u`` / ``cell_gradient_to_v`` return zero (no neighbours)
- ``cgrid_divergence`` sets ``div_x = 0`` when ``nx == 1`` and zeros the
  closed polar v-faces when ``ny == 1``
- Laplacian, tracer advection, and thickness-flux divergence follow the same
  path and are therefore identically zero

Only vertical physics (diffusion, surface forcing) and the equation of state
are active.  Coriolis acts on the velocity but does not drive horizontal
transport.

Expected state tensor shapes
-----------------------------
  u_face : (nz, 1, 1)
  v_face : (nz, 2, 1)   # ny+1 = 2 meridional faces, both at closed boundaries
  h      : (nz, 1, 1)
  T      : (nz, 1, 1)
  S      : (nz, 1, 1)
  eta    : (1, 1)
"""

from __future__ import annotations

from typing import Tuple, Union

import torch
from torch import Tensor

from .cgrid import StructuredCGrid, structured_cgrid
from .cgrid_core import CGridOceanCore, CGridOceanState

# 1°×1° cell at the equator: arc-length ≈ 111 km
_SC_CELL_SIZE_M: float = 1.112e5


def single_column_cgrid(
    dtype: torch.dtype = torch.float64,
    device: torch.device | str | None = None,
) -> StructuredCGrid:
    """Return a 1×1 C-grid suitable for single-column ocean runs.

    Metric values correspond to a 1°×1° cell at the equator (~111 km).
    Shapes:
        area_t: (1, 1),  dx_u, dy_u: (1, 1),  dx_v, dy_v: (2, 1)
    ``periodic_x`` is ``False``.
    """
    dev = torch.device("cpu") if device is None else torch.device(device)
    L = torch.tensor(_SC_CELL_SIZE_M, dtype=dtype, device=dev)
    area_t = (L * L).reshape(1, 1)
    dx_u = L.reshape(1, 1)
    dy_u = L.reshape(1, 1)
    dx_v = L.unsqueeze(0).expand(2, 1).contiguous()
    dy_v = L.unsqueeze(0).expand(2, 1).contiguous()
    return structured_cgrid(area_t, dx_u, dy_u, dx_v, dy_v, periodic_x=False)


def single_column_state(
    nz: int,
    depth: float = 1000.0,
    *,
    T_init: Union[float, Tensor] = 10.0,
    S_init: Union[float, Tensor] = 35.0,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str | None = None,
) -> CGridOceanState:
    """Return a quiescent initial state for a single-column ocean.

    Args:
        nz: number of vertical layers.
        depth: total column depth in metres.
        T_init: initial temperature – scalar, 1-D ``(nz,)``, or ``(nz, 1, 1)``.
        S_init: initial salinity  – scalar, 1-D ``(nz,)``, or ``(nz, 1, 1)``.

    Returns:
        ``(u_face, v_face, h, T, S, eta)`` with shapes
        ``(nz,1,1)``, ``(nz,2,1)``, ``(nz,1,1)``, ``(nz,1,1)``,
        ``(nz,1,1)``, ``(1,1)``.
    """
    dev = torch.device("cpu") if device is None else torch.device(device)
    h = torch.full((nz, 1, 1), depth / nz, dtype=dtype, device=dev)
    u_face = torch.zeros((nz, 1, 1), dtype=dtype, device=dev)
    v_face = torch.zeros((nz, 2, 1), dtype=dtype, device=dev)
    eta = torch.zeros((1, 1), dtype=dtype, device=dev)

    def _to_col(val: Union[float, Tensor]) -> Tensor:
        if isinstance(val, Tensor):
            v = val.to(dtype=dtype, device=dev)
            if v.dim() == 1:
                if v.numel() != nz:
                    raise ValueError(f"profile length {v.numel()} != nz={nz}")
                return v.reshape(nz, 1, 1)
            return v
        return torch.full((nz, 1, 1), float(val), dtype=dtype, device=dev)

    return u_face, v_face, h, _to_col(T_init), _to_col(S_init), eta


def make_single_column_core(
    nz: int,
    depth: float = 1000.0,
    *,
    T_init: Union[float, Tensor] = 10.0,
    S_init: Union[float, Tensor] = 35.0,
    coriolis_f: float = 1.0e-4,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str | None = None,
    **core_kwargs,
) -> Tuple[CGridOceanCore, CGridOceanState]:
    """Build a single-column ``CGridOceanCore`` and its quiescent initial state.

    The column is a ``ny=1, nx=1`` C-grid with ``periodic_x=False``.
    All horizontal dynamics (pressure gradients, advection, diffusion,
    transport divergence) are identically zero by construction.
    Vertical physics, surface forcing, and autodiff work normally.

    Args:
        nz: number of vertical layers.
        depth: total column depth in metres.
        T_init: initial temperature – scalar, ``(nz,)``, or ``(nz, 1, 1)``.
        S_init: initial salinity  – scalar, ``(nz,)``, or ``(nz, 1, 1)``.
        coriolis_f: Coriolis parameter f (rad/s).
        dtype: floating-point dtype (default ``float64``).
        device: target device.
        **core_kwargs: forwarded to ``CGridOceanCore``
            (e.g. ``vertical_diffusivity``, ``barotropic_substeps``).

    Returns:
        ``(model, state)`` where ``state = (u_face, v_face, h, T, S, eta)``
        with shapes ``(nz,1,1)``, ``(nz,2,1)``, ``(nz,1,1)``,
        ``(nz,1,1)``, ``(nz,1,1)``, ``(1,1)``.
    """
    dev = torch.device("cpu") if device is None else torch.device(device)
    cgrid = single_column_cgrid(dtype=dtype, device=dev)
    coriolis = torch.full((1, 1), coriolis_f, dtype=dtype, device=dev)
    model = CGridOceanCore(cgrid, coriolis, **core_kwargs)
    state = single_column_state(nz, depth, T_init=T_init, S_init=S_init, dtype=dtype, device=dev)
    return model, state
