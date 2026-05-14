from __future__ import annotations

from pathlib import Path

import torch

from torchzcore import (
    cgrid_advance_eta,
    cgrid_free_surface_tendency,
    load_mom6_hgrid,
    mom6_hgrid_to_structured_cgrid,
)


HGRID_PATH = Path("/home/gvernier/sandboxes/i-jedi/build/ijedi/test/data_generated/mom6/ocean_hgrid.nc")


def main() -> None:
    if not HGRID_PATH.exists():
        print(f"MOM6 hgrid fixture not found: {HGRID_PATH}")
        return
    try:
        hgrid = load_mom6_hgrid(HGRID_PATH)
    except ImportError:
        print("netCDF4 is not installed; run `python -m pip install -e .[io]` to load MOM6 hgrid files.")
        return

    cgrid = mom6_hgrid_to_structured_cgrid(hgrid)
    h = torch.ones((1, cgrid.area_t.shape[0], cgrid.area_t.shape[1]), dtype=cgrid.area_t.dtype)
    u_face = 1.0e-3 * torch.sin(torch.arange(h.numel(), dtype=h.dtype).reshape_as(h))
    v_count = h.shape[0] * (h.shape[1] + 1) * h.shape[2]
    v_face = 1.0e-3 * torch.cos(torch.arange(v_count, dtype=h.dtype).reshape(h.shape[0], h.shape[1] + 1, h.shape[2]))
    eta = torch.zeros_like(h[0])
    dt = torch.tensor(0.03, dtype=h.dtype)

    eta_t = cgrid_free_surface_tendency(u_face, v_face, h, cgrid)
    eta_new = cgrid_advance_eta(eta, u_face, v_face, h, cgrid, dt)
    residual = torch.sum(eta_t * cgrid.area_t)

    assert torch.isfinite(eta_t).all()
    assert torch.isfinite(eta_new).all()

    print(f"cgrid_free_surface shape={eta.shape[0]}x{eta.shape[1]}")
    print(f"cgrid_free_surface eta_t_norm={eta_t.norm().item():.6e}")
    print(f"cgrid_free_surface area_weighted_residual={residual.item():.6e}")


if __name__ == "__main__":
    main()
