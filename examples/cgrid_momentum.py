from __future__ import annotations

from pathlib import Path

import torch

from torchzcore import (
    CGridOceanCore,
    cgrid_momentum_tendency,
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
    model = CGridOceanCore.from_mom6_hgrid(hgrid)
    u_face = 1.0e-3 * torch.ones((1, cgrid.area_t.shape[0], cgrid.area_t.shape[1]), dtype=cgrid.area_t.dtype)
    v_face = torch.zeros((1, cgrid.area_t.shape[0] + 1, cgrid.area_t.shape[1]), dtype=cgrid.area_t.dtype)
    eta = torch.zeros_like(cgrid.area_t)
    drag = torch.tensor(1.0e-4, dtype=cgrid.area_t.dtype)
    gravity = torch.tensor(9.81, dtype=cgrid.area_t.dtype)

    du, dv = cgrid_momentum_tendency(u_face, v_face, eta, model.coriolis, drag, gravity, cgrid)

    assert torch.isfinite(du).all()
    assert torch.isfinite(dv).all()

    print(f"cgrid_momentum shape={cgrid.area_t.shape[0]}x{cgrid.area_t.shape[1]}")
    print(f"cgrid_momentum du_norm={du.norm().item():.6e}")
    print(f"cgrid_momentum dv_norm={dv.norm().item():.6e}")


if __name__ == "__main__":
    main()
