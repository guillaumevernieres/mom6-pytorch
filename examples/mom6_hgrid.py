from __future__ import annotations

from pathlib import Path

import torch

from torchzcore import (
    CGridOceanCore,
    cgrid_continuity_residual,
    example_cgrid_ocean_params,
    example_cgrid_ocean_state,
    load_mom6_hgrid,
    mom6_hgrid_cell_angle,
    surface_geographic_speed,
)


HGRID_PATH = Path("/home/gvernier/sandboxes/i-jedi/build/ijedi/test/data_generated/mom6/ocean_hgrid.nc")
TOPOG_PATH = Path("/home/gvernier/sandboxes/i-jedi/build/ijedi/test/data_generated/mom6/ocean_topog.nc")
RESTART_PATH = Path("/home/gvernier/sandboxes/soca/test/Data/72x35x25/restarts/MOM.res.nc")
FALLBACK_RESTART_PATH = Path("/home/gvernier/sandboxes/i-jedi/build/ijedi/test/data_generated/mom6/MOM.res.nc")


def main() -> None:
    if not HGRID_PATH.exists():
        print(f"MOM6 hgrid fixture not found: {HGRID_PATH}")
        return
    try:
        hgrid = load_mom6_hgrid(HGRID_PATH)
    except ImportError:
        print("netCDF4 is not installed; run `python -m pip install -e .[io]` to load MOM6 hgrid files.")
        return

    restart_path = RESTART_PATH if RESTART_PATH.exists() else FALLBACK_RESTART_PATH
    if TOPOG_PATH.exists() and restart_path.exists():
        model, state = CGridOceanCore.from_mom6_dataset_files(
            HGRID_PATH,
            TOPOG_PATH,
            restart_path,
            vertical_diffusivity=1.0e-3,
            barotropic_substeps=2,
        )
    else:
        model = CGridOceanCore.from_mom6_hgrid(hgrid, vertical_diffusivity=1.0e-3)
        state = example_cgrid_ocean_state(shape=(1, hgrid.area.shape[0], hgrid.area.shape[1]))
    params = example_cgrid_ocean_params()
    out = model(*state, *params)
    angle = mom6_hgrid_cell_angle(hgrid)
    speed_geo = surface_geographic_speed(out, angle)
    residual = cgrid_continuity_residual(out[0], out[1], out[2], model._runtime_cgrid())

    for tensor in out:
        assert torch.isfinite(tensor).all()
    assert torch.isfinite(speed_geo).all()
    torch.testing.assert_close(out[2], state[2], rtol=0.0, atol=0.0)

    print(f"mom6_hgrid shape={hgrid.area.shape[0]}x{hgrid.area.shape[1]}")
    print(f"mom6_hgrid area_sum={hgrid.area.sum().item():.6e}")
    print(f"mom6_hgrid wet_cells={int((model.wet_mask.sum(dim=0) > 0).sum().item()) if model.wet_mask.numel() else hgrid.area.numel()}")
    print(f"mom6_hgrid continuity_residual={residual.item():.6e}")
    print(f"mom6_hgrid geographic_speed_mean={speed_geo.mean().item():.6e}")


if __name__ == "__main__":
    main()
