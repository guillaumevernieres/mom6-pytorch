from __future__ import annotations

from pathlib import Path

import torch

from torchzcore import (
    CGridOceanCore,
    cgrid_u_face_to_cell,
    cgrid_v_face_to_cell,
    integrate_cgrid_ocean,
    load_mom6_hgrid,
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
        h = torch.ones((2, model.area_t.shape[0], model.area_t.shape[1]), dtype=model.area_t.dtype)
        u_face = 1.0e-3 * torch.sin(torch.arange(h.numel(), dtype=h.dtype).reshape_as(h))
        v_count = h.shape[0] * (h.shape[1] + 1) * h.shape[2]
        v_face = 1.0e-3 * torch.cos(torch.arange(v_count, dtype=h.dtype).reshape(h.shape[0], h.shape[1] + 1, h.shape[2]))
        T = torch.full_like(h, 10.0) + 1.0e-2 * torch.sin(torch.arange(h.numel(), dtype=h.dtype).reshape_as(h))
        S = torch.full_like(h, 35.0) + 1.0e-2 * torch.cos(torch.arange(h.numel(), dtype=h.dtype).reshape_as(h))
        eta = torch.zeros_like(h[0])
        state = (u_face, v_face, h, T, S, eta)
    h = state[2]
    params = (
        torch.tensor(0.03, dtype=h.dtype),
        torch.tensor(8.0e-4, dtype=h.dtype),
        torch.tensor(4.0e-4, dtype=h.dtype),
        torch.tensor(1.0e-4, dtype=h.dtype),
        torch.tensor(2.0e-4, dtype=h.dtype),
        torch.tensor(8.0e-4, dtype=h.dtype),
        torch.tensor(9.81, dtype=h.dtype),
    )

    out = integrate_cgrid_ocean(model, state, params, steps=5)
    u_new, v_new, h_new, T_new, S_new, eta_new = out
    for tensor in out:
        assert torch.isfinite(tensor).all()
    torch.testing.assert_close(h_new, h)

    u_cell = cgrid_u_face_to_cell(u_new, model.periodic_x)
    v_cell = cgrid_v_face_to_cell(v_new)
    speed = torch.sqrt(u_cell[0].square() + v_cell[0].square())

    print(f"cgrid_ocean shape={eta_new.shape[0]}x{eta_new.shape[1]}")
    print(f"cgrid_ocean eta_norm={eta_new.norm().item():.6e}")
    print(f"cgrid_ocean surface_speed_rms={speed.square().mean().sqrt().item():.6e}")
    print(f"cgrid_ocean tracer_mean={T_new.mean().item():.6e},{S_new.mean().item():.6e}")


if __name__ == "__main__":
    main()
