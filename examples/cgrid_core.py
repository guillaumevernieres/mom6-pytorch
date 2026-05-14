from __future__ import annotations

from pathlib import Path

import torch

from torchzcore import CGridFreeSurfaceCore, load_mom6_hgrid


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

    model = CGridFreeSurfaceCore.from_mom6_hgrid(hgrid)
    h = torch.ones((1, model.area_t.shape[0], model.area_t.shape[1]), dtype=model.area_t.dtype)
    u_face = 1.0e-3 * torch.sin(torch.arange(h.numel(), dtype=h.dtype).reshape_as(h))
    v_count = h.shape[0] * (h.shape[1] + 1) * h.shape[2]
    v_face = 1.0e-3 * torch.cos(torch.arange(v_count, dtype=h.dtype).reshape(h.shape[0], h.shape[1] + 1, h.shape[2]))
    eta = torch.zeros_like(h[0])
    initial_h = h.clone()
    dt = torch.tensor(0.03, dtype=h.dtype)
    drag = torch.tensor(1.0e-4, dtype=h.dtype)
    gravity = torch.tensor(9.81, dtype=h.dtype)

    state = (u_face, v_face, h, eta)
    for _ in range(5):
        state = model(*state, dt, drag, gravity)

    u_face, v_face, h, eta = state
    assert torch.isfinite(u_face).all()
    assert torch.isfinite(v_face).all()
    assert torch.isfinite(h).all()
    assert torch.isfinite(eta).all()
    torch.testing.assert_close(h, initial_h)

    velocity_norm = torch.sqrt(u_face.square().mean() + v_face.square().mean())
    print(f"cgrid_core shape={eta.shape[0]}x{eta.shape[1]}")
    print(f"cgrid_core eta_norm={eta.norm().item():.6e}")
    print(f"cgrid_core velocity_rms={velocity_norm.item():.6e}")


if __name__ == "__main__":
    main()
