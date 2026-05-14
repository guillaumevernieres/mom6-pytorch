from __future__ import annotations

import torch

import torchzcore


def test_public_package_imports_are_cgrid_only():
    for name in (
        "CGridOceanCore",
        "CGridOceanState",
        "CGridOceanParams",
        "CGridAtmosphericForcing",
        "integrate_cgrid_ocean",
        "tlm_product_cgrid_ocean",
        "adjoint_product_cgrid_ocean",
        "AtmosphericForcing",
        "SurfaceFluxes",
        "CoareLikeConfig",
        "coare_like_surface_fluxes",
        "tlm_product_bulk_conversion",
        "adjoint_product_bulk_conversion",
        "export_cgrid_ocean_core",
    ):
        assert hasattr(torchzcore, name)

def test_example_cgrid_fixtures_have_expected_shapes_and_finite_values():
    state = torchzcore.example_cgrid_ocean_state()
    params = torchzcore.example_cgrid_ocean_params()

    assert len(state) == 6
    assert len(params) == 7
    assert state[1].shape[-2] == state[2].shape[-2] + 1
    assert state[5].shape == state[2].shape[-2:]
    for tensor in state + params:
        assert isinstance(tensor, torch.Tensor)
        assert torch.isfinite(tensor).all()
