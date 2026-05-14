from __future__ import annotations

from pathlib import Path

import pytest
import torch

from torchzcore import (
    CGridOceanCore,
    cgrid_horizontal_cfl,
    cgrid_state_diagnostics,
    cgrid_vertical_mixing_cfl,
    regular_spherical_cgrid,
    run_cgrid_ocean,
)
from test_mom6_hgrid import write_hgrid, write_restart, write_topog


def sample_cgrid(dtype: torch.dtype = torch.float64):
    lon = torch.linspace(0.0, 360.0 - 360.0 / 5.0, 5, dtype=dtype)
    lat = torch.linspace(-45.0, 45.0, 4, dtype=dtype)
    return regular_spherical_cgrid(lon, lat, periodic_x=True)


def sample_model(dtype: torch.dtype = torch.float64):
    cgrid = sample_cgrid(dtype)
    return CGridOceanCore(
        cgrid,
        1.0e-4 * torch.ones_like(cgrid.area_t),
        vertical_diffusivity=1.0e-3,
        barotropic_substeps=2,
    )


def sample_state(dtype: torch.dtype = torch.float64):
    torch.manual_seed(991)
    h = torch.full((3, 4, 5), 20.0, dtype=dtype)
    u_face = 1.0e-3 * torch.randn_like(h)
    v_face = 1.0e-3 * torch.randn((3, 5, 5), dtype=dtype)
    T = 10.0 + 0.1 * torch.randn_like(h)
    S = 35.0 + 0.01 * torch.randn_like(h)
    eta = 1.0e-4 * torch.randn((4, 5), dtype=dtype)
    return u_face, v_face, h, T, S, eta


def sample_params(dtype: torch.dtype = torch.float64, dt: float = 1.0e-4):
    return (
        torch.tensor(dt, dtype=dtype),
        torch.tensor(2.0e-3, dtype=dtype),
        torch.tensor(1.0e-3, dtype=dtype),
        torch.tensor(2.0e-4, dtype=dtype),
        torch.tensor(2.0e-4, dtype=dtype),
        torch.tensor(8.0e-4, dtype=dtype),
        torch.tensor(9.81, dtype=dtype),
    )


def sample_forcing(dtype: torch.dtype = torch.float64):
    h = sample_state(dtype)[2]
    return (
        torch.full_like(h[0], 7.0),
        torch.full_like(h[0], 2.0),
        torch.full_like(h[0], 289.0),
        torch.full_like(h[0], 0.010),
        torch.full_like(h[0], 101325.0),
        torch.full_like(h[0], 250.0),
        torch.full_like(h[0], 330.0),
        torch.full_like(h[0], 2.0e-7),
    )


def sample_vertical_mixing(dtype: torch.dtype = torch.float64):
    h = sample_state(dtype)[2]
    level = torch.linspace(1.0, 0.1, h.shape[0] + 1, dtype=dtype).reshape(-1, 1, 1)
    K_cell = 1.0e-2 * level.expand(h.shape[0] + 1, h.shape[1], h.shape[2]).clone()
    K_v = 1.0e-2 * level.expand(h.shape[0] + 1, h.shape[1] + 1, h.shape[2]).clone()
    return K_cell, K_v, K_cell.clone(), K_cell.clone()


def callable_vertical_mixing(model, state, params, forcing, step):
    h = state[2]
    scale = torch.tensor(1.0e-3, dtype=h.dtype, device=h.device) + 1.0e-5 * state[3].mean()
    if forcing is not None:
        scale = scale + 1.0e-6 * forcing[2].mean()
    K_cell = scale * torch.ones((h.shape[0] + 1, h.shape[1], h.shape[2]), dtype=h.dtype, device=h.device)
    K_v = scale * torch.ones((h.shape[0] + 1, h.shape[1] + 1, h.shape[2]), dtype=h.dtype, device=h.device)
    return K_cell, K_v, K_cell.clone(), K_cell.clone()


def test_cgrid_run_diagnostics_are_finite_and_include_expected_scalars():
    model = sample_model()
    state = sample_state()
    cgrid = sample_cgrid()
    diagnostics = cgrid_state_diagnostics(state, cgrid, dt=sample_params()[0], step=7)

    assert diagnostics["step"].item() == 7
    for key in (
        "max_speed",
        "max_abs_eta",
        "T_min",
        "T_max",
        "S_min",
        "S_max",
        "T_mean",
        "S_mean",
        "max_cfl",
        "u_bar_max",
        "v_bar_max",
        "baroclinic_transport_residual",
    ):
        assert torch.isfinite(diagnostics[key])
    assert cgrid_horizontal_cfl(state, cgrid, sample_params()[0]) >= 0.0
    assert model.area_t.shape == cgrid.area_t.shape


def test_vertical_mixing_cfl_diagnostic_uses_max_kz_and_min_wet_thickness():
    state = sample_state()
    h = state[2]
    dt = torch.tensor(2.0, dtype=h.dtype)
    vertical_mixing = sample_vertical_mixing()

    cfl = cgrid_vertical_mixing_cfl(h, dt, vertical_mixing)

    expected_max_k = vertical_mixing[0].max()
    for tensor in vertical_mixing[1:]:
        expected_max_k = torch.maximum(expected_max_k, tensor.max())
    expected = expected_max_k * dt / (h.min() + 1.0e-6).square()
    torch.testing.assert_close(cfl, expected)


def test_cgrid_state_diagnostics_include_vertical_mixing_cfl_when_kz_is_present():
    state = sample_state()
    cgrid = sample_cgrid()
    diagnostics = cgrid_state_diagnostics(
        state,
        cgrid,
        dt=sample_params()[0],
        vertical_mixing=sample_vertical_mixing(),
    )

    assert torch.isfinite(diagnostics["vertical_mixing_cfl"])
    assert diagnostics["vertical_mixing_cfl"] >= 0.0


def test_run_cgrid_ocean_samples_diagnostics_and_keeps_state_finite():
    model = sample_model()
    state = sample_state()
    params = sample_params()

    result = run_cgrid_ocean(model, state, params, steps=4, diagnostic_interval=2, max_cfl=1.0)

    assert len(result.diagnostics) == 3
    assert [record["step"].item() for record in result.diagnostics] == [0, 2, 4]
    for tensor in result.state:
        assert torch.isfinite(tensor).all()


def test_run_cgrid_ocean_samples_barotropic_split_diagnostics():
    model = sample_model()
    state = sample_state()
    params = sample_params()

    result = run_cgrid_ocean(model, state, params, steps=2, diagnostic_interval=1)

    for record in result.diagnostics:
        assert record["barotropic_substeps"].item() == 2
        assert torch.isfinite(record["barotropic_cfl"])
        assert torch.isfinite(record["u_bar_max"])
        assert torch.isfinite(record["v_bar_max"])
        assert torch.isfinite(record["baroclinic_transport_residual"])
        assert record["baroclinic_transport_residual"] < 1.0e-10
        if record["step"].item() > 0:
            assert torch.isfinite(record["barotropic_transport_residual"])
            assert torch.isfinite(record["uhbt_mean_max"])
            assert torch.isfinite(record["vhbt_mean_max"])
            assert record["barotropic_transport_residual"] < 1.0e-10


def test_run_cgrid_ocean_enforces_barotropic_cfl_limit():
    model = sample_model()
    state = sample_state()
    params = sample_params(dt=10.0)

    with pytest.raises(FloatingPointError, match="barotropic CFL"):
        run_cgrid_ocean(model, state, params, steps=1, max_barotropic_cfl=1.0e-12)


def test_run_cgrid_ocean_reports_vertical_mixing_cfl_as_diagnostic():
    model = sample_model()
    state = sample_state()
    params = sample_params(dt=10.0)

    result = run_cgrid_ocean(
        model,
        state,
        params,
        steps=1,
        vertical_mixing=sample_vertical_mixing(),
    )

    assert "vertical_mixing_cfl" in result.diagnostics[-1]
    assert result.diagnostics[-1]["vertical_mixing_cfl"] > 1.0e-12


def test_fixed_forcing_matches_repeated_time_indexed_forcing():
    model = sample_model()
    state = sample_state()
    params = sample_params()
    forcing = sample_forcing()

    fixed = run_cgrid_ocean(model, state, params, steps=3, forcing=forcing)
    sequenced = run_cgrid_ocean(model, state, params, steps=3, forcing=(forcing, forcing, forcing))

    for actual, expected in zip(fixed.state, sequenced.state):
        torch.testing.assert_close(actual, expected)


def test_fixed_vertical_mixing_matches_repeated_time_indexed_vertical_mixing():
    model = sample_model()
    state = sample_state()
    params = sample_params()
    vertical_mixing = sample_vertical_mixing()

    fixed = run_cgrid_ocean(model, state, params, steps=3, vertical_mixing=vertical_mixing)
    sequenced = run_cgrid_ocean(model, state, params, steps=3, vertical_mixing=(vertical_mixing, vertical_mixing, vertical_mixing))

    for actual, expected in zip(fixed.state, sequenced.state):
        torch.testing.assert_close(actual, expected)


def test_callable_vertical_mixing_runs_and_samples_kz_diagnostics():
    model = sample_model()
    state = sample_state()
    params = sample_params()

    result = run_cgrid_ocean(
        model,
        state,
        params,
        steps=3,
        forcing=sample_forcing(),
        vertical_mixing=callable_vertical_mixing,
        diagnostic_interval=1,
    )

    assert len(result.diagnostics) == 4
    for record in result.diagnostics:
        assert torch.isfinite(record["Kz_min"])
        assert torch.isfinite(record["Kz_mean"])
        assert torch.isfinite(record["Kz_max"])
        assert record["Kz_min"] <= record["Kz_mean"] + 1.0e-12
        assert record["Kz_mean"] <= record["Kz_max"] + 1.0e-12
    for tensor in result.state:
        assert torch.isfinite(tensor).all()


def test_callable_vertical_mixing_result_changes_when_state_changes():
    model = sample_model()
    state = sample_state()
    params = sample_params()
    altered_state = (state[0], state[1], state[2], state[3] + 1.0, state[4], state[5])

    base = callable_vertical_mixing(model, state, params, None, 0)
    altered = callable_vertical_mixing(model, altered_state, params, None, 0)

    assert altered[2].mean() > base[2].mean()


def test_run_cgrid_ocean_gradients_flow_through_callable_vertical_mixing():
    model = sample_model()
    state = tuple(tensor.clone().requires_grad_(True) for tensor in sample_state())
    params = sample_params()

    result = run_cgrid_ocean(model, state, params, steps=2, vertical_mixing=callable_vertical_mixing)
    loss = result.state[0].square().mean() + result.state[3].square().mean()
    loss.backward()

    for tensor in state:
        assert tensor.grad is not None
        assert torch.isfinite(tensor.grad).all()


def test_run_cgrid_ocean_combines_forcing_and_vertical_mixing():
    model = sample_model()
    state = sample_state()
    params = sample_params()
    result = run_cgrid_ocean(
        model,
        state,
        params,
        steps=2,
        forcing=sample_forcing(),
        vertical_mixing=sample_vertical_mixing(),
        diagnostic_interval=1,
    )

    assert len(result.diagnostics) == 3
    for tensor in result.state:
        assert torch.isfinite(tensor).all()


def test_run_cgrid_ocean_gradients_flow_through_forcing():
    model = sample_model()
    state = tuple(tensor.clone().requires_grad_(True) for tensor in sample_state())
    params = sample_params()
    forcing = tuple(tensor.clone().requires_grad_(True) for tensor in sample_forcing())

    result = run_cgrid_ocean(model, state, params, steps=2, forcing=forcing)
    loss = result.state[0].square().mean() + result.state[3].square().mean() + result.state[4].square().mean()
    loss.backward()

    for tensor in state + forcing:
        assert tensor.grad is not None
        assert torch.isfinite(tensor.grad).all()


def test_run_cgrid_ocean_loads_generated_mom6_restart_fixture(tmp_path: Path):
    hgrid_path = tmp_path / "ocean_hgrid.nc"
    topog_path = tmp_path / "ocean_topog.nc"
    restart_path = tmp_path / "MOM.res.nc"
    write_hgrid(hgrid_path)
    write_topog(topog_path)
    write_restart(restart_path)

    model, state = CGridOceanCore.from_mom6_dataset_files(
        hgrid_path,
        topog_path,
        restart_path,
        vertical_diffusivity=1.0e-3,
        barotropic_substeps=2,
    )
    h = state[2]
    K_cell = torch.full((h.shape[0] + 1, h.shape[1], h.shape[2]), 1.0e-3, dtype=h.dtype)
    K_v = torch.full((h.shape[0] + 1, h.shape[1] + 1, h.shape[2]), 1.0e-3, dtype=h.dtype)
    result = run_cgrid_ocean(
        model,
        state,
        sample_params(state[0].dtype),
        steps=3,
        vertical_mixing=(K_cell, K_v, K_cell.clone(), K_cell.clone()),
        diagnostic_interval=1,
        max_cfl=1.0,
    )

    assert len(result.diagnostics) == 4
    assert result.state[5].shape == state[5].shape
    for tensor in result.state:
        assert torch.isfinite(tensor).all()
