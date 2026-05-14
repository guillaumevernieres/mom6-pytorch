from __future__ import annotations

from pathlib import Path

import pytest
import torch

from torchzcore import (
    CGridOceanCore,
    adjoint_product_cgrid_ocean,
    example_cgrid_ocean_params,
    example_cgrid_ocean_state,
    fixed_z_layer_thickness,
    fixed_z_wet_mask,
    inner_product,
    load_mom6_hgrid,
    load_mom6_restart,
    load_mom6_topog,
    mom6_hgrid_to_structured_cgrid,
    mom6_restart_to_cgrid_state,
    tlm_product_cgrid_ocean,
)


FIXTURE = Path("/home/gvernier/sandboxes/i-jedi/build/ijedi/test/data_generated/mom6/ocean_hgrid.nc")
TOPOG_FIXTURE = Path("/home/gvernier/sandboxes/i-jedi/build/ijedi/test/data_generated/mom6/ocean_topog.nc")
RESTART_FIXTURE = Path("/home/gvernier/sandboxes/i-jedi/build/ijedi/test/data_generated/mom6/MOM.res.nc")
SOCA_RESTART_FIXTURE = Path("/home/gvernier/sandboxes/soca/test/Data/72x35x25/restarts/MOM.res.nc")


pytest.importorskip("netCDF4")


def write_hgrid(path: Path, ny: int = 3, nx: int = 4) -> None:
    from netCDF4 import Dataset

    with Dataset(path, "w") as ds:
        ds.createDimension("nyp", 2 * ny + 1)
        ds.createDimension("nxp", 2 * nx + 1)
        ds.createDimension("ny", 2 * ny)
        ds.createDimension("nx", 2 * nx)
        x = ds.createVariable("x", "f8", ("nyp", "nxp"))
        y = ds.createVariable("y", "f8", ("nyp", "nxp"))
        area = ds.createVariable("area", "f8", ("ny", "nx"))
        dx = ds.createVariable("dx", "f8", ("nyp", "nx"))
        dy = ds.createVariable("dy", "f8", ("ny", "nxp"))
        angle_dx = ds.createVariable("angle_dx", "f8", ("nyp", "nxp"))

        yy = torch.linspace(-65.0, -60.0, 2 * ny + 1, dtype=torch.float64)[:, None]
        xx = torch.linspace(0.0, 8.0, 2 * nx + 1, dtype=torch.float64)[None, :]
        x[:, :] = (xx + 0.1 * torch.sin(yy * torch.pi / 180.0)).numpy()
        y[:, :] = (yy + 0.05 * torch.sin(xx * torch.pi / 180.0)).numpy()
        dx[:, :] = (6.0e4 + 1.0e3 * torch.arange(2 * ny + 1, dtype=torch.float64)[:, None]).expand(2 * ny + 1, 2 * nx).numpy()
        dy[:, :] = (5.0e4 + 5.0e2 * torch.arange(2 * nx + 1, dtype=torch.float64)[None, :]).expand(2 * ny, 2 * nx + 1).numpy()
        area[:, :] = (3.0e9 + 1.0e7 * torch.arange(2 * ny, dtype=torch.float64)[:, None]).expand(2 * ny, 2 * nx).numpy()
        angle_dx[:, :] = torch.zeros((2 * ny + 1, 2 * nx + 1), dtype=torch.float64).numpy()


def write_topog(path: Path, ny: int = 3, nx: int = 4) -> None:
    from netCDF4 import Dataset

    with Dataset(path, "w") as ds:
        ds.createDimension("ny", ny)
        ds.createDimension("nx", nx)
        depth = ds.createVariable("depth", "f8", ("ny", "nx"))
        values = torch.linspace(0.0, 120.0, ny * nx, dtype=torch.float64).reshape(ny, nx)
        depth[:, :] = values.numpy()


def write_restart(path: Path, nz: int = 3, ny: int = 3, nx: int = 4, include_sfc: bool = True) -> None:
    from netCDF4 import Dataset

    with Dataset(path, "w") as ds:
        ds.createDimension("Time", 1)
        ds.createDimension("Layer", nz)
        ds.createDimension("Interface", nz + 1)
        ds.createDimension("lath", ny)
        ds.createDimension("lonh", nx)
        ds.createDimension("latq", ny)
        ds.createDimension("lonq", nx)
        ds.createVariable("Time", "f8", ("Time",))[:] = [2.0]
        ds.createVariable("Layer", "f8", ("Layer",))[:] = torch.linspace(5.0, 65.0, nz).numpy()
        ds.createVariable("Interface", "f8", ("Interface",))[:] = torch.linspace(0.0, 90.0, nz + 1).numpy()
        base = torch.arange(nz * ny * nx, dtype=torch.float64).reshape(nz, ny, nx)
        ds.createVariable("h", "f8", ("Time", "Layer", "lath", "lonh"))[0, :, :, :] = (1.0 + base).numpy()
        ds.createVariable("Temp", "f8", ("Time", "Layer", "lath", "lonh"))[0, :, :, :] = (10.0 + 0.01 * base).numpy()
        ds.createVariable("Salt", "f8", ("Time", "Layer", "lath", "lonh"))[0, :, :, :] = (35.0 + 0.02 * base).numpy()
        ds.createVariable("u", "f8", ("Time", "Layer", "lath", "lonq"))[0, :, :, :] = (0.001 * torch.sin(base)).numpy()
        ds.createVariable("v", "f8", ("Time", "Layer", "latq", "lonh"))[0, :, :, :] = (0.001 * torch.cos(base)).numpy()
        ssh = torch.linspace(-0.2, 0.2, ny * nx, dtype=torch.float64).reshape(ny, nx)
        ds.createVariable("ave_ssh", "f8", ("Time", "lath", "lonh"))[0, :, :] = ssh.numpy()
        if include_sfc:
            ds.createVariable("sfc", "f8", ("Time", "lath", "lonh"))[0, :, :] = (ssh + 1.0).numpy()


def test_load_mom6_hgrid_reads_required_variables(tmp_path: Path):
    path = tmp_path / "ocean_hgrid.nc"
    write_hgrid(path)

    hgrid = load_mom6_hgrid(path, dtype=torch.float32, periodic_x=True)

    assert hgrid.x.shape == (7, 9)
    assert hgrid.y.shape == (7, 9)
    assert hgrid.area.shape == (3, 4)
    assert hgrid.dx.shape == (7, 8)
    assert hgrid.dy.shape == (6, 9)
    assert hgrid.angle_dx.shape == (7, 9)
    assert hgrid.x.dtype == torch.float32
    assert hgrid.periodic_x


def test_load_mom6_hgrid_missing_variable_raises(tmp_path: Path):
    from netCDF4 import Dataset

    path = tmp_path / "bad_hgrid.nc"
    with Dataset(path, "w") as ds:
        ds.createDimension("ny", 1)
        ds.createDimension("nx", 1)
        ds.createVariable("area", "f8", ("ny", "nx"))[:, :] = 1.0

    with pytest.raises(ValueError, match="missing required variables"):
        load_mom6_hgrid(path)


def test_load_mom6_topog_reads_depth(tmp_path: Path):
    path = tmp_path / "ocean_topog.nc"
    write_topog(path)

    topog = load_mom6_topog(path, dtype=torch.float32)

    assert topog.depth.shape == (3, 4)
    assert topog.depth.dtype == torch.float32
    assert torch.isfinite(topog.depth).all()


def test_load_mom6_topog_missing_depth_raises(tmp_path: Path):
    from netCDF4 import Dataset

    path = tmp_path / "bad_topog.nc"
    with Dataset(path, "w") as ds:
        ds.createDimension("ny", 1)
        ds.createDimension("nx", 1)

    with pytest.raises(ValueError, match="missing required variable: depth"):
        load_mom6_topog(path)


def test_load_mom6_restart_reads_state_variables_and_prefers_sfc(tmp_path: Path):
    path = tmp_path / "MOM.res.nc"
    write_restart(path)

    restart = load_mom6_restart(path, dtype=torch.float32)
    state = mom6_restart_to_cgrid_state(restart)

    assert restart.u.shape == (3, 3, 4)
    assert restart.v.shape == (3, 3, 4)
    assert restart.h.shape == (3, 3, 4)
    assert restart.T.shape == (3, 3, 4)
    assert restart.S.shape == (3, 3, 4)
    assert restart.eta.shape == (3, 4)
    assert restart.interface.shape == (4,)
    assert restart.layer.shape == (3,)
    assert restart.u.dtype == torch.float32
    assert state[1].shape == (3, 4, 4)
    torch.testing.assert_close(state[1][:, 0, :], torch.zeros_like(state[1][:, 0, :]))
    torch.testing.assert_close(state[1][:, 1:, :], restart.v)
    assert torch.all(restart.eta > 0.0)


def test_load_mom6_restart_uses_ave_ssh_fallback(tmp_path: Path):
    path = tmp_path / "MOM.res.nc"
    write_restart(path, include_sfc=False)

    restart = load_mom6_restart(path)

    assert torch.any(restart.eta < 0.0)
    assert torch.any(restart.eta > 0.0)


def test_load_mom6_restart_missing_variable_raises(tmp_path: Path):
    from netCDF4 import Dataset

    path = tmp_path / "bad_restart.nc"
    with Dataset(path, "w") as ds:
        ds.createDimension("Time", 1)
        ds.createDimension("Layer", 1)
        ds.createDimension("lath", 1)
        ds.createDimension("lonh", 1)
        ds.createVariable("h", "f8", ("Time", "Layer", "lath", "lonh"))[:, :, :, :] = 1.0

    with pytest.raises(ValueError, match="missing required variables"):
        load_mom6_restart(path)


def test_cgrid_ocean_core_from_mom6_hgrid_uses_native_area_and_coriolis(tmp_path: Path):
    path = tmp_path / "ocean_hgrid.nc"
    write_hgrid(path)
    hgrid = load_mom6_hgrid(path)

    model = CGridOceanCore.from_mom6_hgrid(hgrid)

    torch.testing.assert_close(model.area_t, hgrid.area)
    assert model.coriolis.shape == hgrid.area.shape
    assert torch.isfinite(model.coriolis).all()


def test_mom6_hgrid_to_structured_cgrid_shapes(tmp_path: Path):
    path = tmp_path / "ocean_hgrid.nc"
    write_hgrid(path)
    hgrid = load_mom6_hgrid(path)

    cgrid = mom6_hgrid_to_structured_cgrid(hgrid)

    assert cgrid.area_t.shape == (3, 4)
    assert cgrid.dx_u.shape == (3, 4)
    assert cgrid.dy_u.shape == (3, 4)
    assert cgrid.dx_v.shape == (4, 4)
    assert cgrid.dy_v.shape == (4, 4)
    torch.testing.assert_close(cgrid.area_t, hgrid.area)
    assert torch.isfinite(cgrid.dx_u).all()
    assert torch.isfinite(cgrid.dy_u).all()
    assert torch.isfinite(cgrid.dx_v).all()
    assert torch.isfinite(cgrid.dy_v).all()


def test_fixed_z_layers_match_depth_with_shaved_bottom_cells():
    depth = torch.tensor([[0.0, 2.0, 7.0, 30.0]], dtype=torch.float64)
    interfaces = torch.tensor([0.0, 5.0, 10.0, 20.0], dtype=torch.float64)

    h = fixed_z_layer_thickness(depth, interfaces)
    wet = fixed_z_wet_mask(depth, interfaces)

    expected = torch.tensor(
        [
            [[0.0, 2.0, 5.0, 5.0]],
            [[0.0, 0.0, 2.0, 5.0]],
            [[0.0, 0.0, 0.0, 10.0]],
        ],
        dtype=torch.float64,
    )
    torch.testing.assert_close(h, expected)
    torch.testing.assert_close(wet, (expected > 0.0).to(dtype=torch.float64))
    torch.testing.assert_close(h.sum(dim=0), torch.minimum(depth, interfaces[-1]))


def test_cgrid_ocean_core_from_mom6_files_uses_topography_mask(tmp_path: Path):
    hgrid_path = tmp_path / "ocean_hgrid.nc"
    topog_path = tmp_path / "ocean_topog.nc"
    write_hgrid(hgrid_path)
    write_topog(topog_path)
    interfaces = torch.tensor([0.0, 20.0, 60.0, 140.0], dtype=torch.float64)

    model = CGridOceanCore.from_mom6_files(hgrid_path, topog_path, interfaces)
    topog = load_mom6_topog(topog_path)
    h = fixed_z_layer_thickness(topog.depth, interfaces)

    state = (
        torch.zeros_like(h),
        torch.zeros((h.shape[0], h.shape[1] + 1, h.shape[2]), dtype=h.dtype),
        h,
        torch.full_like(h, 10.0),
        torch.full_like(h, 35.0),
        torch.zeros_like(h[0]),
    )
    out = model(*state, *example_cgrid_ocean_params())

    assert model.area_t.shape == topog.depth.shape
    torch.testing.assert_close(model.wet_mask, fixed_z_wet_mask(topog.depth, interfaces))
    for tensor in out:
        assert torch.isfinite(tensor).all()
    torch.testing.assert_close(out[2], h, rtol=0.0, atol=0.0)


def test_cgrid_ocean_core_from_mom6_files_preserves_autodiff(tmp_path: Path):
    hgrid_path = tmp_path / "ocean_hgrid.nc"
    topog_path = tmp_path / "ocean_topog.nc"
    write_hgrid(hgrid_path)
    write_topog(topog_path)
    interfaces = torch.tensor([0.0, 20.0, 60.0, 140.0], dtype=torch.float64)
    topog = load_mom6_topog(topog_path)
    h = fixed_z_layer_thickness(topog.depth, interfaces)
    wet = fixed_z_wet_mask(topog.depth, interfaces)
    model = CGridOceanCore.from_mom6_files(hgrid_path, topog_path, interfaces, barotropic_substeps=2)
    torch.manual_seed(804)
    state = tuple(
        tensor.requires_grad_(True)
        for tensor in (
            1.0e-3 * torch.randn_like(h) * wet,
            1.0e-3 * torch.randn((h.shape[0], h.shape[1] + 1, h.shape[2]), dtype=h.dtype),
            h,
            (10.0 + 0.1 * torch.randn_like(h)) * wet,
            (35.0 + 0.03 * torch.randn_like(h)) * wet,
            1.0e-3 * torch.randn_like(h[0]) * (wet.sum(dim=0) > 0.0).to(dtype=h.dtype),
        )
    )
    params = tuple(tensor.clone().requires_grad_(True) for tensor in example_cgrid_ocean_params())

    out = model(*state, *params)
    loss = sum(tensor.square().mean() for tensor in out)
    loss.backward()

    for tensor in state:
        assert tensor.grad is not None
        assert torch.isfinite(tensor.grad).all()
    for tensor in (params[0], params[6]):
        assert tensor.grad is not None
        assert torch.isfinite(tensor.grad)


def test_cgrid_ocean_core_from_mom6_dataset_files_loads_restart_state(tmp_path: Path):
    hgrid_path = tmp_path / "ocean_hgrid.nc"
    topog_path = tmp_path / "ocean_topog.nc"
    restart_path = tmp_path / "MOM.res.nc"
    write_hgrid(hgrid_path)
    write_topog(topog_path)
    write_restart(restart_path)

    model, state = CGridOceanCore.from_mom6_dataset_files(hgrid_path, topog_path, restart_path, barotropic_substeps=2)
    out = model(*state, *example_cgrid_ocean_params())

    assert model.area_t.shape == (3, 4)
    assert state[0].shape == (3, 3, 4)
    assert state[1].shape == (3, 4, 4)
    assert state[2].shape == (3, 3, 4)
    assert state[3].shape == (3, 3, 4)
    assert state[4].shape == (3, 3, 4)
    assert state[5].shape == (3, 4)
    for tensor in out:
        assert torch.isfinite(tensor).all()
    torch.testing.assert_close(out[2], state[2], rtol=0.0, atol=0.0)


def test_cgrid_ocean_core_from_mom6_dataset_files_restart_state_preserves_autodiff(tmp_path: Path):
    hgrid_path = tmp_path / "ocean_hgrid.nc"
    topog_path = tmp_path / "ocean_topog.nc"
    restart_path = tmp_path / "MOM.res.nc"
    write_hgrid(hgrid_path)
    write_topog(topog_path)
    write_restart(restart_path)
    model, loaded_state = CGridOceanCore.from_mom6_dataset_files(hgrid_path, topog_path, restart_path, barotropic_substeps=2)
    state = tuple(tensor.clone().requires_grad_(True) for tensor in loaded_state)
    params = tuple(tensor.clone().requires_grad_(True) for tensor in example_cgrid_ocean_params())

    out = model(*state, *params)
    loss = sum(tensor.square().mean() for tensor in out)
    loss.backward()

    for tensor in state:
        assert tensor.grad is not None
        assert torch.isfinite(tensor.grad).all()
    for tensor in (params[0], params[6]):
        assert tensor.grad is not None
        assert torch.isfinite(tensor.grad)


def test_restart_loaded_tlm_and_adjoint_impulses_are_consistent(tmp_path: Path):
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
    dtype = state[0].dtype
    params = (
        torch.tensor(1.0e-4, dtype=dtype),
        torch.tensor(2.0e-3, dtype=dtype),
        torch.tensor(1.0e-3, dtype=dtype),
        torch.tensor(2.0e-4, dtype=dtype),
        torch.tensor(2.0e-4, dtype=dtype),
        torch.tensor(8.0e-4, dtype=dtype),
        torch.tensor(9.81, dtype=dtype),
    )
    wet = state[2][0] > 0.0
    center = torch.nonzero(wet, as_tuple=False)[0]
    impulse = torch.zeros_like(state[3][0])
    impulse[center[0], center[1]] = 1.0
    eta_cotangent = torch.zeros_like(state[5])
    eta_cotangent[center[0], center[1]] = 1.0
    perturbation = (
        torch.zeros_like(state[0]),
        torch.zeros_like(state[1]),
        torch.zeros_like(state[2]),
        torch.stack((impulse, torch.zeros_like(impulse), torch.zeros_like(impulse))),
        torch.zeros_like(state[4]),
        torch.zeros_like(state[5]),
    )
    cotangent = (
        torch.zeros_like(state[0]),
        torch.zeros_like(state[1]),
        torch.zeros_like(state[2]),
        torch.zeros_like(state[3]),
        torch.zeros_like(state[4]),
        eta_cotangent,
    )

    tlm = tlm_product_cgrid_ocean(model, state, params, perturbation, steps=2)
    adjoint, _ = adjoint_product_cgrid_ocean(model, state, params, cotangent, steps=2, wrt_params=False)
    tlm_dot = inner_product(tlm, cotangent)
    adjoint_dot = inner_product(perturbation, adjoint)

    for tensor in tlm + adjoint:
        assert torch.isfinite(tensor).all()
    torch.testing.assert_close(tlm_dot, adjoint_dot, rtol=1.0e-8, atol=1.0e-10)


def test_cgrid_model_runs_one_step_on_tiny_mom6_hgrid(tmp_path: Path):
    path = tmp_path / "ocean_hgrid.nc"
    write_hgrid(path)
    hgrid = load_mom6_hgrid(path)
    model = CGridOceanCore.from_mom6_hgrid(hgrid, vertical_diffusivity=1.0e-3)
    state = example_cgrid_ocean_state(shape=(2, 3, 4))
    params = example_cgrid_ocean_params()

    out = model(*state, *params)

    for actual, expected in zip(out, state):
        assert actual.shape == expected.shape
        assert torch.isfinite(actual).all()
    torch.testing.assert_close(out[2], state[2], rtol=0.0, atol=0.0)


@pytest.mark.skipif(not FIXTURE.exists(), reason="optional MOM6 hgrid fixture is unavailable")
def test_loads_provided_low_res_mom6_hgrid_and_runs_cgrid_step():
    hgrid = load_mom6_hgrid(FIXTURE)
    model = CGridOceanCore.from_mom6_hgrid(hgrid, vertical_diffusivity=1.0e-3)
    state = example_cgrid_ocean_state(shape=(1, hgrid.area.shape[0], hgrid.area.shape[1]))
    params = example_cgrid_ocean_params()

    out = model(*state, *params)

    assert hgrid.area.shape == (35, 72)
    for actual, expected in zip(out, state):
        assert actual.shape == expected.shape
        assert torch.isfinite(actual).all()
    torch.testing.assert_close(out[2], state[2], rtol=0.0, atol=0.0)


@pytest.mark.skipif(not (FIXTURE.exists() and TOPOG_FIXTURE.exists() and RESTART_FIXTURE.exists()), reason="optional MOM6 fixtures are unavailable")
def test_loads_provided_low_res_mom6_hgrid_topog_and_runs_masked_cgrid_step():
    from netCDF4 import Dataset

    with Dataset(RESTART_FIXTURE) as dataset:
        interfaces = torch.as_tensor(dataset.variables["Interface"][:], dtype=torch.float64)
    hgrid = load_mom6_hgrid(FIXTURE)
    topog = load_mom6_topog(TOPOG_FIXTURE)
    h = fixed_z_layer_thickness(topog.depth, interfaces)
    model = CGridOceanCore.from_mom6_files(FIXTURE, TOPOG_FIXTURE, interfaces, vertical_diffusivity=1.0e-3, barotropic_substeps=2)
    state = (
        torch.zeros_like(h),
        torch.zeros((h.shape[0], h.shape[1] + 1, h.shape[2]), dtype=h.dtype),
        h,
        torch.full_like(h, 10.0),
        torch.full_like(h, 35.0),
        torch.zeros_like(h[0]),
    )

    out = model(*state, *example_cgrid_ocean_params())

    assert hgrid.area.shape == topog.depth.shape == (35, 72)
    torch.testing.assert_close(h.sum(dim=0), topog.depth, rtol=1.0e-12, atol=1.0e-9)
    torch.testing.assert_close(model.wet_mask, fixed_z_wet_mask(topog.depth, interfaces))
    for tensor in out:
        assert torch.isfinite(tensor).all()
    torch.testing.assert_close(out[2], h, rtol=0.0, atol=0.0)


@pytest.mark.skipif(not SOCA_RESTART_FIXTURE.exists(), reason="optional realistic SOCA restart fixture is unavailable")
def test_loads_realistic_soca_mom6_restart_state():
    restart = load_mom6_restart(SOCA_RESTART_FIXTURE)
    state = mom6_restart_to_cgrid_state(restart)

    assert state[0].shape == (25, 35, 72)
    assert state[1].shape == (25, 36, 72)
    assert state[2].shape == (25, 35, 72)
    assert state[3].shape == (25, 35, 72)
    assert state[4].shape == (25, 35, 72)
    assert state[5].shape == (35, 72)
    for tensor in state:
        assert torch.isfinite(tensor).all()


@pytest.mark.skipif(
    not (FIXTURE.exists() and TOPOG_FIXTURE.exists() and SOCA_RESTART_FIXTURE.exists()),
    reason="optional MOM6 hgrid/topography/SOCA restart fixtures are unavailable",
)
def test_realistic_soca_mom6_restart_runs_one_masked_cgrid_step():
    model, state = CGridOceanCore.from_mom6_dataset_files(
        FIXTURE,
        TOPOG_FIXTURE,
        SOCA_RESTART_FIXTURE,
        vertical_diffusivity=1.0e-3,
        barotropic_substeps=2,
    )

    out = model(*state, *example_cgrid_ocean_params())

    assert model.area_t.shape == (35, 72)
    for tensor in out:
        assert torch.isfinite(tensor).all()
    torch.testing.assert_close(out[2], state[2], rtol=0.0, atol=0.0)
