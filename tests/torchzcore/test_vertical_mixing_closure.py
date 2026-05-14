from __future__ import annotations

import torch

from torchzcore import (
    CGridOceanCore,
    KppLikeConfig,
    kpp_like_vertical_mixing,
    regular_spherical_cgrid,
    run_cgrid_ocean,
    surface_buoyancy_flux,
    surface_friction_velocity,
)


def sample_cgrid(dtype: torch.dtype = torch.float64):
    lon = torch.linspace(0.0, 360.0 - 360.0 / 4.0, 4, dtype=dtype)
    lat = torch.linspace(-45.0, 45.0, 3, dtype=dtype)
    return regular_spherical_cgrid(lon, lat, periodic_x=True)


def sample_state(dtype: torch.dtype = torch.float64, stable: bool = True, shear_scale: float = 1.0):
    h = torch.full((4, 3, 4), 8.0, dtype=dtype)
    level = torch.arange(4, dtype=dtype).reshape(4, 1, 1)
    if stable:
        T = 12.0 - 0.3 * level.expand_as(h)
    else:
        T = torch.full_like(h, 11.0)
    S = torch.full_like(h, 35.0)
    u_face = shear_scale * 1.0e-2 * level.expand_as(h)
    v_profile = shear_scale * 5.0e-3 * level.expand(4, 4, 4)
    eta = torch.zeros_like(h[0])
    return u_face, v_profile, h, T, S, eta


def sample_params(dtype: torch.dtype = torch.float64):
    return (
        torch.tensor(1.0e-4, dtype=dtype),
        torch.tensor(2.0e-3, dtype=dtype),
        torch.tensor(1.0e-3, dtype=dtype),
        torch.tensor(2.0e-4, dtype=dtype),
        torch.tensor(2.0e-4, dtype=dtype),
        torch.tensor(8.0e-4, dtype=dtype),
        torch.tensor(9.81, dtype=dtype),
    )


def sample_forcing(dtype: torch.dtype = torch.float64):
    return (
        torch.zeros((3, 4), dtype=dtype),
        torch.zeros((4, 4), dtype=dtype),
        torch.zeros((3, 4), dtype=dtype),
        torch.zeros((3, 4), dtype=dtype),
    )


def test_kpp_like_vertical_mixing_shapes_bounds_and_nonnegative():
    state = sample_state()
    params = sample_params()
    wet = torch.ones_like(state[2])
    cfg = KppLikeConfig(K_background=1.0e-5, K_surface=1.0e-3)

    K_u, K_v, K_T, K_S = kpp_like_vertical_mixing(state, params, sample_forcing(), wet, True, 10.0, 35.0, 1.0e-6, cfg)

    assert K_u.shape == (5, 3, 4)
    assert K_v.shape == (5, 4, 4)
    assert K_T.shape == (5, 3, 4)
    assert K_S.shape == (5, 3, 4)
    for tensor in (K_u, K_v, K_T, K_S):
        assert torch.isfinite(tensor).all()
        assert torch.all(tensor >= 0.0)
        assert torch.max(tensor) <= cfg.K_background + cfg.K_surface + 1.0e-12


def test_kpp_like_vertical_mixing_responds_to_stratification_and_shear():
    params = sample_params()
    wet = torch.ones_like(sample_state()[2])
    cfg = KppLikeConfig(K_background=1.0e-5, K_surface=1.0e-3, n2_threshold=1.0e-6)

    weak_strat = sample_state(stable=False, shear_scale=1.0)
    strong_strat = sample_state(stable=True, shear_scale=1.0)
    weak_shear = sample_state(stable=True, shear_scale=0.1)
    strong_shear = sample_state(stable=True, shear_scale=10.0)

    weak_strat_K = kpp_like_vertical_mixing(weak_strat, params, None, wet, True, 10.0, 35.0, 1.0e-6, cfg)[2]
    strong_strat_K = kpp_like_vertical_mixing(strong_strat, params, None, wet, True, 10.0, 35.0, 1.0e-6, cfg)[2]
    weak_shear_K = kpp_like_vertical_mixing(weak_shear, params, None, wet, True, 10.0, 35.0, 1.0e-6, cfg)[2]
    strong_shear_K = kpp_like_vertical_mixing(strong_shear, params, None, wet, True, 10.0, 35.0, 1.0e-6, cfg)[2]

    assert weak_strat_K[1:-1].mean() > strong_strat_K[1:-1].mean()
    assert strong_shear_K[1:-1].mean() > weak_shear_K[1:-1].mean()


def test_kpp_like_vertical_mixing_masks_dry_columns_and_interfaces():
    state = sample_state()
    params = sample_params()
    wet = torch.ones_like(state[2])
    wet[:, 0, 0] = 0.0
    wet[2, 1, 1] = 0.0

    K_u, K_v, K_T, K_S = kpp_like_vertical_mixing(state, params, None, wet, True, 10.0, 35.0, 1.0e-6)

    torch.testing.assert_close(K_u[:, 0, 0], torch.zeros_like(K_u[:, 0, 0]))
    torch.testing.assert_close(K_T[:, 0, 0], torch.zeros_like(K_T[:, 0, 0]))
    torch.testing.assert_close(K_S[:, 0, 0], torch.zeros_like(K_S[:, 0, 0]))
    torch.testing.assert_close(K_u[2:4, 1, 1], torch.zeros_like(K_u[2:4, 1, 1]))
    assert torch.isfinite(K_v).all()


def test_kpp_like_vertical_mixing_gradients_flow_through_state():
    state = tuple(tensor.clone().requires_grad_(True) for tensor in sample_state(stable=True, shear_scale=2.0))
    params = sample_params()
    wet = torch.ones_like(state[2])

    K = kpp_like_vertical_mixing(state, params, sample_forcing(), wet, True, 10.0, 35.0, 1.0e-6)
    loss = sum(tensor.mean() for tensor in K)
    loss.backward()

    for tensor in (state[0], state[1], state[2], state[3], state[4]):
        assert tensor.grad is not None
        assert torch.isfinite(tensor.grad).all()


def test_kpp_like_vertical_mixing_short_run_remains_differentiable():
    cgrid = sample_cgrid()
    model = CGridOceanCore(cgrid, torch.zeros_like(cgrid.area_t), vertical_diffusivity=0.0, barotropic_substeps=2)
    state = tuple(tensor.clone().requires_grad_(True) for tensor in sample_state(stable=True, shear_scale=2.0))
    params = sample_params()
    wet = torch.ones_like(state[2])
    vertical_mixing = kpp_like_vertical_mixing(state, params, sample_forcing(), wet, True, model.t_ref, model.s_ref, model.h_eps)

    result = run_cgrid_ocean(model, state, params, steps=2, vertical_mixing=vertical_mixing)
    loss = result.state[3].square().mean() + result.state[0].square().mean()
    loss.backward()

    for tensor in (state[0], state[1], state[2], state[3], state[4]):
        assert tensor.grad is not None
        assert torch.isfinite(tensor.grad).all()


def test_surface_forcing_diagnostics_have_expected_signs_and_shapes():
    dtype = torch.float64
    T = torch.full((4, 3, 4), 10.0, dtype=dtype)
    S = torch.full_like(T, 35.0)
    heat = torch.full((3, 4), 1.0e-5, dtype=dtype)
    salt = torch.full((3, 4), 1.0e-6, dtype=dtype)
    tau_x = torch.full((3, 4), 4.0e-3, dtype=dtype)
    tau_y = torch.zeros((4, 4), dtype=dtype)

    bflux = surface_buoyancy_flux(
        T,
        S,
        heat,
        salt,
        torch.tensor(2.0e-4, dtype=dtype),
        torch.tensor(8.0e-4, dtype=dtype),
        torch.tensor(9.81, dtype=dtype),
        1.0e-6,
    )
    ustar = surface_friction_velocity(tau_x, tau_y, rho0=1025.0)

    assert bflux.shape == (3, 4)
    assert ustar.shape == (3, 4)
    assert torch.all(bflux > 0.0)
    assert torch.all(ustar > 0.0)


def test_kpp_like_vertical_mixing_responds_to_surface_buoyancy_flux_and_wind():
    state = sample_state(stable=False, shear_scale=5.0)
    params = sample_params()
    wet = torch.ones_like(state[2])
    dtype = state[0].dtype
    cfg = KppLikeConfig(K_background=1.0e-5, K_surface=1.0e-3, buoyancy_flux_scale=1.0e5, wind_mixing_scale=10.0)
    neutral = sample_forcing(dtype)
    destabilizing = (
        torch.zeros((3, 4), dtype=dtype),
        torch.zeros((4, 4), dtype=dtype),
        torch.full((3, 4), 2.0e-5, dtype=dtype),
        torch.zeros((3, 4), dtype=dtype),
    )
    stabilizing = (
        torch.zeros((3, 4), dtype=dtype),
        torch.zeros((4, 4), dtype=dtype),
        torch.full((3, 4), -2.0e-5, dtype=dtype),
        torch.zeros((3, 4), dtype=dtype),
    )
    windy = (
        torch.full((3, 4), 4.0e-3, dtype=dtype),
        torch.zeros((4, 4), dtype=dtype),
        torch.zeros((3, 4), dtype=dtype),
        torch.zeros((3, 4), dtype=dtype),
    )

    neutral_K = kpp_like_vertical_mixing(state, params, neutral, wet, True, 10.0, 35.0, 1.0e-6, cfg)[2]
    destabilizing_K = kpp_like_vertical_mixing(state, params, destabilizing, wet, True, 10.0, 35.0, 1.0e-6, cfg)[2]
    stabilizing_K = kpp_like_vertical_mixing(state, params, stabilizing, wet, True, 10.0, 35.0, 1.0e-6, cfg)[2]
    windy_K = kpp_like_vertical_mixing(state, params, windy, wet, True, 10.0, 35.0, 1.0e-6, cfg)[2]

    assert destabilizing_K[1:-1].mean() > neutral_K[1:-1].mean()
    assert windy_K[1:-1].mean() > neutral_K[1:-1].mean()
    assert stabilizing_K[1:-1].mean() < neutral_K[1:-1].mean()


def test_kpp_like_vertical_mixing_gradients_flow_through_forcing():
    state = sample_state(stable=True, shear_scale=2.0)
    params = sample_params()
    wet = torch.ones_like(state[2])
    dtype = state[0].dtype
    tau_x = torch.full((3, 4), 1.0e-3, dtype=dtype, requires_grad=True)
    tau_y = torch.zeros((4, 4), dtype=dtype, requires_grad=True)
    heat = torch.full((3, 4), 1.0e-5, dtype=dtype, requires_grad=True)
    salt = torch.zeros((3, 4), dtype=dtype, requires_grad=True)
    forcing = (tau_x, tau_y, heat, salt)

    K = kpp_like_vertical_mixing(state, params, forcing, wet, True, 10.0, 35.0, 1.0e-6)
    loss = sum(tensor.mean() for tensor in K)
    loss.backward()

    for tensor in forcing:
        assert tensor.grad is not None
        assert torch.isfinite(tensor.grad).all()
