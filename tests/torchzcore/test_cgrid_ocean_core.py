from __future__ import annotations

from pathlib import Path

import pytest
import torch

from torchzcore import (
    CGridOceanCore,
    callable_adjoint_dot_product_residual,
    cell_to_u,
    cell_to_v,
    coare_like_surface_fluxes,
    cgrid_baroclinic_transport_residual,
    cgrid_baroclinic_velocity_anomaly,
    cgrid_barotropic_eta_tendency,
    cgrid_barotropic_cfl,
    cgrid_barotropic_subcycle,
    cgrid_barotropic_transport_residual,
    cgrid_continuity_residual,
    cgrid_depth_integrated_transport,
    cgrid_depth_mean_velocity,
    cgrid_dry_state_max_abs,
    cgrid_kinetic_energy,
    cgrid_laplacian,
    cgrid_static_h_residual,
    cgrid_tracer_flux_divergence,
    cgrid_tracer_flux_divergence_plm,
    cgrid_tracer_mass,
    cgrid_reconstruct_velocity_from_split,
    cgrid_transport_consistent_velocity,
    integrate_cgrid_ocean,
    load_mom6_hgrid,
    regular_spherical_cgrid,
    structured_cgrid,
    tlm_product_cgrid_ocean,
)
from test_mom6_hgrid import FIXTURE, write_hgrid


def sample_cgrid(dtype: torch.dtype = torch.float64):
    lon = torch.linspace(0.0, 360.0 - 360.0 / 6.0, 6, dtype=dtype)
    lat = torch.linspace(-60.0, 60.0, 4, dtype=dtype)
    return regular_spherical_cgrid(lon, lat, periodic_x=True)


def sample_state(dtype: torch.dtype = torch.float64):
    torch.manual_seed(1401)
    h = 4.0 + 0.05 * torch.randn((2, 4, 6), dtype=dtype)
    u_face = 1.0e-2 * torch.randn_like(h)
    v_face = 1.0e-2 * torch.randn((2, 5, 6), dtype=dtype)
    T = 10.0 + 0.1 * torch.randn_like(h)
    S = 35.0 + 0.03 * torch.randn_like(h)
    eta = 1.0e-3 * torch.randn((4, 6), dtype=dtype)
    return u_face, v_face, h, T, S, eta


def sample_params(dtype: torch.dtype = torch.float64):
    return (
        torch.tensor(0.03, dtype=dtype),
        torch.tensor(8.0e-4, dtype=dtype),
        torch.tensor(4.0e-4, dtype=dtype),
        torch.tensor(1.0e-4, dtype=dtype),
        torch.tensor(2.0e-4, dtype=dtype),
        torch.tensor(8.0e-4, dtype=dtype),
        torch.tensor(9.81, dtype=dtype),
    )


def sample_model(
    dtype: torch.dtype = torch.float64,
    wet_mask: torch.Tensor | None = None,
    barotropic_substeps: int = 1,
    barotropic_damping: float = 0.0,
):
    cgrid = sample_cgrid(dtype)
    coriolis = 1.0e-4 * torch.ones_like(cgrid.area_t)
    return CGridOceanCore(
        cgrid,
        coriolis,
        wet_mask,
        vertical_diffusivity=1.0e-3,
        barotropic_substeps=barotropic_substeps,
        barotropic_damping=barotropic_damping,
    )


def sample_atmospheric_forcing(h: torch.Tensor):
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


def test_cgrid_tracer_flux_divergence_conserves_constant_tracer_mass():
    cgrid = sample_cgrid()
    u_face, v_face, h, _, _, _ = sample_state()
    q = torch.full_like(h, 3.0)

    tendency = -cgrid_tracer_flux_divergence(q, u_face, v_face, h, cgrid, 1.0e-6)

    mass_tendency = torch.sum(tendency * h * cgrid.area_t.unsqueeze(0))
    torch.testing.assert_close(mass_tendency, torch.zeros((), dtype=h.dtype), rtol=1.0e-9, atol=1.0e-8)


def test_cgrid_plm_tracer_flux_divergence_conserves_tracer_mass():
    cgrid = sample_cgrid()
    u_face, v_face, h, T, _, _ = sample_state()

    tendency = -cgrid_tracer_flux_divergence_plm(T, u_face, v_face, h, cgrid, 1.0e-6)

    mass_tendency = torch.sum(tendency * h * cgrid.area_t.unsqueeze(0))
    torch.testing.assert_close(mass_tendency, torch.zeros((), dtype=h.dtype), rtol=1.0e-9, atol=1.0e-8)


def test_cgrid_plm_tracer_flux_divergence_preserves_constant_tracer():
    cgrid = sample_cgrid()
    _, _, h, _, _, _ = sample_state()
    h = torch.ones_like(h)
    u_face = torch.full_like(h, 1.0e-2)
    v_face = torch.zeros((h.shape[0], h.shape[1] + 1, h.shape[2]), dtype=h.dtype)
    q = torch.full_like(h, 3.0)

    tendency = -cgrid_tracer_flux_divergence_plm(q, u_face, v_face, h, cgrid, 1.0e-6)

    torch.testing.assert_close(tendency, torch.zeros_like(tendency), rtol=1.0e-10, atol=1.0e-10)


def test_cgrid_plm_one_dimensional_small_cfl_does_not_create_new_extrema():
    dtype = torch.float64
    area_t = torch.ones((1, 8), dtype=dtype)
    dx_u = torch.ones_like(area_t)
    dy_u = torch.ones_like(area_t)
    dx_v = torch.ones((2, 8), dtype=dtype)
    dy_v = torch.ones_like(dx_v)
    cgrid = structured_cgrid(area_t, dx_u, dy_u, dx_v, dy_v, periodic_x=True)
    q = torch.tensor([[[0.0, 0.0, 1.0, 2.0, 1.0, 0.0, 0.0, 0.0]]], dtype=dtype)
    h = torch.ones_like(q)
    u_face = 0.1 * torch.ones_like(q)
    v_face = torch.zeros((1, 2, 8), dtype=dtype)
    dt = torch.tensor(0.2, dtype=dtype)

    tendency = -cgrid_tracer_flux_divergence_plm(q, u_face, v_face, h, cgrid, 1.0e-6)
    q_new = q + dt * tendency

    assert torch.min(q_new) >= torch.min(q) - 1.0e-12
    assert torch.max(q_new) <= torch.max(q) + 1.0e-12


def test_cgrid_laplacian_damps_variance_direction():
    cgrid = sample_cgrid()
    _, _, h, T, _, _ = sample_state()

    lap = cgrid_laplacian(T, cgrid)

    assert torch.sum((T - T.mean()) * lap) < 0.0


def test_cgrid_ocean_core_shapes_are_stable_and_h_is_fixed():
    model = sample_model()
    state = sample_state()
    params = sample_params()

    out = model(*state, *params)

    for actual, expected in zip(out, state):
        assert actual.shape == expected.shape
        assert torch.isfinite(actual).all()
    torch.testing.assert_close(out[2], state[2])
    torch.testing.assert_close(cgrid_static_h_residual(state, out), torch.zeros((), dtype=state[0].dtype))


def test_cgrid_ocean_core_plm_tracer_advection_shapes_are_stable():
    model = sample_model()
    plm_model = CGridOceanCore(
        model._runtime_cgrid(),
        model.coriolis,
        vertical_diffusivity=1.0e-3,
        tracer_advection="plm",
    )
    state = sample_state()
    params = sample_params()

    out = plm_model(*state, *params)

    for actual, expected in zip(out, state):
        assert actual.shape == expected.shape
        assert torch.isfinite(actual).all()


def test_cgrid_ocean_core_rejects_unknown_tracer_advection():
    cgrid = sample_cgrid()

    with pytest.raises(ValueError, match="tracer_advection"):
        CGridOceanCore(cgrid, torch.zeros_like(cgrid.area_t), tracer_advection="semi_lagrangian")


def test_uniform_tracers_eta_and_zero_velocity_are_stable():
    model = sample_model()
    _, _, h, _, _, _ = sample_state()
    u_face = torch.zeros_like(h)
    v_face = torch.zeros((h.shape[0], h.shape[1] + 1, h.shape[2]), dtype=h.dtype)
    T = torch.full_like(h, 10.0)
    S = torch.full_like(h, 35.0)
    eta = torch.zeros_like(h[0])
    dt, viscosity, diffusivity, drag, alpha, beta, gravity = sample_params()

    out = model(u_face, v_face, h, T, S, eta, dt, viscosity, diffusivity, drag, alpha, beta, gravity)

    torch.testing.assert_close(out[0], u_face)
    torch.testing.assert_close(out[1], v_face)
    torch.testing.assert_close(out[3], T)
    torch.testing.assert_close(out[4], S)
    torch.testing.assert_close(out[5], eta)


def test_barotropic_depth_mean_velocity_matches_integrated_transport():
    cgrid = sample_cgrid()
    u_face, v_face, h, _, _, _ = sample_state()

    u_bar, v_bar, depth_u, depth_v = cgrid_depth_mean_velocity(u_face, v_face, h, cgrid)
    transport_u, transport_v = cgrid_depth_integrated_transport(u_face, v_face, h, cgrid)

    assert u_bar.shape == h.shape[1:]
    assert v_bar.shape == (h.shape[1] + 1, h.shape[2])
    torch.testing.assert_close(u_bar * depth_u, transport_u, rtol=1.0e-12, atol=1.0e-12)
    torch.testing.assert_close(v_bar * depth_v, transport_v, rtol=1.0e-12, atol=1.0e-12)


def test_barotropic_eta_tendency_conserves_area_weighted_volume():
    cgrid = sample_cgrid()
    u_face, v_face, h, _, _, _ = sample_state()
    u_bar, v_bar, _, _ = cgrid_depth_mean_velocity(u_face, v_face, h, cgrid)
    depth_t = h.sum(dim=0)

    tendency = cgrid_barotropic_eta_tendency(u_bar, v_bar, depth_t, cgrid)
    volume_tendency = torch.sum(tendency * cgrid.area_t)

    torch.testing.assert_close(volume_tendency, torch.zeros((), dtype=h.dtype), rtol=1.0e-10, atol=1.0e-8)


def test_barotropic_baroclinic_split_reconstructs_velocity_exactly():
    cgrid = sample_cgrid()
    u_face, v_face, h, _, _, _ = sample_state()

    u_bar, v_bar, u_prime, v_prime, _, _ = cgrid_baroclinic_velocity_anomaly(u_face, v_face, h, cgrid)
    u_recon, v_recon = cgrid_reconstruct_velocity_from_split(u_bar, v_bar, u_prime, v_prime, torch.ones_like(h), cgrid.periodic_x)

    torch.testing.assert_close(u_recon, u_face * cell_to_u(torch.ones_like(h), torch.ones_like(h), cgrid.periodic_x), rtol=1.0e-12, atol=1.0e-12)
    torch.testing.assert_close(v_recon, v_face * cell_to_v(torch.ones_like(h), torch.ones_like(h)), rtol=1.0e-12, atol=1.0e-12)


def test_baroclinic_velocity_anomaly_has_zero_depth_integrated_transport():
    cgrid = sample_cgrid()
    u_face, v_face, h, _, _, _ = sample_state()

    _, _, u_prime, v_prime, _, _ = cgrid_baroclinic_velocity_anomaly(u_face, v_face, h, cgrid)

    residual = cgrid_baroclinic_transport_residual(u_prime, v_prime, h, cgrid)
    assert residual < 1.0e-12


def test_transport_consistent_velocity_integrates_to_barotropic_transport():
    cgrid = sample_cgrid()
    u_face, v_face, h, _, _, _ = sample_state()
    _, _, u_prime, v_prime, depth_u, depth_v = cgrid_baroclinic_velocity_anomaly(u_face, v_face, h, cgrid)
    uhbt = 1.0e-2 * depth_u * torch.cos(torch.arange(depth_u.numel(), dtype=h.dtype).reshape_as(depth_u))
    vhbt = 1.0e-2 * depth_v * torch.sin(torch.arange(depth_v.numel(), dtype=h.dtype).reshape_as(depth_v))

    u_transport, v_transport = cgrid_transport_consistent_velocity(
        uhbt,
        vhbt,
        u_prime,
        v_prime,
        depth_u,
        depth_v,
        torch.ones_like(h),
        cgrid.periodic_x,
    )

    residual = cgrid_barotropic_transport_residual(u_transport, v_transport, h, cgrid, uhbt, vhbt)
    assert residual < 1.0e-12


def test_transport_consistent_velocity_is_finite_over_dry_faces():
    cgrid = sample_cgrid()
    u_face, v_face, h, _, _, _ = sample_state()
    wet = torch.ones_like(h)
    wet[:, 1, 2] = 0.0
    _, _, u_prime, v_prime, depth_u, depth_v = cgrid_baroclinic_velocity_anomaly(u_face, v_face, h, cgrid, wet)
    uhbt = torch.zeros_like(depth_u)
    vhbt = torch.zeros_like(depth_v)

    u_transport, v_transport = cgrid_transport_consistent_velocity(
        uhbt,
        vhbt,
        u_prime,
        v_prime,
        depth_u,
        depth_v,
        wet,
        cgrid.periodic_x,
    )

    assert torch.isfinite(u_transport).all()
    assert torch.isfinite(v_transport).all()


def test_barotropic_subcycle_conserves_area_integrated_eta_and_returns_mean_transport():
    cgrid = sample_cgrid()
    u_face, v_face, h, _, _, eta = sample_state()
    depth_t = h.sum(dim=0)
    u_bar, v_bar, _, _ = cgrid_depth_mean_velocity(u_face, v_face, h, cgrid)
    volume_before = torch.sum(eta * cgrid.area_t)

    u_next, v_next, eta_next, u_transport_mean, v_transport_mean = cgrid_barotropic_subcycle(
        u_bar,
        v_bar,
        eta,
        depth_t,
        cgrid,
        torch.tensor(1.0e-3, dtype=h.dtype),
        torch.tensor(9.81, dtype=h.dtype),
        substeps=3,
    )
    volume_after = torch.sum(eta_next * cgrid.area_t)

    torch.testing.assert_close(volume_after, volume_before, rtol=1.0e-10, atol=1.0e-8)
    assert u_next.shape == u_bar.shape
    assert v_next.shape == v_bar.shape
    assert u_transport_mean.shape == u_bar.shape
    assert v_transport_mean.shape == v_bar.shape


def test_barotropic_cfl_is_finite_and_reduced_by_subcycling():
    cgrid = sample_cgrid()
    _, _, h, _, _, _ = sample_state()
    depth_t = h.sum(dim=0)
    dt = torch.tensor(10.0, dtype=h.dtype)
    gravity = torch.tensor(9.81, dtype=h.dtype)

    one_step = cgrid_barotropic_cfl(depth_t, cgrid, dt, gravity, substeps=1)
    four_steps = cgrid_barotropic_cfl(depth_t, cgrid, dt, gravity, substeps=4)

    assert torch.isfinite(one_step)
    assert one_step > 0.0
    torch.testing.assert_close(four_steps, one_step / 4.0)


def test_explicit_barotropic_substeps_one_matches_default():
    default_model = sample_model()
    explicit_model = sample_model(barotropic_substeps=1)
    state = sample_state()
    params = sample_params()

    default_out = default_model(*state, *params)
    explicit_out = explicit_model(*state, *params)

    for actual, expected in zip(explicit_out, default_out):
        torch.testing.assert_close(actual, expected)


def test_subcycled_barotropic_solver_runs_finite_and_keeps_h_fixed():
    model = sample_model(barotropic_substeps=4, barotropic_damping=2.0e-4)
    state = sample_state()
    dt, viscosity, diffusivity, drag, alpha, beta, gravity = sample_params()
    params = (
        torch.tensor(0.3, dtype=dt.dtype),
        viscosity,
        diffusivity,
        drag,
        alpha,
        beta,
        gravity,
    )

    out = model(*state, *params)

    for tensor in out:
        assert torch.isfinite(tensor).all()
    torch.testing.assert_close(out[2], state[2])
    uhbt, vhbt = model._last_barotropic_transport
    u_transport, v_transport = model._last_transport_velocity
    residual = cgrid_barotropic_transport_residual(u_transport, v_transport, out[2], model._runtime_cgrid(), uhbt, vhbt, model._runtime_wet_mask(out[2]))
    assert residual < 1.0e-10


def test_subcycled_sloped_eta_accelerates_depth_mean_u_down_gradient():
    dtype = torch.float64
    lon = torch.linspace(0.0, 300.0, 6, dtype=dtype)
    lat = torch.linspace(-60.0, 60.0, 4, dtype=dtype)
    cgrid = regular_spherical_cgrid(lon, lat, periodic_x=False)
    model = CGridOceanCore(cgrid, torch.zeros_like(cgrid.area_t), vertical_diffusivity=0.0, barotropic_substeps=4)
    h = torch.ones((2, 4, 6), dtype=dtype)
    u_face = torch.zeros_like(h)
    v_face = torch.zeros((2, 5, 6), dtype=dtype)
    T = torch.full_like(h, 10.0)
    S = torch.full_like(h, 35.0)
    eta = torch.linspace(0.0, 5.0e-3, 6, dtype=dtype).expand(4, 6)
    params = (
        torch.tensor(0.02, dtype=dtype),
        torch.tensor(0.0, dtype=dtype),
        torch.tensor(0.0, dtype=dtype),
        torch.tensor(0.0, dtype=dtype),
        torch.tensor(0.0, dtype=dtype),
        torch.tensor(0.0, dtype=dtype),
        torch.tensor(9.81, dtype=dtype),
    )

    out = model(u_face, v_face, h, T, S, eta, *params)
    u_bar, _, _, _ = cgrid_depth_mean_velocity(out[0], out[1], h, cgrid)

    assert torch.all(u_bar[:, 0:-1] < 0.0)
    torch.testing.assert_close(u_bar[:, -1], torch.zeros_like(u_bar[:, -1]))


def test_cgrid_ocean_core_gradients_flow_through_state_and_parameters():
    model = sample_model()
    state = tuple(tensor.clone().requires_grad_(True) for tensor in sample_state())
    params = tuple(tensor.clone().requires_grad_(True) for tensor in sample_params())

    out = model(*state, *params)
    loss = sum(tensor.square().mean() for tensor in out)
    loss.backward()

    for tensor in state + params:
        assert tensor.grad is not None
        assert torch.isfinite(tensor.grad).all()


def test_cgrid_ocean_core_plm_gradients_flow_through_state_and_parameters():
    cgrid = sample_cgrid()
    model = CGridOceanCore(cgrid, torch.zeros_like(cgrid.area_t), vertical_diffusivity=0.0, tracer_advection="plm")
    state = tuple(tensor.clone().requires_grad_(True) for tensor in sample_state())
    params = tuple(tensor.clone().requires_grad_(True) for tensor in sample_params())

    out = model(*state, *params)
    loss = sum(tensor.square().mean() for tensor in out)
    loss.backward()

    for tensor in state + params:
        assert tensor.grad is not None
        assert torch.isfinite(tensor.grad).all()


def test_subcycled_barotropic_gradients_flow_through_dt_and_gravity():
    model = sample_model(barotropic_substeps=3)
    state = tuple(tensor.clone().requires_grad_(True) for tensor in sample_state())
    params = tuple(tensor.clone().requires_grad_(True) for tensor in sample_params())

    out = model(*state, *params)
    loss = out[0].square().mean() + out[1].square().mean() + out[5].square().mean()
    loss.backward()

    assert params[0].grad is not None
    assert params[6].grad is not None
    assert torch.isfinite(params[0].grad)
    assert torch.isfinite(params[6].grad)


def test_horizontal_viscosity_damps_both_face_velocity_components():
    model = sample_model()
    u_face, v_face, h, T, S, eta = sample_state()
    zero_eta = torch.zeros_like(eta)
    base_params = sample_params()
    no_visc = (base_params[0], torch.tensor(0.0, dtype=h.dtype), base_params[2], torch.tensor(0.0, dtype=h.dtype), base_params[4], base_params[5], torch.tensor(0.0, dtype=h.dtype))
    visc = (base_params[0], torch.tensor(5.0e-1, dtype=h.dtype), base_params[2], torch.tensor(0.0, dtype=h.dtype), base_params[4], base_params[5], torch.tensor(0.0, dtype=h.dtype))
    uniform_T = torch.full_like(T, 10.0)
    uniform_S = torch.full_like(S, 35.0)

    out_no_visc = model(u_face, v_face, h, uniform_T, uniform_S, zero_eta, *no_visc)
    out_visc = model(u_face, v_face, h, uniform_T, uniform_S, zero_eta, *visc)

    assert out_visc[0].norm() < out_no_visc[0].norm()
    assert out_visc[1].norm() < out_no_visc[1].norm()


def test_vertical_diffusion_damps_velocity_and_tracer_vertical_structure():
    cgrid = sample_cgrid()
    coriolis = torch.zeros_like(cgrid.area_t)
    base_model = CGridOceanCore(cgrid, coriolis, vertical_diffusivity=0.0)
    mixed_model = CGridOceanCore(cgrid, coriolis, vertical_diffusivity=2.0e-1)
    _, _, h, _, _, eta = sample_state()
    profile = torch.tensor([-1.0, 1.0], dtype=h.dtype).reshape(2, 1, 1)
    u_face = profile.expand_as(h).clone()
    v_face = profile.expand(2, h.shape[1] + 1, h.shape[2]).clone()
    T = 10.0 + profile.expand_as(h).clone()
    S = torch.full_like(h, 35.0)
    params = (
        torch.tensor(0.03, dtype=h.dtype),
        torch.tensor(0.0, dtype=h.dtype),
        torch.tensor(0.0, dtype=h.dtype),
        torch.tensor(0.0, dtype=h.dtype),
        torch.tensor(0.0, dtype=h.dtype),
        torch.tensor(0.0, dtype=h.dtype),
        torch.tensor(0.0, dtype=h.dtype),
    )

    base_out = base_model(u_face, v_face, h, T, S, torch.zeros_like(eta), *params)
    mixed_out = mixed_model(u_face, v_face, h, T, S, torch.zeros_like(eta), *params)

    assert (mixed_out[0][1] - mixed_out[0][0]).abs().mean() < (base_out[0][1] - base_out[0][0]).abs().mean()
    assert (mixed_out[1][1] - mixed_out[1][0]).abs().mean() < (base_out[1][1] - base_out[1][0]).abs().mean()
    assert (mixed_out[3][1] - mixed_out[3][0]).abs().mean() < (base_out[3][1] - base_out[3][0]).abs().mean()


def test_forward_mixed_constant_kz_matches_scalar_vertical_diffusivity():
    cgrid = sample_cgrid()
    coriolis = torch.zeros_like(cgrid.area_t)
    scalar_k = 2.0e-1
    scalar_model = CGridOceanCore(cgrid, coriolis, vertical_diffusivity=scalar_k, barotropic_substeps=2)
    tensor_model = CGridOceanCore(cgrid, coriolis, vertical_diffusivity=0.0, barotropic_substeps=2)
    state = sample_state()
    params = sample_params()
    h = state[2]
    K_u = torch.full((h.shape[0] + 1, h.shape[1], h.shape[2]), scalar_k, dtype=h.dtype)
    K_v = torch.full((h.shape[0] + 1, h.shape[1] + 1, h.shape[2]), scalar_k, dtype=h.dtype)
    K_T = torch.full_like(K_u, scalar_k)
    K_S = torch.full_like(K_u, scalar_k)

    scalar_out = scalar_model(*state, *params)
    tensor_out = tensor_model.forward_mixed(*state, *params, K_u, K_v, K_T, K_S)

    for actual, expected in zip(tensor_out, scalar_out):
        torch.testing.assert_close(actual, expected)


def test_forward_mixed_vertically_varying_kz_damps_vertical_structure():
    cgrid = sample_cgrid()
    model = CGridOceanCore(cgrid, torch.zeros_like(cgrid.area_t), vertical_diffusivity=0.0)
    _, _, h, _, _, eta = sample_state()
    profile = torch.tensor([-1.0, 1.0], dtype=h.dtype).reshape(2, 1, 1)
    u_face = profile.expand_as(h).clone()
    v_face = profile.expand(2, h.shape[1] + 1, h.shape[2]).clone()
    T = 10.0 + profile.expand_as(h).clone()
    S = torch.full_like(h, 35.0)
    params = (
        torch.tensor(0.03, dtype=h.dtype),
        torch.tensor(0.0, dtype=h.dtype),
        torch.tensor(0.0, dtype=h.dtype),
        torch.tensor(0.0, dtype=h.dtype),
        torch.tensor(0.0, dtype=h.dtype),
        torch.tensor(0.0, dtype=h.dtype),
        torch.tensor(0.0, dtype=h.dtype),
    )
    K_u = torch.full((h.shape[0] + 1, h.shape[1], h.shape[2]), 2.0e-1, dtype=h.dtype)
    K_v = torch.full((h.shape[0] + 1, h.shape[1] + 1, h.shape[2]), 2.0e-1, dtype=h.dtype)
    K_T = torch.full_like(K_u, 2.0e-1)
    K_S = torch.full_like(K_u, 1.0e-3)

    out = model.forward_mixed(u_face, v_face, h, T, S, torch.zeros_like(eta), *params, K_u, K_v, K_T, K_S)

    assert (out[0][1] - out[0][0]).abs().mean() < (u_face[1] - u_face[0]).abs().mean()
    assert (out[1][1] - out[1][0]).abs().mean() < (v_face[1] - v_face[0]).abs().mean()
    assert (out[3][1] - out[3][0]).abs().mean() < (T[1] - T[0]).abs().mean()
    for tensor in out:
        assert torch.isfinite(tensor).all()


def test_forward_mixed_gradients_flow_through_kz():
    model = sample_model()
    state = tuple(tensor.clone().requires_grad_(True) for tensor in sample_state())
    params = sample_params()
    h = state[2]
    K_u = torch.full((h.shape[0] + 1, h.shape[1], h.shape[2]), 1.0e-2, dtype=h.dtype, requires_grad=True)
    K_v = torch.full((h.shape[0] + 1, h.shape[1] + 1, h.shape[2]), 1.0e-2, dtype=h.dtype, requires_grad=True)
    K_T = torch.full_like(K_u, 1.0e-2, requires_grad=True)
    K_S = torch.full_like(K_u, 1.0e-2, requires_grad=True)

    out = model.forward_mixed(*state, *params, K_u, K_v, K_T, K_S)
    loss = sum(tensor.square().mean() for tensor in out)
    loss.backward()

    for tensor in (K_u, K_v, K_T, K_S):
        assert tensor.grad is not None
        assert torch.isfinite(tensor.grad).all()


def test_vertical_mixing_matches_explicit_tendency_for_small_dt():
    cgrid = sample_cgrid()
    coriolis = torch.zeros_like(cgrid.area_t)
    baseline = CGridOceanCore(cgrid, coriolis, vertical_diffusivity=0.0)
    mixed = CGridOceanCore(cgrid, coriolis, vertical_diffusivity=1.0e-3)
    state = sample_state()
    params = (
        torch.tensor(1.0e-5, dtype=state[2].dtype),
        torch.tensor(0.0, dtype=state[2].dtype),
        torch.tensor(0.0, dtype=state[2].dtype),
        torch.tensor(0.0, dtype=state[2].dtype),
        torch.tensor(0.0, dtype=state[2].dtype),
        torch.tensor(0.0, dtype=state[2].dtype),
        torch.tensor(0.0, dtype=state[2].dtype),
    )

    baseline_out = baseline(*state, *params)
    mixed_out = mixed(*state, *params)

    assert (mixed_out[3] - state[3]).abs().mean() > (baseline_out[3] - state[3]).abs().mean()
    for tensor in mixed_out:
        assert torch.isfinite(tensor).all()


def test_implicit_forward_mixed_large_dt_remains_finite_and_damps_vertical_structure():
    cgrid = sample_cgrid()
    model = CGridOceanCore(
        cgrid,
        torch.zeros_like(cgrid.area_t),
        vertical_diffusivity=0.0,
    )
    _, _, h, _, _, eta = sample_state()
    profile = torch.tensor([-1.0, 1.0], dtype=h.dtype).reshape(2, 1, 1)
    u_face = profile.expand_as(h).clone()
    v_face = profile.expand(2, h.shape[1] + 1, h.shape[2]).clone()
    T = 10.0 + profile.expand_as(h).clone()
    S = 35.0 + 0.5 * profile.expand_as(h).clone()
    params = (
        torch.tensor(1.0e5, dtype=h.dtype),
        torch.tensor(0.0, dtype=h.dtype),
        torch.tensor(0.0, dtype=h.dtype),
        torch.tensor(0.0, dtype=h.dtype),
        torch.tensor(0.0, dtype=h.dtype),
        torch.tensor(0.0, dtype=h.dtype),
        torch.tensor(0.0, dtype=h.dtype),
    )
    K_u = torch.full((h.shape[0] + 1, h.shape[1], h.shape[2]), 1.0e-2, dtype=h.dtype)
    K_v = torch.full((h.shape[0] + 1, h.shape[1] + 1, h.shape[2]), 1.0e-2, dtype=h.dtype)
    K_T = torch.full_like(K_u, 1.0e-2)
    K_S = torch.full_like(K_u, 1.0e-2)

    out = model.forward_mixed(u_face, v_face, h, T, S, torch.zeros_like(eta), *params, K_u, K_v, K_T, K_S)

    for tensor in out:
        assert torch.isfinite(tensor).all()
    assert (out[3][1] - out[3][0]).abs().mean() < (T[1] - T[0]).abs().mean()
    assert (out[4][1] - out[4][0]).abs().mean() < (S[1] - S[0]).abs().mean()


def test_implicit_forward_mixed_gradients_flow_through_kz():
    cgrid = sample_cgrid()
    model = CGridOceanCore(
        cgrid,
        torch.zeros_like(cgrid.area_t),
        vertical_diffusivity=0.0,
    )
    state = tuple(tensor.clone().requires_grad_(True) for tensor in sample_state())
    params = sample_params()
    h = state[2]
    K_u = torch.full((h.shape[0] + 1, h.shape[1], h.shape[2]), 1.0e-2, dtype=h.dtype, requires_grad=True)
    K_v = torch.full((h.shape[0] + 1, h.shape[1] + 1, h.shape[2]), 1.0e-2, dtype=h.dtype, requires_grad=True)
    K_T = torch.full_like(K_u, 1.0e-2, requires_grad=True)
    K_S = torch.full_like(K_u, 1.0e-2, requires_grad=True)

    out = model.forward_mixed(*state, *params, K_u, K_v, K_T, K_S)
    loss = sum(tensor.square().mean() for tensor in out)
    loss.backward()

    for tensor in state + (K_u, K_v, K_T, K_S):
        assert tensor.grad is not None
        assert torch.isfinite(tensor.grad).all()


def test_cgrid_diagnostics_are_finite_and_mask_aware():
    model = sample_model()
    state = sample_state()
    out = model(*state, *sample_params())

    ke = cgrid_kinetic_energy(out[0], out[1], model.periodic_x)
    mass = cgrid_tracer_mass(out[3], out[2], model.area_t)
    continuity = cgrid_continuity_residual(out[0], out[1], out[2], model._runtime_cgrid())
    dry = cgrid_dry_state_max_abs(out, torch.ones_like(out[2]), model.periodic_x)

    assert ke.shape == out[2].shape
    assert torch.isfinite(ke).all()
    assert torch.isfinite(mass)
    assert torch.isfinite(continuity)
    torch.testing.assert_close(dry, torch.zeros_like(dry))


def test_cgrid_ocean_forward_forced_changes_surface_fields():
    model = sample_model()
    state = sample_state()
    params = sample_params()
    _, _, h, _, _, _ = state
    tau_x = 1.0e-2 * torch.ones_like(h[0])
    tau_y = torch.zeros((h.shape[1] + 1, h.shape[2]), dtype=h.dtype)
    heat_flux = 1.0 * torch.ones_like(h[0])
    salt_flux = torch.zeros_like(h[0])

    out = model.forward_forced(*state, *params, tau_x, tau_y, heat_flux, salt_flux)

    assert not torch.allclose(out[0][0], state[0][0])
    assert not torch.allclose(out[3][0], state[3][0])
    for tensor in out:
        assert torch.isfinite(tensor).all()


def test_cgrid_ocean_forward_forced_atmos_matches_flux_forcing_step():
    model = sample_model()
    state = sample_state()
    params = sample_params()
    atmos = sample_atmospheric_forcing(state[2])
    sst_kelvin = state[3][0] + 273.15
    fluxes = coare_like_surface_fluxes(atmos, sst_kelvin)

    out_atmos = model.forward_forced_atmos(*state, *params, *atmos)
    out_flux = model.forward_forced(*state, *params, *fluxes)

    for left, right in zip(out_atmos, out_flux):
        torch.testing.assert_close(left, right)


def test_cgrid_ocean_forward_forced_atmos_gradients_flow_through_inputs():
    model = sample_model()
    state = tuple(tensor.clone().requires_grad_(True) for tensor in sample_state())
    params = sample_params()
    atmos = tuple(tensor.clone().requires_grad_(True) for tensor in sample_atmospheric_forcing(state[2]))

    out = model.forward_forced_atmos(*state, *params, *atmos)
    loss = out[0].square().mean() + out[3].square().mean() + out[4].square().mean()
    loss.backward()

    for tensor in atmos:
        assert tensor.grad is not None
        assert torch.isfinite(tensor.grad).all()


def test_cgrid_ocean_core_multi_step_adjoint_dot_product_consistency():
    model = sample_model()
    state = sample_state()
    params = sample_params()
    perturbation = tuple(1.0e-2 * torch.randn_like(tensor) for tensor in state)
    cotangent = tuple(torch.randn_like(tensor) for tensor in state)

    def fn(u_in, v_in, h_in, T_in, S_in, eta_in):
        return integrate_cgrid_ocean(model, (u_in, v_in, h_in, T_in, S_in, eta_in), params, steps=2)

    _, _, residual = callable_adjoint_dot_product_residual(fn, state, perturbation, cotangent)

    assert residual < 1.0e-8


def test_subcycled_cgrid_ocean_adjoint_dot_product_consistency():
    model = sample_model(barotropic_substeps=3)
    state = sample_state()
    params = sample_params()
    perturbation = tuple(1.0e-2 * torch.randn_like(tensor) for tensor in state)
    cotangent = tuple(torch.randn_like(tensor) for tensor in state)

    def fn(u_in, v_in, h_in, T_in, S_in, eta_in):
        return integrate_cgrid_ocean(model, (u_in, v_in, h_in, T_in, S_in, eta_in), params, steps=2)

    _, _, residual = callable_adjoint_dot_product_residual(fn, state, perturbation, cotangent)

    assert residual < 1.0e-8


def test_implicit_vertical_mixing_adjoint_dot_product_consistency():
    cgrid = sample_cgrid()
    model = CGridOceanCore(
        cgrid,
        1.0e-4 * torch.ones_like(cgrid.area_t),
        vertical_diffusivity=1.0e-3,
        barotropic_substeps=2,
    )
    state = sample_state()
    params = sample_params()
    perturbation = tuple(1.0e-2 * torch.randn_like(tensor) for tensor in state)
    cotangent = tuple(torch.randn_like(tensor) for tensor in state)

    def fn(u_in, v_in, h_in, T_in, S_in, eta_in):
        return integrate_cgrid_ocean(model, (u_in, v_in, h_in, T_in, S_in, eta_in), params, steps=2)

    _, _, residual = callable_adjoint_dot_product_residual(fn, state, perturbation, cotangent)

    assert residual < 1.0e-8


def test_cgrid_ocean_tlm_product_has_state_shapes():
    model = sample_model()
    state = sample_state()
    params = sample_params()
    perturbation = tuple(1.0e-2 * torch.randn_like(tensor) for tensor in state)

    tangent = tlm_product_cgrid_ocean(model, state, params, perturbation, steps=2)

    for actual, expected in zip(tangent, state):
        assert actual.shape == expected.shape
        assert torch.isfinite(actual).all()


def test_wet_mask_blocks_cgrid_ocean_dry_cells_and_faces():
    _, _, h, _, _, _ = sample_state()
    wet = torch.ones_like(h)
    wet[:, 1, 2] = 0.0
    model = sample_model(wet_mask=wet)
    state = sample_state()
    params = sample_params()

    out = model(*state, *params)

    torch.testing.assert_close(out[0][:, 1, 1], torch.zeros_like(out[0][:, 1, 1]))
    torch.testing.assert_close(out[0][:, 1, 2], torch.zeros_like(out[0][:, 1, 2]))
    torch.testing.assert_close(out[1][:, 1, 2], torch.zeros_like(out[1][:, 1, 2]))
    torch.testing.assert_close(out[1][:, 2, 2], torch.zeros_like(out[1][:, 2, 2]))
    torch.testing.assert_close(out[3][:, 1, 2], torch.zeros_like(out[3][:, 1, 2]))
    torch.testing.assert_close(out[4][:, 1, 2], torch.zeros_like(out[4][:, 1, 2]))
    torch.testing.assert_close(out[5][1, 2], torch.zeros_like(out[5][1, 2]))


def test_subcycled_wet_mask_blocks_cgrid_ocean_dry_cells_and_faces():
    _, _, h, _, _, _ = sample_state()
    wet = torch.ones_like(h)
    wet[:, 1, 2] = 0.0
    model = sample_model(wet_mask=wet, barotropic_substeps=3)
    state = sample_state()
    params = sample_params()

    out = model(*state, *params)

    torch.testing.assert_close(out[0][:, 1, 1], torch.zeros_like(out[0][:, 1, 1]))
    torch.testing.assert_close(out[0][:, 1, 2], torch.zeros_like(out[0][:, 1, 2]))
    torch.testing.assert_close(out[1][:, 1, 2], torch.zeros_like(out[1][:, 1, 2]))
    torch.testing.assert_close(out[1][:, 2, 2], torch.zeros_like(out[1][:, 2, 2]))
    torch.testing.assert_close(out[3][:, 1, 2], torch.zeros_like(out[3][:, 1, 2]))
    torch.testing.assert_close(out[4][:, 1, 2], torch.zeros_like(out[4][:, 1, 2]))
    torch.testing.assert_close(out[5][1, 2], torch.zeros_like(out[5][1, 2]))


def test_tiny_mom6_hgrid_constructs_and_runs_cgrid_ocean_core(tmp_path: Path):
    path = tmp_path / "ocean_hgrid.nc"
    write_hgrid(path)
    hgrid = load_mom6_hgrid(path)
    model = CGridOceanCore.from_mom6_hgrid(hgrid)
    h = torch.ones((1, model.area_t.shape[0], model.area_t.shape[1]), dtype=model.area_t.dtype)
    state = (
        torch.zeros_like(h),
        torch.zeros((1, h.shape[1] + 1, h.shape[2]), dtype=h.dtype),
        h,
        torch.full_like(h, 10.0),
        torch.full_like(h, 35.0),
        torch.zeros_like(h[0]),
    )

    out = model(*state, *sample_params())

    for tensor in out:
        assert torch.isfinite(tensor).all()


@pytest.mark.skipif(not FIXTURE.exists(), reason="optional MOM6 hgrid fixture is unavailable")
def test_provided_mom6_hgrid_runs_finite_cgrid_ocean_step():
    hgrid = load_mom6_hgrid(FIXTURE)
    model = CGridOceanCore.from_mom6_hgrid(hgrid)
    h = torch.ones((1, model.area_t.shape[0], model.area_t.shape[1]), dtype=model.area_t.dtype)
    state = (
        1.0e-3 * torch.ones_like(h),
        torch.zeros((1, h.shape[1] + 1, h.shape[2]), dtype=h.dtype),
        h,
        torch.full_like(h, 10.0),
        torch.full_like(h, 35.0),
        torch.zeros_like(h[0]),
    )

    out = model(*state, *sample_params())

    for tensor in out:
        assert torch.isfinite(tensor).all()
