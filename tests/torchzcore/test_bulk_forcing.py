from __future__ import annotations

import torch

from torchzcore import (
    adjoint_product_bulk_conversion,
    coare_like_surface_fluxes,
    inner_product,
    jvp_finite_difference_residual,
    tlm_product_bulk_conversion,
)


def sample_atmospheric_forcing(dtype: torch.dtype = torch.float64):
    ny = 4
    nx = 5
    u10 = torch.full((ny, nx), 6.0, dtype=dtype)
    v10 = torch.full((ny, nx), 3.0, dtype=dtype)
    t_air = torch.full((ny, nx), 288.0, dtype=dtype)
    q_air = torch.full((ny, nx), 0.010, dtype=dtype)
    p_air = torch.full((ny, nx), 101325.0, dtype=dtype)
    sw_down = torch.full((ny, nx), 220.0, dtype=dtype)
    lw_down = torch.full((ny, nx), 340.0, dtype=dtype)
    precip = torch.full((ny, nx), 1.0e-7, dtype=dtype)
    return u10, v10, t_air, q_air, p_air, sw_down, lw_down, precip


def sample_sst(dtype: torch.dtype = torch.float64):
    return torch.full((4, 5), 289.5, dtype=dtype)


def test_coare_like_zero_wind_has_zero_stress():
    forcing = list(sample_atmospheric_forcing())
    forcing[0] = torch.zeros_like(forcing[0])
    forcing[1] = torch.zeros_like(forcing[1])
    tau_x, tau_y, _, _ = coare_like_surface_fluxes(tuple(forcing), sample_sst())

    torch.testing.assert_close(tau_x, torch.zeros_like(tau_x), atol=1.0e-12, rtol=0.0)
    torch.testing.assert_close(tau_y, torch.zeros_like(tau_y), atol=1.0e-12, rtol=0.0)


def test_stress_magnitude_increases_with_wind_speed():
    base = sample_atmospheric_forcing()
    strong = list(base)
    strong[0] = 2.0 * strong[0]
    strong[1] = 2.0 * strong[1]
    tau_x_base, tau_y_base, _, _ = coare_like_surface_fluxes(base, sample_sst())
    tau_x_strong, tau_y_strong, _, _ = coare_like_surface_fluxes(tuple(strong), sample_sst())

    mag_base = torch.sqrt(tau_x_base.square() + tau_y_base.square())
    mag_strong = torch.sqrt(tau_x_strong.square() + tau_y_strong.square())
    assert torch.all(mag_strong > mag_base)


def test_precipitation_increase_freshens_surface_flux():
    base = sample_atmospheric_forcing()
    rainy = list(base)
    rainy[7] = 5.0 * rainy[7]
    _, _, _, salt_base = coare_like_surface_fluxes(base, sample_sst())
    _, _, _, salt_rain = coare_like_surface_fluxes(tuple(rainy), sample_sst())

    assert torch.all(salt_rain < salt_base)


def test_bulk_tlm_matches_centered_finite_difference():
    atmospheric = sample_atmospheric_forcing()
    sst = sample_sst()
    perturbation = tuple(torch.randn_like(tensor) for tensor in atmospheric)

    def fn(*fields):
        return coare_like_surface_fluxes(fields, sst)

    residual = jvp_finite_difference_residual(
        fn,
        atmospheric,
        perturbation,
        eps=torch.tensor(1.0e-6, dtype=sst.dtype),
    )
    assert residual < 1.0e-6

    tlm = tlm_product_bulk_conversion(fn, atmospheric, perturbation)
    assert all(torch.isfinite(tensor).all() for tensor in tlm)


def test_bulk_adjoint_dot_product_consistency():
    atmospheric = sample_atmospheric_forcing()
    sst = sample_sst()
    perturbation = tuple(torch.randn_like(tensor) for tensor in atmospheric)
    cotangent = tuple(torch.randn_like(tensor) for tensor in coare_like_surface_fluxes(atmospheric, sst))

    def fn(*fields):
        return coare_like_surface_fluxes(fields, sst)

    tangent = tlm_product_bulk_conversion(fn, atmospheric, perturbation)
    adjoint = adjoint_product_bulk_conversion(fn, atmospheric, cotangent)

    lhs = inner_product(tangent, cotangent)
    rhs = inner_product(perturbation, adjoint)
    assert torch.abs(lhs - rhs) < 1.0e-9
