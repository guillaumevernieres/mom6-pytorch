"""Regression tests for single-column mode."""
from __future__ import annotations

import pytest
import torch

from torchzcore import (
    cell_gradient_to_u,
    cell_gradient_to_v,
    cgrid_thickness_flux_divergence,
    cgrid_tracer_flux_divergence,
    integrate_cgrid_ocean,
    kpp_like_vertical_mixing,
)
from torchzcore.single_column import (
    make_single_column_core,
    single_column_cgrid,
    single_column_state,
)


def _params(dtype: torch.dtype = torch.float64):
    return (
        torch.tensor(0.03, dtype=dtype),     # dt
        torch.tensor(8.0e-4, dtype=dtype),   # viscosity
        torch.tensor(4.0e-4, dtype=dtype),   # diffusivity
        torch.tensor(1.0e-4, dtype=dtype),   # drag
        torch.tensor(2.0e-4, dtype=dtype),   # alpha
        torch.tensor(8.0e-4, dtype=dtype),   # beta
        torch.tensor(9.81, dtype=dtype),     # gravity
    )


class TestSingleColumnGrid:
    def test_shapes(self):
        cgrid = single_column_cgrid()
        assert cgrid.area_t.shape == (1, 1)
        assert cgrid.dx_u.shape == (1, 1)
        assert cgrid.dy_u.shape == (1, 1)
        assert cgrid.dx_v.shape == (2, 1)
        assert cgrid.dy_v.shape == (2, 1)

    def test_not_periodic(self):
        assert not single_column_cgrid().periodic_x

    def test_positive_metrics(self):
        cgrid = single_column_cgrid()
        assert (cgrid.area_t > 0).all()
        assert (cgrid.dx_u > 0).all()
        assert (cgrid.dy_u > 0).all()
        assert (cgrid.dy_v > 0).all()


class TestSingleColumnState:
    def test_shapes(self):
        nz = 5
        u_face, v_face, h, T, S, eta = single_column_state(nz, depth=100.0)
        assert u_face.shape == (nz, 1, 1)
        assert v_face.shape == (nz, 2, 1)
        assert h.shape == (nz, 1, 1)
        assert T.shape == (nz, 1, 1)
        assert S.shape == (nz, 1, 1)
        assert eta.shape == (1, 1)

    def test_uniform_h(self):
        nz, depth = 4, 100.0
        _, _, h, _, _, _ = single_column_state(nz, depth=depth)
        expected = torch.full((nz, 1, 1), depth / nz, dtype=torch.float64)
        torch.testing.assert_close(h, expected)

    def test_zero_velocity(self):
        u, v, _, _, _, eta = single_column_state(6)
        assert u.abs().max() == 0
        assert v.abs().max() == 0
        assert eta.abs().max() == 0

    def test_profile_1d_input(self):
        nz = 4
        T_prof = torch.tensor([20.0, 15.0, 10.0, 5.0], dtype=torch.float64)
        _, _, _, T, _, _ = single_column_state(nz, T_init=T_prof)
        assert T.shape == (nz, 1, 1)
        torch.testing.assert_close(T.squeeze(), T_prof)

    def test_profile_length_mismatch_raises(self):
        with pytest.raises(ValueError, match="profile length"):
            single_column_state(4, T_init=torch.ones(3))


class TestForwardRun:
    def test_no_error(self):
        model, state = make_single_column_core(5, depth=100.0, vertical_diffusivity=1.0e-3)
        out = model(*state, *_params())
        assert len(out) == 6

    def test_output_shapes(self):
        nz = 8
        model, state = make_single_column_core(nz, depth=200.0)
        u_new, v_new, h_new, T_new, S_new, eta_new = model(*state, *_params())
        assert u_new.shape == (nz, 1, 1)
        assert v_new.shape == (nz, 2, 1)
        assert h_new.shape == (nz, 1, 1)
        assert T_new.shape == (nz, 1, 1)
        assert S_new.shape == (nz, 1, 1)
        assert eta_new.shape == (1, 1)

    def test_output_finite(self):
        model, state = make_single_column_core(10, depth=500.0, vertical_diffusivity=1.0e-3)
        out = integrate_cgrid_ocean(model, state, _params(), steps=5)
        for t in out:
            assert torch.isfinite(t).all(), f"Non-finite in tensor of shape {t.shape}"

    def test_h_conserved(self):
        """Layer thickness must not change: no horizontal transport in 1×1 grid."""
        nz = 6
        model, state = make_single_column_core(nz, depth=120.0)
        out = integrate_cgrid_ocean(model, state, _params(), steps=10)
        torch.testing.assert_close(out[2], state[2], rtol=1.0e-10, atol=1.0e-10)


class TestHorizontalLeakage:
    """Verify that all horizontal-only tendencies are identically zero for 1×1."""

    def test_thickness_flux_divergence_zero(self):
        nz = 5
        cgrid = single_column_cgrid()
        u_face, v_face, h, _, _, _ = single_column_state(nz)
        div = cgrid_thickness_flux_divergence(u_face, v_face, h, cgrid)
        torch.testing.assert_close(div, torch.zeros_like(div))

    def test_tracer_flux_divergence_zero(self):
        nz = 5
        cgrid = single_column_cgrid()
        u_face, v_face, h, T, _, _ = single_column_state(nz)
        div = cgrid_tracer_flux_divergence(T, u_face, v_face, h, cgrid, h_eps=1.0e-6)
        torch.testing.assert_close(div, torch.zeros_like(div))

    def test_cell_gradient_u_zero(self):
        cgrid = single_column_cgrid()
        q = torch.arange(5, dtype=torch.float64).reshape(5, 1, 1) + 10.0
        for k in range(5):
            grad = cell_gradient_to_u(q[k : k + 1], cgrid.dx_u)
            torch.testing.assert_close(grad, torch.zeros_like(grad))

    def test_cell_gradient_v_zero(self):
        cgrid = single_column_cgrid()
        q = torch.arange(5, dtype=torch.float64).reshape(5, 1, 1) + 10.0
        for k in range(5):
            grad = cell_gradient_to_v(q[k : k + 1], cgrid.dy_v)
            torch.testing.assert_close(grad, torch.zeros_like(grad))

    def test_nonzero_velocity_no_divergence(self):
        """Nonzero u/v must not produce horizontal thickness-flux divergence."""
        nz = 4
        cgrid = single_column_cgrid()
        u_face, v_face, h, _, _, _ = single_column_state(nz)
        u_face = u_face + 0.5
        v_face = v_face + 0.3
        div = cgrid_thickness_flux_divergence(u_face, v_face, h, cgrid)
        torch.testing.assert_close(div, torch.zeros_like(div))


class TestAutodiff:
    def test_backward_T_gradient(self):
        nz = 5
        model, state = make_single_column_core(nz, depth=100.0, vertical_diffusivity=1.0e-3)
        u_face, v_face, h, T, S, eta = state
        T_req = T.detach().requires_grad_(True)
        out = model(u_face, v_face, h, T_req, S, eta, *_params())
        loss = sum(t.square().mean() for t in out)
        loss.backward()
        assert T_req.grad is not None
        assert torch.isfinite(T_req.grad).all()

    def test_backward_all_state_gradients(self):
        nz = 5
        model, state = make_single_column_core(nz, depth=100.0, vertical_diffusivity=1.0e-3)
        u_face, v_face, h, T, S, eta = state
        inputs = tuple(x.detach().requires_grad_(True) for x in (u_face, v_face, h, T, S, eta))
        out = model(*inputs, *_params())
        loss = sum(t.square().mean() for t in out)
        loss.backward()
        for inp in inputs:
            assert inp.grad is not None, f"No gradient for shape {inp.shape}"
            assert torch.isfinite(inp.grad).all(), f"Non-finite grad for shape {inp.shape}"

    def test_backward_multi_step(self):
        nz = 4
        model, state = make_single_column_core(nz, depth=80.0, vertical_diffusivity=1.0e-4)
        u_face, v_face, h, T, S, eta = state
        T_req = T.detach().requires_grad_(True)
        state_req = (u_face, v_face, h, T_req, S, eta)
        out = integrate_cgrid_ocean(model, state_req, _params(), steps=3)
        out[3].square().mean().backward()
        assert T_req.grad is not None
        assert torch.isfinite(T_req.grad).all()

    def test_implicit_kpp_like_large_dt_run_is_finite_and_differentiable(self):
        nz = 8
        T_profile = torch.linspace(20.0, 4.0, nz, dtype=torch.float64)
        S_profile = torch.linspace(34.5, 35.2, nz, dtype=torch.float64)
        model, state = make_single_column_core(
            nz,
            depth=200.0,
            T_init=T_profile,
            S_init=S_profile,
            vertical_diffusivity=0.0,
        )
        state = tuple(tensor.detach().requires_grad_(True) for tensor in state)
        params = (
            torch.tensor(1800.0, dtype=torch.float64),
            torch.tensor(0.0, dtype=torch.float64),
            torch.tensor(0.0, dtype=torch.float64),
            torch.tensor(0.0, dtype=torch.float64),
            torch.tensor(2.0e-4, dtype=torch.float64),
            torch.tensor(8.0e-4, dtype=torch.float64),
            torch.tensor(9.81, dtype=torch.float64),
        )
        forcing = (
            torch.full((1, 1), 5.0e-2, dtype=torch.float64),
            torch.zeros((2, 1), dtype=torch.float64),
            torch.full((1, 1), 1.0e-5, dtype=torch.float64),
            torch.zeros((1, 1), dtype=torch.float64),
        )

        current = state
        for step in range(2):
            vertical_mixing = kpp_like_vertical_mixing(
                current,
                params,
                forcing,
                torch.ones_like(current[2]),
                model.periodic_x,
                model.t_ref,
                model.s_ref,
                model.h_eps,
            )
            current = model.forward_forced_mixed(*current, *params, *forcing, *vertical_mixing)

        for tensor in current:
            assert torch.isfinite(tensor).all()
        loss = current[3].square().mean() + current[4].square().mean()
        loss.backward()
        for tensor in state[0:5]:
            assert tensor.grad is not None
            assert torch.isfinite(tensor.grad).all()
