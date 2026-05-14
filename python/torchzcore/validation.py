from __future__ import annotations

from typing import Callable, Sequence, Tuple

import torch
from torch import Tensor

from .autodiff import CGridOceanState, inner_product
from .cgrid import StructuredCGrid, cell_to_u, cell_to_v, cgrid_free_surface_tendency


def assert_finite_tensors(tensors: Sequence[Tensor]) -> None:
    """Raise if any tensor contains non-finite values."""

    for tensor in tensors:
        if not torch.isfinite(tensor).all():
            raise AssertionError("tensor contains non-finite values")


def centered_finite_difference(
    fn: Callable[..., Tuple[Tensor, ...]],
    primals: Tuple[Tensor, ...],
    tangents: Tuple[Tensor, ...],
    eps: Tensor,
) -> Tuple[Tensor, ...]:
    """Centered finite-difference directional derivative for tuple outputs."""

    plus = tuple(value + eps * delta for value, delta in zip(primals, tangents))
    minus = tuple(value - eps * delta for value, delta in zip(primals, tangents))
    out_plus = fn(*plus)
    out_minus = fn(*minus)
    return tuple((left - right) / (2.0 * eps) for left, right in zip(out_plus, out_minus))


def max_abs_residual(left: Sequence[Tensor], right: Sequence[Tensor]) -> Tensor:
    """Maximum absolute residual over two matching tensor sequences."""

    if len(left) != len(right):
        raise ValueError("tensor sequences must have the same length")
    residual = torch.zeros((), dtype=left[0].dtype, device=left[0].device)
    for left_tensor, right_tensor in zip(left, right):
        residual = torch.maximum(residual, torch.max(torch.abs(left_tensor - right_tensor)))
    return residual


def jvp_finite_difference_residual(
    fn: Callable[..., Tuple[Tensor, ...]],
    primals: Tuple[Tensor, ...],
    tangents: Tuple[Tensor, ...],
    eps: Tensor,
    strict: bool = False,
) -> Tensor:
    """Residual between autodiff JVP and centered finite difference."""

    _, jvp = torch.autograd.functional.jvp(fn, primals, tangents, create_graph=False, strict=strict)
    fd = centered_finite_difference(fn, primals, tangents, eps)
    return max_abs_residual(jvp, fd)


def dot_product_residual(
    tangent: Sequence[Tensor],
    cotangent: Sequence[Tensor],
    perturbation: Sequence[Tensor],
    adjoint: Sequence[Tensor],
) -> Tuple[Tensor, Tensor, Tensor]:
    """Return ``(<J dx, ybar>, <dx, J^T ybar>, abs residual)``."""

    lhs = inner_product(tangent, cotangent)
    rhs = inner_product(perturbation, adjoint)
    return lhs, rhs, torch.abs(lhs - rhs)


def callable_adjoint_dot_product_residual(
    fn: Callable[..., Tuple[Tensor, ...]],
    primals: Tuple[Tensor, ...],
    perturbation: Tuple[Tensor, ...],
    cotangent: Tuple[Tensor, ...],
    strict: bool = False,
) -> Tuple[Tensor, Tensor, Tensor]:
    """Dot-product residual for a callable using JVP and reverse-mode VJP."""

    _, tangent = torch.autograd.functional.jvp(fn, primals, perturbation, create_graph=False, strict=strict)
    differentiable_primals = tuple(tensor.clone().requires_grad_(True) for tensor in primals)
    outputs = fn(*differentiable_primals)
    scalar = inner_product(outputs, cotangent)
    adjoint = torch.autograd.grad(scalar, differentiable_primals)
    return dot_product_residual(tangent, cotangent, perturbation, adjoint)


def cgrid_static_h_residual(initial_state: CGridOceanState, final_state: CGridOceanState) -> Tensor:
    """Maximum absolute difference between initial and final fixed-z thickness."""

    return torch.max(torch.abs(final_state[2] - initial_state[2]))


def cgrid_tracer_mass(q: Tensor, h: Tensor, area_t: Tensor, wet_mask: Tensor | None = None) -> Tensor:
    """Area-integrated tracer mass for a cell-centered C-grid tracer."""

    wet = torch.ones_like(h) if wet_mask is None else wet_mask.to(dtype=h.dtype, device=h.device)
    area = area_t.to(dtype=h.dtype, device=h.device)
    return torch.sum(q * h * wet * area.unsqueeze(0))


def cgrid_continuity_residual(
    u_face: Tensor,
    v_face: Tensor,
    h: Tensor,
    cgrid: StructuredCGrid,
    wet_mask: Tensor | None = None,
) -> Tensor:
    """Area-weighted global residual of the C-grid free-surface tendency."""

    eta_t = cgrid_free_surface_tendency(u_face, v_face, h, cgrid, wet_mask)
    area = cgrid.area_t.to(dtype=h.dtype, device=h.device)
    return torch.abs(torch.sum(eta_t * area))


def cgrid_dry_state_max_abs(state: CGridOceanState, wet_mask: Tensor, periodic_x: bool = False) -> Tensor:
    """Maximum dry-cell or dry-face absolute value in a C-grid ocean state."""

    u_face, v_face, _, T, S, eta = state
    wet = wet_mask.to(dtype=u_face.dtype, device=u_face.device)
    dry = 1.0 - wet
    dry_u = 1.0 - cell_to_u(torch.ones_like(wet), wet, periodic_x)
    dry_v = 1.0 - cell_to_v(torch.ones_like(wet), wet)
    dry_eta = (wet.sum(dim=0) == 0).to(dtype=u_face.dtype, device=u_face.device)
    residual = torch.zeros((), dtype=u_face.dtype, device=u_face.device)
    for tensor, mask in ((u_face, dry_u), (v_face, dry_v), (T, dry), (S, dry)):
        residual = torch.maximum(residual, torch.max(torch.abs(tensor * mask)))
    residual = torch.maximum(residual, torch.max(torch.abs(eta * dry_eta)))
    return residual
