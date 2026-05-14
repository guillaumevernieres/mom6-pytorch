from __future__ import annotations

from typing import Sequence, Tuple

import torch
from torch import Tensor, nn

from .bulk_forcing import AtmosphericForcing, SurfaceFluxes

CGridOceanState = Tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]
CGridOceanParams = Tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]


def pack_tensors(tensors: Sequence[Tensor]) -> Tensor:
    """Flatten a sequence of tensors into one differentiable vector."""

    if len(tensors) == 0:
        raise ValueError("at least one tensor is required")
    return torch.cat([tensor.reshape(-1) for tensor in tensors])


def unpack_tensors(flat: Tensor, template: Sequence[Tensor]) -> Tuple[Tensor, ...]:
    """Unpack a flat tensor using shapes from a template sequence."""

    tensors = []
    index = 0
    for tensor in template:
        count = tensor.numel()
        tensors.append(flat[index : index + count].reshape_as(tensor))
        index += count
    if index != flat.numel():
        raise ValueError("flat tensor has unused entries")
    return tuple(tensors)


def pack_cgrid_ocean_state(state: CGridOceanState) -> Tensor:
    """Flatten ``(u_face, v_face, h, T, S, eta)`` into one differentiable vector."""

    return pack_tensors(state)


def unpack_cgrid_ocean_state(flat: Tensor, template: CGridOceanState) -> CGridOceanState:
    """Unpack a C-grid ocean state vector using another state as template."""

    u_face, v_face, h, T, S, eta = unpack_tensors(flat, template)
    return u_face, v_face, h, T, S, eta


def pack_cgrid_ocean_params(params: CGridOceanParams) -> Tensor:
    """Flatten C-grid runtime parameters into one vector."""

    return pack_tensors(params)


def unpack_cgrid_ocean_params(flat: Tensor, template: CGridOceanParams) -> CGridOceanParams:
    """Unpack C-grid runtime parameters using another parameter tuple as template."""

    dt, viscosity, diffusivity, drag, alpha, beta, gravity = unpack_tensors(flat, template)
    return dt, viscosity, diffusivity, drag, alpha, beta, gravity


def pack_atmospheric_forcing(forcing: AtmosphericForcing) -> Tensor:
    """Flatten atmospheric forcing tuple into one vector."""

    return pack_tensors(forcing)


def unpack_atmospheric_forcing(flat: Tensor, template: AtmosphericForcing) -> AtmosphericForcing:
    """Unpack a flat atmospheric forcing vector using a template."""

    u10, v10, t_air, q_air, p_air, sw_down, lw_down, precip = unpack_tensors(flat, template)
    return u10, v10, t_air, q_air, p_air, sw_down, lw_down, precip


def pack_surface_fluxes(fluxes: SurfaceFluxes) -> Tensor:
    """Flatten ``(tau_x, tau_y, heat_flux, salt_flux)`` into one vector."""

    return pack_tensors(fluxes)


def unpack_surface_fluxes(flat: Tensor, template: SurfaceFluxes) -> SurfaceFluxes:
    """Unpack a flat surface-flux vector using a template."""

    tau_x, tau_y, heat_flux, salt_flux = unpack_tensors(flat, template)
    return tau_x, tau_y, heat_flux, salt_flux


def integrate_cgrid_ocean(
    model: nn.Module,
    state: CGridOceanState,
    params: CGridOceanParams,
    steps: int,
) -> CGridOceanState:
    """Run the C-grid ocean model forward for ``steps`` explicit timesteps."""

    if steps < 0:
        raise ValueError("steps must be non-negative")
    current = state
    for _ in range(steps):
        current = model(*current, *params)
    return current


def tlm_product_cgrid_ocean(
    model: nn.Module,
    state: CGridOceanState,
    params: CGridOceanParams,
    state_perturbation: CGridOceanState,
    param_perturbation: CGridOceanParams | None = None,
    steps: int = 1,
) -> CGridOceanState:
    """Apply the C-grid tangent-linear model to a state/parameter perturbation."""

    if param_perturbation is None:
        param_perturbation = tuple(torch.zeros_like(param) for param in params)  # type: ignore[assignment]

    def forward(*inputs: Tensor) -> CGridOceanState:
        input_state = inputs[:6]
        input_params = inputs[6:]
        return integrate_cgrid_ocean(model, input_state, input_params, steps)  # type: ignore[arg-type]

    _, tangent = torch.autograd.functional.jvp(
        forward,
        tuple(state) + tuple(params),
        tuple(state_perturbation) + tuple(param_perturbation),
        create_graph=False,
        strict=True,
    )
    return tangent  # type: ignore[return-value]


def adjoint_product_cgrid_ocean(
    model: nn.Module,
    state: CGridOceanState,
    params: CGridOceanParams,
    output_cotangent: CGridOceanState,
    steps: int = 1,
    wrt_params: bool = True,
) -> Tuple[CGridOceanState, CGridOceanParams | None]:
    """Apply the C-grid adjoint model to an output cotangent."""

    state_inputs = tuple(tensor.detach().clone().requires_grad_(True) for tensor in state)
    param_inputs = tuple(tensor.detach().clone().requires_grad_(True) for tensor in params)
    outputs = integrate_cgrid_ocean(model, state_inputs, param_inputs, steps)
    primals = state_inputs + param_inputs if wrt_params else state_inputs
    gradients = torch.autograd.grad(
        outputs,
        primals,
        grad_outputs=output_cotangent,
        allow_unused=False,
        create_graph=False,
    )

    state_adjoint = gradients[:6]
    if not wrt_params:
        return state_adjoint, None  # type: ignore[return-value]
    param_adjoint = gradients[6:]
    return state_adjoint, param_adjoint  # type: ignore[return-value]


def inner_product(left: Sequence[Tensor], right: Sequence[Tensor]) -> Tensor:
    """Return the Euclidean dot product over matching tensor sequences."""

    if len(left) != len(right):
        raise ValueError("tensor sequences must have the same length")
    total = torch.zeros((), dtype=left[0].dtype, device=left[0].device)
    for left_tensor, right_tensor in zip(left, right):
        total = total + torch.sum(left_tensor * right_tensor)
    return total


def tlm_product_bulk_conversion(
    fn,
    atmospheric_forcing: AtmosphericForcing,
    forcing_perturbation: AtmosphericForcing,
    strict: bool = False,
) -> SurfaceFluxes:
    """Apply a bulk-conversion tangent-linear product via autograd JVP."""

    _, tangent = torch.autograd.functional.jvp(
        fn,
        atmospheric_forcing,
        forcing_perturbation,
        create_graph=False,
        strict=strict,
    )
    return tangent  # type: ignore[return-value]


def adjoint_product_bulk_conversion(
    fn,
    atmospheric_forcing: AtmosphericForcing,
    output_cotangent: SurfaceFluxes,
) -> AtmosphericForcing:
    """Apply a bulk-conversion adjoint product via reverse-mode autodiff."""

    differentiable_inputs = tuple(tensor.detach().clone().requires_grad_(True) for tensor in atmospheric_forcing)
    outputs = fn(*differentiable_inputs)
    gradients = torch.autograd.grad(
        outputs,
        differentiable_inputs,
        grad_outputs=output_cotangent,
        allow_unused=False,
        create_graph=False,
    )
    return gradients  # type: ignore[return-value]
