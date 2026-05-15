# Next Steps: PyTorch MOM6 Z-Coordinate Core With Autodiff TLM/Adjoint

## Summary

Evolve the current V0 prototype into a z-coordinate MOM6-style PyTorch ocean core whose tangent-linear model and adjoint are implemented through PyTorch autodiff. Prioritize a stable TLM/adjoint API first, then expand physical fidelity behind that interface.

## Key Changes

- Define a stable public API around a packed model state: `u`, `v`, `h`, `T`, `S`, plus differentiable scalar/tensor parameters.
- Add explicit helpers for nonlinear forward integration over `n` timesteps, TLM products via JVP, adjoint products via VJP, and dot-product consistency checks between TLM and adjoint.
- Keep the core PyTorch-native: no NumPy in model execution, no `.detach()`, no gradient-breaking in-place updates, and no custom kernels until the reference implementation is validated.
- Separate numerical operators from model orchestration so MOM6-like stencils can be upgraded without changing the TLM/adjoint API.
- Keep TorchScript compatibility for the existing V0 artifact path, but treat modern PyTorch autodiff/export support as the main development path.

## Implementation Roadmap

1. Add a small state/parameter interface layer for flattening, unflattening, forward integration, TLM products, and adjoint products.
2. Split finite-difference operators, flux divergences, EOS, pressure-gradient coupling, and timestep assembly into clearer differentiable components as the numerical core grows.
3. Improve z-coordinate semantics by separating layer thickness, layer depth, and hydrostatic pressure calculations.
4. Add optional vertical diffusion/mixing as a differentiable operator.
5. Add conservative flux-form tracer transport tests and closed-boundary mass/tracer conservation tests.
6. Add usage examples showing forward integration, TLM product, adjoint product, and gradient with respect to parameters.

## Test Plan

- Keep existing V0 tests passing: shape stability, deterministic output, multi-step gradients, JVP/VJP dot-product consistency, TorchScript roundtrip, and C++ load smoke test.
- Add direct tests for the public TLM and adjoint helpers:
  - TLM output matches finite-difference directional derivatives for small perturbations.
  - Adjoint output satisfies `<J dx, ybar> = <dx, J^T ybar>` across state and selected parameters.
  - Multi-step TLM/adjoint products work across at least 5 timesteps.
- Add conservation-oriented tests for closed boundaries:
  - total layer thickness conservation under closed normal boundaries,
  - tracer constancy preservation for uniform `T` and `S` under zero flow,
  - no non-finite values for representative stable timesteps.
- Add device/dtype coverage for CPU `float64` as the reference and CPU `float32` as a smoke test.

## Assumptions

- The next milestone prioritizes the TLM/adjoint API over immediate MOM6 physics completeness.
- PyTorch autodiff is the source of truth for TLM and adjoint products; hand-written tangent-linear or adjoint kernels are out of scope for the next milestone.
- The current V0 tensor ABI remains valid unless a state packing helper wraps it without breaking direct tensor use.
- TorchScript remains a compatibility test, but new development should not be constrained by TorchScript if it conflicts with modern PyTorch autodiff APIs.
