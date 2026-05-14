# Operator Architecture For MOM6Torch

## Summary

Refactor `mom6torch` so the current z-coordinate prototype has a clean operator architecture before adding more MOM6-like physics. Preserve the existing public tensor tuple ABI and TLM/adjoint APIs while separating grid metadata, state handling, finite-difference operators, flux operators, EOS/pressure coupling, and timestep orchestration.

## Key Changes

- Keep `ZCoordinateOceanCore.forward(u, v, h, T, S, dt, viscosity, diffusivity, drag, alpha, beta)` unchanged.
- Keep public helpers from `torchzcore.autodiff` unchanged: `integrate`, `tlm_product`, `adjoint_product`, pack/unpack helpers, and `inner_product`.
- Add internal modules for horizontal gradient, Laplacian, divergence, closed-boundary tracer fluxes, linear EOS, hydrostatic pressure coupling, and timestep tendency assembly.
- Move numerical logic out of `core.py` into reusable PyTorch-only functions while leaving `core.py` as the high-level `torch.nn.Module` wrapper.
- Do not add new physical schemes in this milestone except where needed to preserve existing behavior after refactor.

## Test Plan

- Keep all existing tests passing.
- Add operator-level tests for shape/dtype/device stability, zero derivatives for uniform fields, closed-boundary thickness conservation, and uniform tracer preservation under zero flow.
- Add a fixed-fixture regression test confirming the refactored module matches the pre-refactor one-step equations.
- Keep TLM/adjoint dot-product tests intact to prove the refactor preserves autodiff behavior.

## Assumptions

- The next milestone prioritizes maintainable operator structure over new MOM6 physics.
- Public tuple-based APIs remain stable.
- TorchScript remains a compatibility requirement for the existing one-step core.
- The next physics milestone after this should add clearer z-layer depth/pressure semantics and vertical diffusion using this operator structure.
