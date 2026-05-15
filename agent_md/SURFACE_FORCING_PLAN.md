# Differentiable Surface Forcing Milestone

## Summary

Add differentiable surface forcing without breaking the current `ZCoordinateOceanCore.forward(...)` ABI. Keep the existing core as the unforced compatibility path, and introduce a forced wrapper/helper API that applies wind stress and tracer surface fluxes before each timestep.

## Key Changes

- Keep `ZCoordinateOceanCore.forward(u, v, h, T, S, dt, viscosity, diffusivity, drag, alpha, beta)` unchanged.
- Add `ForcedZCoordinateOceanCore` as a wrapper subclass with `forward_forced(...)`.
- Add forcing utilities:
  - `surface_forcing_tendency(h, wet_mask, tau_x, tau_y, heat_flux, salt_flux, rho0, h_eps)`,
  - `apply_surface_forcing(state, dt, h, wet_mask, rho0, h_eps, tau_x, tau_y, heat_flux, salt_flux)`.
- Apply forcing only to wet top cells.
- Preserve differentiability with respect to state, parameters, and forcing tensors.

## Test Plan

- Keep the full `tests/torchzcore` suite passing.
- Add tests for zero-forcing equivalence, top-layer response, dry-cell masking, forcing gradients, finite-difference TLM consistency, and adjoint dot-product consistency with forcing inputs.
- Keep TorchScript save/load and C++ smoke tests on the base unforced core unchanged.

## Assumptions

- Surface forcing is applied to layer `k=0`.
- Prototype forcing units are simple: tracer flux divided by top-layer thickness, wind stress divided by `rho0 * top-layer thickness`.
- No bulk formulae, restoring, shortwave penetration, freshwater volume flux, or time-varying forcing schedules in this milestone.
