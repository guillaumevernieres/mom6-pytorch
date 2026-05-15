# Fixed-Z Semantics Milestone

## Summary

Make `mom6torch` behave more like a fixed z-coordinate ocean core. Treat `h` as static grid-cell layer thickness rather than a prognostic layer thickness, while preserving the public tuple ABI: `forward(...) -> (u, v, h, T, S)`. Continuity becomes a diagnosed tendency/divergence used for validation and future free-surface work, not an update to `h`.

## Key Changes

- Keep `ZCoordinateOceanCore.forward(u, v, h, T, S, dt, viscosity, diffusivity, drag, alpha, beta)` unchanged.
- Return `h` unchanged from each timestep.
- Add continuity diagnostics:
  - `thickness_flux_divergence(u, v, h, dx, dy)`
  - `free_surface_tendency(u, v, h, dx, dy)`
- Keep `h` differentiably coupled through fluxes, hydrostatic pressure, vertical geometry, and vertical diffusion.
- Keep all model execution PyTorch-native, differentiable, and TorchScript-compatible.

## Test Plan

- Keep the full `tests/torchzcore` suite passing.
- Add tests that one-step and multi-step `h` output is identical to input `h`.
- Add tests that gradients still reach static `h`.
- Add tests that TLM perturbations in `h` are static in the `h` output while still affecting coupled fields.
- Add continuity diagnostic tests for closed-boundary global conservation and zero-velocity behavior.

## Assumptions

- `h` means fixed z-cell thickness from this milestone onward.
- The returned state tuple remains `(u, v, h, T, S)` for compatibility.
- Free-surface dynamics are out of scope for this milestone; only diagnostics are added.
- Masks/bathymetry are deferred to a later milestone.
