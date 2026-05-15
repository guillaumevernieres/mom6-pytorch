# Simple Free-Surface Wrapper Milestone

## Summary

Add a differentiable free-surface wrapper around the existing fixed-z core without changing the base `(u, v, h, T, S)` ABI. The wrapper carries sea-surface height `eta` separately, advances it from the existing vertically integrated continuity diagnostic, and returns `(state, eta)` for experiments that need a simple prognostic surface.

## Key Changes

- Keep `ZCoordinateOceanCore.forward(...)` unchanged.
- Add `torchzcore.free_surface` with `FreeSurfaceState`, `eta_tendency`, `advance_eta`, and `FreeSurfaceZCoordinateOceanCore`.
- Keep `h` as fixed z-cell thickness; `eta` is separate and does not alter layer thickness.
- Add an example and tests for the `(state, eta)` workflow.

## Test Plan

- Keep the full `tests/torchzcore` suite passing.
- Add tests for eta tendency, zero velocity, closed-domain conservation, differentiability, masking, and dot-product consistency.

## Assumptions

- This is an explicit prototype free-surface wrapper, not a MOM6 barotropic solver.
- `eta` is not fed back into pressure gradients or layer thickness yet.
- Open boundaries remain out of scope.
