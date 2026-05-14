# Free-Surface Pressure Feedback Plan

## Goal

Add a minimal differentiable free-surface pressure feedback to the sphere-only z-coordinate core.
The base `ZCoordinateOceanCore` remains a fixed-thickness stepper. The free-surface wrapper carries
sea-surface height `eta` separately and feeds the current-step surface pressure gradient back into
horizontal momentum.

## Implementation

- Add a helper that computes surface pressure head `g * eta`, masks dry columns, and evaluates
  spherical `x` and `y` gradients using the existing metric-aware operators.
- Preserve regional closed-boundary behavior and global cyclic-longitude behavior through the
  existing `periodic_longitude` flag.
- Add a helper that applies explicit momentum acceleration:

  ```text
  u <- u - dt * d(g eta)/dx
  v <- v - dt * d(g eta)/dy
  ```

- Update `FreeSurfaceZCoordinateOceanCore.forward_free_surface(...)` so it:
  - advances `eta` from vertically integrated continuity,
  - runs the unchanged base fixed-z core,
  - applies current-step `eta` pressure feedback to `u` and `v`,
  - returns unchanged `h`.

## Tests

- Zero `eta` reproduces the base-core state update.
- Uniform `eta` produces zero surface pressure gradient.
- Sloped `eta` accelerates momentum in the expected direction.
- Cyclic-longitude gradients wrap across the global seam.
- Dry columns keep zero free-surface response.
- Fixed z-layer thickness `h` remains unchanged.
- JVP/VJP dot-product consistency holds for state and `eta` inputs.

## Scope Limits

This is not a MOM6 split-explicit barotropic solver. It does not add mode splitting, implicit
surface-height solves, external gravity-wave stability controls, or volume-conserving remapping.
It is a compact autodiff-first pressure-coupled free-surface experiment.
