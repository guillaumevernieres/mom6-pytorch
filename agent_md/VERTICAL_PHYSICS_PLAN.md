# Vertical Geometry And Mixing Milestone

## Summary

Add explicit z-coordinate vertical geometry helpers and a differentiable vertical diffusion operator without changing the public tensor tuple ABI. Keep the default model behavior backward-compatible, then allow vertical diffusion through constructor configuration.

## Key Changes

- Add vertical interface-depth and layer-center-depth helpers using positive-down depth coordinates derived from `h`.
- Add hydrostatic pressure helpers that distinguish layer-bottom pressure from layer-center pressure.
- Add a differentiable vertical Laplacian with zero-flux top and bottom boundary behavior.
- Add `vertical_diffusivity` as a constructor option on `ZCoordinateOceanCore`; default `0.0` preserves existing outputs.
- Apply vertical diffusion to momentum and tracers only when `vertical_diffusivity` is nonzero.

## Test Plan

- Keep all existing tests passing.
- Add tests for vertical geometry shapes, monotonicity, and center/interface consistency.
- Add tests for zero vertical Laplacian on uniform fields and conservation of the vertical diffusion tendency.
- Add a configured-model test showing vertical diffusion damps vertical structure while preserving the public forward ABI.
- Keep autodiff and TorchScript coverage passing.

## Assumptions

- `h` continues to represent layer thickness in positive-down z-coordinate layers.
- The default pressure path remains equivalent to the V0 bottom-of-layer hydrostatic pressure calculation.
- Vertical diffusion uses the existing model configuration, not a new runtime tensor parameter, to avoid changing the forward ABI.
