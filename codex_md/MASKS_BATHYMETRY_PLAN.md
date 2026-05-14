# Masks And Bathymetry Milestone

## Summary

Add static wet masks and bathymetry-aware operators to make the fixed-z core usable on variable-depth domains with land. Preserve the public forward ABI and autodiff APIs. The mask is model configuration, not a runtime state tensor.

## Key Changes

- Add optional `wet_mask` to `ZCoordinateOceanCore.__init__`; default is all wet.
- Register `wet_mask` as a non-trainable buffer so it follows device/dtype moves and remains TorchScript-friendly.
- Keep `forward(u, v, h, T, S, dt, viscosity, diffusivity, drag, alpha, beta)` unchanged.
- Add mask/bathymetry helpers:
  - `apply_mask(q, wet_mask)` for cell-centered fields,
  - `bathymetry(h, wet_mask)` as `sum(h * wet_mask, dim=0)`,
  - face masks for closed fluxes so land and domain boundaries block normal transport.
- Require `wet_mask` shape to match state shape `(nz, ny, nx)` when provided; values are interpreted as wet `1` and dry `0`.

## Test Plan

- Keep the full `tests/torchzcore` suite passing.
- Add tests that all-wet masks reproduce current behavior exactly.
- Add tests that dry cells remain zero in prognostic fields after one-step and multi-step integration.
- Add tests for bathymetry, blocked horizontal wet/dry fluxes, blocked vertical diffusion across dry cells, dry-cell gradient isolation, and masked TLM/adjoint consistency.

## Assumptions

- `wet_mask` is static model configuration supplied at construction time.
- Mask values are binary or binary-like; implementation coerces to model/input dtype but does not make the mask differentiable.
- The milestone does not add open boundaries, topography smoothing, partial-cell generation, or mask file I/O.
