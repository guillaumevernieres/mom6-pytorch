# Global Spherical Domain Plan

## Summary

Add global-domain support while keeping the model sphere-only. The model supports regional spherical domains with closed longitude boundaries and global domains with cyclic longitude. Latitude coordinates remain 1D cell centers excluding exact poles.

## Key Changes

- Add `periodic_longitude` to model construction.
- Add `global_latlon_grid(...)` and `example_global_grid(...)` helpers.
- Compute spherical cell area from latitude edges.
- Add cyclic-longitude support to horizontal gradients, diffusion, thickness/tracer flux divergence, free-surface tendencies, and validation residuals.
- Add a global-domain example and tests.

## Test Plan

- Test global grid shape/range, no duplicated longitude endpoint, and total area.
- Test cyclic seam gradients, conservation, dry-mask seam blocking, autodiff, and export.
- Run the full Python suite.

## Assumptions

- Global means cyclic longitude, not polar-cap coupling.
- Latitude boundaries remain closed and latitudes exclude exact `±90` degrees.
- Regional/global are both spherical modes; no alternate geometry option is introduced.
