# Structured Curvilinear Grid Refactor Plan

## Goal

Make precomputed structured-grid metrics the primary geometry path while keeping existing regular
longitude/latitude constructors working. This moves the code toward MOM6-style grids, where grid
metrics are carried as fields rather than derived inside the timestep from 1D coordinates.

## Implementation

- Add `StructuredGrid` for cell-centered orthogonal-grid metrics:
  - `metric_dx`, `metric_dy`, `metric_area`, `coriolis`
  - `periodic_x`
- Add `structured_grid(...)` validation for finite positive 2D metric tensors with matching shapes.
- Add `regular_spherical_grid(...)` as the compatibility factory for existing 1D lon/lat grids.
- Add `ZCoordinateOceanCore.from_grid(...)` and inherited subclass support.
- Keep existing `ZCoordinateOceanCore(longitude, latitude, periodic_longitude=...)` behavior by
  routing it through `regular_spherical_grid(...)`.
- Add `StructuredCGrid`, `structured_cgrid(...)`, and `regular_spherical_cgrid(...)` for generic
  precomputed C-grid metrics.

## Tests

- Validate structured-grid shape, finiteness, and positivity checks.
- Verify regular spherical grid metrics match the existing constructor path.
- Verify `from_grid(...)` matches old lon/lat construction for base and free-surface cores.
- Verify synthetic nonuniform 2D metrics run one finite fixed-z step.
- Verify zero-flow free-surface tendency and continuity diagnostics on synthetic metrics.
- Verify C-grid operators accept precomputed metrics without longitude/latitude.
- Verify autodiff JVP/VJP consistency on the generic metric path.

## Scope Limits

This supports orthogonal structured curvilinear metrics supplied as tensors. It does not yet parse a
MOM6 supergrid, derive metrics from 2D lon/lat corners, rotate vector components, or implement full
non-orthogonal curvilinear vector calculus.
