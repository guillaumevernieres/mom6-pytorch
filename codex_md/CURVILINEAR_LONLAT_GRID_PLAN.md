# Curvilinear Lon/Lat Grid Plan

## Goal

Add a convenience factory that builds `StructuredGrid` metrics from 2D curvilinear spherical
longitude/latitude cell centers. The primary production-style grid API remains precomputed metrics
through `structured_grid(...)`.

## Implementation

- Add `great_circle_distance(...)` using differentiable PyTorch operations.
- Add `curvilinear_spherical_grid(lon, lat, radius, degrees, omega, periodic_x)` for 2D center
  coordinate tensors.
- Estimate orthogonal `metric_dx`, `metric_dy`, and `metric_area` from local great-circle distances.
- Preserve cyclic x behavior when estimating zonal distances for global grids.
- Compute cellwise Coriolis from local latitude.

## Tests

- Reject non-2D, mismatched-shape, and nonfinite coordinate tensors.
- Compare regular 2D lon/lat metrics against the existing 1D regular spherical grid factory.
- Run a finite one-step model on a smooth warped curvilinear grid.
- Verify zero velocity gives zero free-surface tendency.
- Verify gradients flow through the metric factory to 2D lon/lat inputs.
- Verify TLM/VJP dot-product consistency on the generated-grid model path.

## Scope Limits

Metrics are approximate and orthogonal, inferred from cell centers. This does not parse MOM6
supergrids, use corner coordinates, rotate vector components, handle tripolar folds, or implement
full non-orthogonal tensor calculus.
