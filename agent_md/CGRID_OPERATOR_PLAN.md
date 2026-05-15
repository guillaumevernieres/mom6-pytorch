# C-Grid Operator Plan

## Goal

Add a tested MOM6-aligned spherical Arakawa C-grid operator layer without changing the current
public timestep API. This creates the finite-volume foundation needed before migrating continuity,
free-surface, and momentum physics toward MOM6-style split barotropic/baroclinic dynamics.

## Tensor Layout

- Cell-centered tracer quantities use shape `(ny, nx)` or broadcast-compatible leading dimensions.
- Zonal velocity faces use shape `(ny, nx)`, where index `i` is the east face of cell `i`.
- Meridional velocity faces use shape `(ny + 1, nx)`, including closed south/north boundary faces.
- Global domains use cyclic longitude. Regional domains use closed normal-flow boundaries.

## Implementation

- Add spherical C-grid metrics for cell area, zonal-face lengths, and meridional-face lengths.
- Add differentiable cell-to-face interpolation for `u` and `v` faces.
- Add differentiable cell-gradient operators from centers to velocity faces.
- Add finite-volume divergence from face-normal transports to cell centers.
- Apply optional wet masks by blocking wet/dry faces and zeroing dry-cell divergence.

## Tests

- Validate metric shapes, finite positive metrics, pole-face lengths, and global area.
- Verify zero gradients for uniform scalars and zero divergence for zero transports.
- Verify area-weighted divergence conservation for global cyclic and regional closed domains.
- Verify cyclic-longitude gradients wrap at the seam.
- Verify wet masks block face interpolation, gradients, and flux divergence.
- Verify PyTorch autodiff gradients and JVP/VJP dot-product consistency for composed operators.

## Scope Limits

The main `ZCoordinateOceanCore` and `FreeSurfaceZCoordinateOceanCore` timesteps remain unchanged in
this step. A later migration can replace selected collocated operators with this C-grid layer.
