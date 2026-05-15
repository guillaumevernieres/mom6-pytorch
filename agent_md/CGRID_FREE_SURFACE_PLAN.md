# Native C-Grid Continuity And Free-Surface Plan

## Goal

Add MOM6-style C-grid continuity and free-surface diagnostics using face-normal velocities and
native hgrid metrics. The collocated model timestep remains unchanged.

## Implementation

- Add `cgrid_thickness_flux_divergence(...)` for C-grid face-normal thickness fluxes.
- Add `cgrid_free_surface_tendency(...)` as the vertically integrated continuity tendency.
- Add `cgrid_advance_eta(...)` for one explicit eta update.
- Use existing `StructuredCGrid`, face interpolation, masks, and finite-volume divergence helpers.
- Add an example that loads `ocean_hgrid.nc`, builds a native C-grid, and advances eta.

## Tests

- Verify zero face velocities give zero eta tendency.
- Verify eta shape is preserved by the advance helper.
- Verify area-weighted conservation for divergence and eta tendency.
- Verify wet/dry masks block dry-column free-surface response.
- Verify gradients and JVP/VJP dot-product consistency.
- Verify tiny generated and optional provided MOM6 hgrids run finite C-grid eta tendencies.

## Scope Limits

This is C-grid continuity/free-surface diagnostics only. It does not migrate model momentum,
tracer advection, or the prognostic timestep to native C-grid dynamics.
