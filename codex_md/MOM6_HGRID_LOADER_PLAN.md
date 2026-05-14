# MOM6 Native HGrid Loader Plan

## Goal

Load native MOM6/FRE `ocean_hgrid.nc` files and convert their supergrid metrics into the existing
metric-driven `StructuredGrid` and `StructuredCGrid` APIs.

## Implementation

- Add `Mom6HGrid` with native tensors `x`, `y`, `area`, `dx`, `dy`, `angle_dx`, and `periodic_x`.
- Add `load_mom6_hgrid(path, dtype, device, periodic_x)` using a lazy `netCDF4` import.
- Add `mom6_hgrid_to_structured_grid(...)` for the current collocated core:
  - native `area` is used directly,
  - `metric_dx` averages adjacent north/south `dx` edges,
  - `metric_dy` averages adjacent west/east `dy` edges,
  - Coriolis is computed from four-corner mean latitude.
- Add `mom6_hgrid_to_structured_cgrid(...)` for the current C-grid metric container.
- Keep `angle_dx` loaded but do not rotate velocity components yet.

## Tests

- Use tiny generated NetCDF hgrid files for portable unit tests.
- Validate required variables, shapes, finiteness, and positive/nonnegative metrics.
- Verify structured-grid and structured-C-grid conversion shapes and native area preservation.
- Run one model step on a tiny generated hgrid.
- Optionally load the provided low-res tripolar fixture when present.

## Scope Limits

This is native hgrid ingestion, not full MOM6 grid dynamics. Vector rotation with `angle_dx`,
tripolar fold coupling, ocean mask/topography files, and production MOM6 C-grid momentum remain
future steps.
