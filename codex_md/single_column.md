› can mom6torch run as a single column?


• I’ll check the current shape handling and tests for nx=1/ny=1 paths before answering, because single-column can mean either no horizontal dimensions at all or a 1x1 C-grid with vertical physics
  only.

• Explored
  └ Search ny == 1|nx == 1|ny=1|nx=1|\(1, 1\)|single column|single-column|global_latlon_grid|regular_spherical_cgrid|sample_model in torchzcore
    Read metrics.py, cgrid.py

────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────

• The operators have several explicit nx == 1 and ny == 1 branches, so a 1x1 vertical column looks intended to work. I’m going to run a tiny in-memory smoke test to check the full CGridOceanCore
  path, including vertical mixing and autodiff.

• Ran PYTHONPATH=mom6torch/python python - <<'PY'
  │ import torch
  │ from torchzcore import CGridOceanCore, global_latlon_grid, kpp_like_vertical_mixing, regular_spherical_cgrid
  │ … +23 lines
  └ [(4, 1, 1), (4, 2, 1), (4, 1, 1), (4, 1, 1), (4, 1, 1), (1, 1)]
    1423.0853492425128
    [True, True, True, True, True, True]

• Waited for background terminal

────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────

• Yes, as a 1x1 horizontal C-grid column, not as a special separate single-column model.

  I checked the code and ran a smoke test with:

  - ny=1, nx=1
  - nz=4
  - u_face.shape = (nz, 1, 1)
  - v_face.shape = (nz, 2, 1)
  - h, T, S.shape = (nz, 1, 1)
  - eta.shape = (1, 1)
  - PLM advection
  - KPP-like vertical mixing
  - forward_mixed
  - backward/autodiff through the step

  It ran and produced finite gradients for u, v, h, T, S, eta.

  Caveats:

  - Horizontal gradients/advection mostly collapse to zero because there is only one cell.
  - Meridional velocity still has two closed faces: south and north.
  - periodic_x=False is the sensible choice for a true column. With nx=1, periodic longitude is mostly irrelevant, but I would keep it false for single-column experiments.
  - This is useful for vertical physics, surface forcing, EOS/pressure column behavior, and autodiff tests.
  - It is not yet documented as a first-class example/test, so if we want to rely on it, the next step should be adding a single_column.py example and a regression test.

────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────


› I'm thinking of the equivalent of how most atmos model can run as single column


• Yes, that is a slightly different target than “does ny=1, nx=1 execute.”

  For an atmosphere-style single-column mode, you usually want a deliberate column configuration where horizontal dynamics are disabled or prescribed, while vertical physics, surface forcing, and
  tendencies are exercised in isolation. mom6torch can probably support that cleanly, but today it is only an accidental/smoke-test capability through a 1x1 C-grid.

  What exists now:

  - A 1x1 C-grid column can run.
  - Horizontal gradients mostly vanish.
  - Closed meridional faces block normal flow.
  - Vertical mixing and column diagnostics can run.
  - Autodiff works through the column step.

  What is missing for a true single-column mode:

  - A named SingleColumnOceanCore or helper constructor.
  - An explicit “column physics only” timestep path.
  - Clear disabling of barotropic/free-surface/horizontal momentum effects.
  - Prescribed large-scale tendencies or relaxation terms, if desired.
  - Surface forcing-driven vertical evolution examples.
  - Tests that guarantee no horizontal terms leak into the column.
  - Documentation of state shapes and intended use.

  For MOM6-like development, I think a single-column mode would be very useful. It would let us test:

  - implicit vertical mixing
  - KPP-like or eventual fuller KPP behavior
  - surface buoyancy forcing
  - vertical stability constraints
  - tracer response to heating/salting
  - adjoint/TLM of vertical physics without horizontal complexity

  The best design is probably not a separate physics implementation. I would keep the same state tuple, but add a single-column helper/configuration that builds a 1x1 C-grid and routes through the
  same vertical physics code, with horizontal transport terms guaranteed zero by construction. That avoids forking the model while giving us an atmosphere-SCM-style workflow.

  A good next step would be: add examples/single_column.py that runs a forced 1x1 column for several hours, plots T/S/Kz/N2/MLD profiles, and add tests proving single-column forward, TLM, and
  adjoint consistency.
