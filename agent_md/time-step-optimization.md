› different subject: what other steps are requiered to allow for much larger time steps? We're currently using a baroclinic dt of 100s for the 5 degree grid. That seems very small for such a low
  resolution grid.


• Explored
  └ Search BAROCLINIC_DT|RAMP_TIMESTEPS|MAX_.*CFL|vertical_mixing_cfl|barotropic_cfl|horizontal_cfl|tracer_advection|diffusivity|viscosity|drag|dt in realistic_run.py
    Read realistic_run.py, run.py, vertical_mixing.py

  Current realistic setup has:

  - BAROCLINIC_DT = 100.0
  - MIN_ACTIVE_THICKNESS = 1.0
  - KPP-like K_surface = 5.0e-3 m2/s
  - vertical mixing guard: Kz * dt / h_min^2 <= 0.5

  That gives:

  dt <= 0.5 * h_min^2 / Kz
  dt <= 0.5 * 1^2 / 5e-3 = 100 s

  So 100 s is basically hard-wired by “explicit KPP-like mixing + 1 m minimum active layer + CFL 0.5”.

  The next steps to allow much larger timesteps are:

  1. Add timestep-limit diagnostics
     Print estimated max stable dt by process: horizontal advection, barotropic CFL, vertical mixing, diffusion, drag/Coriolis. Right now we print CFLs, but not “this term is limiting dt to X
     seconds.”
  2. Make vertical diffusion implicit
     This is the big one. Use backward Euler or Crank-Nicolson per water column for K_u, K_v, K_T, K_S. A batched tridiagonal solve, or initially torch.linalg.solve per column-shaped batch, would
     remain differentiable. This removes the Kz * dt / h^2 explicit restriction.
  3. Handle thin layers more deliberately
     A 1 m active layer makes explicit physics very restrictive. Even with implicit mixing, thin layers can amplify forcing and pressure-gradient noise. Options are increasing the active-thickness
     cutoff, merging thin bottom cells, or adding a more MOM6-like partial-cell treatment.
  4. Make barotropic subcycling adaptive
     Current BAROTROPIC_SUBSTEPS = 40 is fixed. For larger baroclinic dt, choose substeps from external wave CFL:

     nsub = ceil(dt * sqrt(gH) / (CFL_target * dx_min))

     The barotropic mode probably is not the current 100 s limiter, but it will matter once vertical mixing is no longer explicit-limited.

  5. Consider semi-implicit free surface later
     The current split is compact and explicit. For very large dt, a more MOM6-like split-explicit scheme or semi-implicit free-surface treatment would be more robust.
  6. Improve balance of the realistic initial condition
     The restart comes from MOM6, but our dynamics are simplified. Pressure gradient, EOS, vertical mixing, and forcing are not identical, so the initial state may launch fast adjustment noise.
     Larger dt will expose that. Balanced initialization or a gentle ramp/spinup can help.
  7. Only then worry about tracer advection
     PLM tracer advection has a horizontal advective CFL, but at 5-degree resolution it is unlikely to be the first limiter unless velocities become large. Semi-Lagrangian advection could help
     later, but it is not the main reason we are stuck near 100 s right now.

  So the most direct path is: diagnose dt limits, then implement implicit vertical mixing. That should move the 5-degree case from ~100 s toward many minutes, assuming the barotropic substeps are
  adjusted with dt.
