# Physics Upgrade Plan: mom6torch z-coordinate vs MOM6

## Current state

mom6torch implements a fixed z-coordinate C-grid ocean kernel with the following physics:

- Pressure gradient (surface + hydrostatic), Coriolis, linear drag, Laplacian viscosity/diffusivity
- Barotropic–baroclinic splitting with multi-substep barotropic mode
- Tracer advection: centered differences or PLM (piecewise linear, 2nd-order)
- Vertical diffusion: implicit backward-Euler
- Simplified KPP-like mixing: Richardson-number stability, sigmoid-smoothed, wind+buoyancy ML
- COARE-like bulk surface fluxes (wind stress, sensible/latent/radiation, freshwater)
- Linear EOS: ρ′ = −ρ₀α(T−T_ref) + ρ₀β(S−S_ref)

---

## Priority 1 — Physics fully absent (not simplified)

These terms are missing entirely.  Adding them is required before any realistic ocean simulation.

### 1.1 Horizontal momentum advection (u·∇u)

Without the nonlinear advection of momentum the equations are linear: no inertial
currents, no jet sharpening, no western boundary current overshoot.

- Add `cgrid_momentum_advection(u_face, v_face, h, cgrid, wet)` returning `(du, dv)`.
- Integrate into `cgrid_momentum_tendency`.
- Reference: MOM6 `MOM_hor_visc.F90`, `MOM_continuity.F90`.

### 1.2 Vertical advection of tracers (and momentum)

Upwelling and downwelling carry heat, salt, and momentum.  Without vertical
advection tracers can only diffuse vertically.

- Compute vertical velocity `w` from horizontal divergence (continuity).
- Add upwind or PLM vertical advection of T, S (and optionally u, v).
- Reference: MOM6 `MOM_tracer_advect.F90`, `MOM_vert_friction.F90`.

### 1.3 Gent–McWilliams / Redi mesoscale eddy parameterization

At coarse resolution (> ~0.5°) this is the dominant lateral mixing mechanism.
Without it tracers mix along geopotentials instead of isopycnals and the
overturning circulation is too strong.

- Implement isopycnal slope tensor from local ∂ρ/∂x, ∂ρ/∂y, ∂ρ/∂z.
- Add Redi diffusion along neutral surfaces.
- Add GM bolus velocity and thickness-weighted advection.
- Reference: MOM6 `MOM_tracer_hor_diff.F90`, `MOM_isopycnal_slopes.F90`.

### 1.4 Nonlinear equation of state

The linear EOS misses cabbeling, thermobaricity, and the correct density of cold
fresh water — all important for Antarctic deep water formation and the abyssal
circulation.

- Replace `thermo.py` with a polynomial EOS (Wright 1997 or TEOS-10 subset).
- Must remain differentiable (polynomial → straightforward with PyTorch).
- Reference: MOM6 `MOM_EOS.F90`.

### 1.5 Solar penetration (Jerlov optics)

Currently all shortwave is absorbed at the surface, producing excessive near-surface
warming and a shallow mixed layer.

- Implement Beer–Lambert exponential decay with at least two wavelength bands.
- Jerlov water-type coefficients as a parameter.
- Reference: MOM6 `MOM_shortwave_abs.F90`.

### 1.6 Quadratic bottom drag

Linear drag is correct only at a single flow speed.  Quadratic drag
|u|·u is the standard for bottom friction.

- Replace or supplement `cgrid_linear_drag_tendency` with a quadratic form.
- Reference: MOM6 `MOM_hor_visc.F90` bottom drag section.

### 1.7 Convective adjustment

Static instability (∂ρ/∂z > 0) must be removed explicitly.  The simplified KPP
does not guarantee this.

- Add a convective adjustment pass after each timestep (sort/mix unstable columns).
- Or add enhanced mixing coefficient where N² < 0.
- Reference: MOM6 `MOM_kappa_shear.F90`, CVMix convection.

---

## Priority 2 — Physics present but in simplified form

These are implemented but in a form that limits accuracy or range of application.

### 2.1 Vertical mixing → full KPP or ePBL

| Current | Target |
|---|---|
| Sigmoid-smoothed Ri + wind/buoyancy ML | Large et al. (1994) KPP via CVMix, or ePBL (Reichl & Hallberg 2018) |

Key additions: non-local transport term, proper OBL depth iteration,
interior shear mixing separate from surface BL.

### 2.2 Horizontal viscosity → Smagorinsky / biharmonic

| Current | Target |
|---|---|
| Constant Laplacian coefficient | + biharmonic option; Smagorinsky dynamic coefficient |

Biharmonic viscosity is preferred at eddy-resolving resolution to minimize
spurious dissipation of resolved eddies.

### 2.3 Tracer advection → PPM

| Current | Target |
|---|---|
| PLM (2nd-order piecewise linear) | PPM (3rd-order piecewise parabolic, MOM6 default) |

PPM reduces numerical diffusion and is the standard in production MOM6 runs.

### 2.4 Surface forcing → stability-dependent transfer coefficients

| Current | Target |
|---|---|
| COARE-like with linear C_D(|V|), fixed albedo | Full COARE 3.x with stability iteration, gustiness, cool-skin/warm-layer |

### 2.5 Double diffusion (salt fingering + diffusive convection)

Important for T–S interleaving in the tropics and subpolar gyres.
Add separate diffusivity for unstable T/S profiles driven by
density-ratio Rρ = αΔT / βΔS.

---

## Priority 3 — Infrastructure gaps

Required for global or coupled simulations; out of scope for a standalone tile.

| Gap | Notes |
|---|---|
| Bottom boundary layer mixing (BBLMIX) | Dense water overflow and abyssal circulation |
| Internal tide / tidal mixing | Dominant deep diffusivity source at rough topography |
| Sea ice / SIS2 coupling | Required for polar simulations |
| Open boundary conditions + sponge layers | Regional configurations |
| River runoff and land ice melt | Freshwater budget closure |
| Passive tracers and BGC hooks | Age, ideal age, biogeochemistry |

---

## Suggested implementation order

```
1. Vertical advection of tracers          — highest immediate impact, self-contained
2. Horizontal momentum advection          — enables realistic mesoscale dynamics
3. Nonlinear EOS                          — needed before meaningful thermohaline runs
4. Convective adjustment                  — required for stability in deep convection regions
5. Solar penetration                      — cheap fix, large effect on ML depth
6. Quadratic bottom drag                  — cheap fix, better energy dissipation
7. Full KPP / ePBL                        — replaces simplified mixing closure
8. GM/Redi                                — enables coarse-resolution global runs
9. PPM tracer advection                   — accuracy upgrade, drop-in replacement
10. Biharmonic / Smagorinsky viscosity    — needed at eddy-resolving resolution
```
