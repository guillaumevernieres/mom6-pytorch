# Claude Prompt: Implement Single-Column Mode in mom6torch

I need you to implement a first-class **single-column mode** for `mom6torch`.

## Context

- `mom6torch` can already run a `ny=1, nx=1` C-grid smoke test.
- The current behavior is accidental rather than documented/supported.
- I want something closer to an atmosphere-model SCM: a deliberate column configuration where horizontal dynamics are disabled or guaranteed inactive, while vertical physics, surface forcing, tendencies, and autodiff can be tested cleanly.

## Goal

Implement a minimal, clean single-column workflow without forking the physics implementation.

## Design constraints

1. Reuse the existing `CGridOceanCore` / state tuple / vertical physics code as much as possible.
2. Do **not** create a separate duplicate ocean model.
3. Represent the column as a `1x1` horizontal C-grid.
4. Use `periodic_x=False`.
5. Ensure horizontal advection, horizontal pressure-gradient effects, and horizontal transport terms are zero or disabled by construction.
6. Keep the implementation small and easy to review.
7. Preserve autodiff through the full timestep.
8. Add tests before adding complexity.

## Implementation tasks

### 1. Add a single-column helper

Add either:

```python
single_column_grid(...)
```

or:

```python
make_single_column_core(...)
```

depending on what best fits the existing code style.

The helper should:

- construct a `ny=1, nx=1` grid
- create valid C-grid metrics
- initialize valid `u`, `v`, `h`, `T`, `S`, and `eta` shapes
- route through the existing `CGridOceanCore`
- document expected tensor shapes

Expected shapes are likely:

```python
u_face: (nz, 1, 1)
v_face: (nz, 2, 1)
h:      (nz, 1, 1)
T:      (nz, 1, 1)
S:      (nz, 1, 1)
eta:    (1, 1)
```

Confirm these from the current code and adjust if needed.

### 2. Add an example

Add:

```text
examples/single_column.py
```

The example should:

- build a simple single-column ocean
- run for several timesteps
- apply simple surface forcing if the current API supports it
- exercise vertical mixing
- print or save basic diagnostics:
  - T profile
  - S profile
  - h profile
  - optional Kz / N2 / MLD if available
- run without plotting dependencies unless plotting already exists in the project

Keep this example minimal. No giant notebook, no framework circus.

### 3. Add regression tests

Add tests for the following.

#### Forward run

- `ny=1, nx=1`, `nz > 1`
- timestep runs without error
- output tensors have expected shapes
- values are finite

#### Autodiff

- compute a scalar loss from the output state
- call `backward()`
- verify finite gradients for differentiable inputs

#### Horizontal leakage

Add a test that verifies horizontal-only tendencies are zero or inactive in the single-column case.

This does not need to be a perfect physics proof, but it should catch accidental future changes that introduce horizontal coupling into the SCM path.

#### Optional TLM/adjoint consistency

If there is already a finite-difference or dot-product test framework, add a small single-column version.

If not, do not invent a large framework.

### 4. Documentation

Add a short docs section or README note explaining:

- single-column mode is implemented as a `1x1` C-grid
- it is intended for vertical physics, surface forcing, EOS/pressure-column behavior, and autodiff tests
- it is not a full 3D dynamics configuration
- horizontal dynamics are disabled or collapse to zero
- expected state tensor shapes

### 5. Keep the patch minimal

Please avoid:

- broad refactors
- changing public APIs unnecessarily
- duplicating vertical physics
- introducing new dependencies
- adding plotting-heavy examples
- implementing a full MOM6 SCM science package

## Preferred workflow

1. Inspect current grid/core/state APIs.
2. Identify the smallest helper location.
3. Add tests first or alongside implementation.
4. Run the relevant test subset.
5. Summarize exactly what changed and what remains intentionally unsupported.

## Acceptance criteria

- `examples/single_column.py` runs.
- Unit tests cover forward execution and autodiff.
- The single-column helper uses the existing core/physics path.
- Horizontal terms are either provably zero for `1x1` or explicitly bypassed in a documented way.
- No unnecessary architectural churn.

## Suggested Claude model setting

Use **medium** first. This is a constrained implementation, not a “rewrite the ocean” moment.

Use **high** only if Claude starts missing the grid staggering details or inventing a parallel SCM universe.
