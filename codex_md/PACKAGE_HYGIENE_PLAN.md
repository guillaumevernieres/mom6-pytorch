# Package Hygiene Milestone

## Summary

Clean up the `mom6torch` project so it is ready to commit and easier to maintain. Remove generated artifacts from the intended tracked set, improve ignore rules, tighten project metadata, and add a lightweight packaging/import smoke test.

## Key Changes

- Ignore Python bytecode, pytest caches, egg-info metadata, build/dist outputs, and temporary export artifacts.
- Remove generated cache and editable-install metadata directories under `mom6torch`.
- Keep the package name `torchzcore` and import path `torchzcore`.
- Add a public import/package smoke test.

## Test Plan

- Run `pytest -q tests/torchzcore`.
- Confirm generated cache and egg-info files no longer appear in `git status --short --untracked-files=all mom6torch`.

## Assumptions

- Generated caches and egg-info directories are not intended to be committed.
- This milestone is cleanup only; no model behavior should change.
