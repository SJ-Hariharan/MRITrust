## What and why

<!-- One or two sentences. Link the issue if there is one. -->

## Checks run

- [ ] `mritrust verify`
- [ ] `MRITRUST_DATA_DIR=/tmp/no-data MRITRUST_RUNS_DIR=/tmp/no-runs python -m pytest -rs` (as in CI)
- [ ] `python -m pytest` with local data and runs (if available)
- [ ] `git diff --check`

## Scope rules (see CONTRIBUTING.md)

- [ ] No change to model selection, configs, committed splits, test protocol or reported results
- [ ] No images, checkpoints, caches or other data files added
- [ ] No clinical, diagnostic or "external validation" claims added; existing limitations kept
- [ ] Docs updated for any changed behaviour (`docs/API_CONTRACT.md` for API changes)
