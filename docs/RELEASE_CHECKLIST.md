# Release checklist (for a later, human-reviewed release)

No release, tag, archive or DOI exists yet. This checklist is for the maintainer to work through by
hand. Tagging, publishing a GitHub release and creating a Zenodo record are owner actions and are not
automated here.

A release of MRITrust is a **research software release**. It must not be described as clinically
ready, validated, or tested on an independent external cohort.

## 1. Content checks

- [ ] `mritrust verify` passes. Split checksums are unchanged: `git diff <previous release> -- data/manifests/splits/` is empty.
- [ ] `mritrust doctor` runs on a fresh clone and reports the expected "no data" state.
- [ ] Tests pass the way CI runs them (`MRITRUST_DATA_DIR`/`MRITRUST_RUNS_DIR` pointing at empty
      directories) and, if the data is available, with local data and runs.
- [ ] The latest `tests` and `codeql` workflow runs on `main` are green on GitHub. Check them on the
      Actions tab; do not assume.
- [ ] Reported numbers in `README.md` match `reports/results/RESULTS.md`, which `mritrust report` generates.
- [ ] Nothing in the diff since the last release changes model selection, configs, splits, the test
      protocol or results. If something does, it is documented as a deviation with new, separate runs.
- [ ] Limitations are intact: `docs/LIMITATIONS.md`, `docs/LIMITATION_REGISTER.md`, the README scope table,
      and the app's disclaimer and limitation list.
- [ ] No raw or derived dataset images other than the attributed Figshare figures, no checkpoints, caches
      or archives. To check:
      `git ls-files | grep -Ei '\.(pt|pth|npy|npz|mat|zip|h5)$'` prints nothing, and
      `git ls-files -z | xargs -0 du -k | sort -n | tail` shows no unexpected large files.
- [ ] No secrets: `.env` is not tracked, and `git grep -nI -E '(api[_-]?key|token|secret|password)\s*[:=]'`
      shows only documentation.
- [ ] `CHANGELOG.md`: move "Unreleased" under the new version and date. Bump `version` in `pyproject.toml`,
      `CITATION.cff` and the FastAPI app version in `src/mritrust/api/main.py`. Add `date-released` to `CITATION.cff`.

## 2. Release notes (template)

> MRITrust vX.Y.Z is an educational research prototype for leakage-aware evaluation of brain-MRI
> tumour-type classifiers on curated 2-D slices. It is not a medical device and must not be used for
> diagnosis, screening, triage or treatment decisions. It has no "no tumour" class and cannot detect
> tumours. All performance figures are internal (held-out patients or images from the same public
> datasets). F-X is a source-shift stress test with unverified labels. BDNeuro-MRI v9 was withdrawn as an
> external test after an audit found 87.7 % of its images duplicated Kaggle/Figshare images.
> No model weights or dataset images are included.
>
> Changes: (from CHANGELOG.md)

## 3. Tag and GitHub release (owner)

```bash
git switch main && git pull --ff-only
git tag -a vX.Y.Z -m "MRITrust vX.Y.Z (research software release)"
git push origin vX.Y.Z
```

Then create the release from the tag on GitHub (**Releases → Draft a new release**), paste the notes and
attach nothing beyond the automatic source archives.

## 4. Zenodo archive and DOI (owner, optional)

1. Sign in at zenodo.org with GitHub, open **GitHub** in the account menu, and switch on
   `SJ-Hariharan/MRITrust`. This must happen **before** the release is published: Zenodo archives
   releases published after the switch is on.
2. Publish the GitHub release (step 3). Zenodo creates a record from the source archive and uses
   `CITATION.cff` for its metadata.
3. Check the Zenodo record: title, author, licence (MIT), and a description that keeps the
   "not a medical device" wording. Fix them on Zenodo if needed.
4. Add the DOI to `CITATION.cff` (`doi:`) and a DOI badge to `README.md` in a follow-up commit. Do not
   add a DOI before the record exists.

The archive contains only the repository: code, manifests and reports. Dataset images and checkpoints
are not in git, so they are not archived. Their licences are listed in `README.md`.

## 5. Repository settings worth checking (owner, Settings tab)

These cannot be confirmed from the repository files. Check each in the GitHub UI:

- **Code security**: private vulnerability reporting (needed for the route in `SECURITY.md`), Dependabot
  alerts, Dependabot security updates, and secret scanning with push protection.
- **Code scanning**: `.github/workflows/codeql.yml` is an "advanced setup". Leave "default setup" off, or
  delete the workflow.
- **Branches**: a ruleset or branch protection for `main` that requires the `tests` checks and blocks force pushes.
- **About** panel: topics (for example `medical-imaging`, `reproducibility`, `data-leakage`, `pytorch`).
