# Security policy

MRITrust is an educational research prototype. It is not a medical device, and it is not built or
supported for clinical use. The web app is meant to run on your own machine only
(`mritrust serve` binds to 127.0.0.1). Do not expose it to a network.

## Supported versions

Only the latest commit on `main` gets fixes. There are no supported releases yet.

## Reporting a vulnerability

Please report it privately, not in a public issue:

1. Go to the repository's **Security** tab and choose **Report a vulnerability**. This uses GitHub's
   private vulnerability reporting.
2. If that option is not shown, open a public issue titled "Request for a private security contact"
   **without** any details of the problem. The maintainer will arrange a private channel.

Include the affected file or endpoint, steps to reproduce, and the impact you expect. Do not include
patient data or images you are not licensed to share. This is a solo project maintained on a
best-effort basis, so there is no guaranteed response time.

## In scope

- The local API (`src/mritrust/api/`): upload handling (size, format and dimension limits;
  decompression bombs), path handling in the gallery endpoint, and any way an upload could be written
  to disk or logs.
- Checkpoint loading (`src/mritrust/models/predict.py`): checkpoints are loaded with
  `torch.load(..., weights_only=True)`, and malicious or corrupted files must not execute code.
- The run importer (`mritrust import-runs`): unsafe archive paths, overwrites, unexpected file types.
- Dataset downloads: checksum verification.
- The GitHub Actions workflows.

## Out of scope

- Model accuracy, robustness or misclassification. These are research limitations, documented in
  [docs/LIMITATIONS.md](docs/LIMITATIONS.md). Please report them as ordinary issues.
- Deployments of the app to a network by third parties, which this project advises against.
