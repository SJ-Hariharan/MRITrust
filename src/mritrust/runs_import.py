"""Safe, idempotent import of run directories from a results archive into ``runs/``.

Used to merge training runs produced on another machine (Colab/Kaggle) into the local
``runs/`` tree. Design rules:

* Preflight first: the whole archive is validated and compared with ``runs/`` *before* any
  file is written. Any problem (corrupt zip, unsafe path, bad layout, duplicate entry,
  run without ``metrics.json``, or an existing file whose contents differ) aborts with
  nothing written.
* Existing files are never overwritten. Identical files are skipped, so re-running the
  same import is a no-op.
* Expected layout: ``runs/<protocol>__<model>__s<seed>/<file>`` (no deeper nesting), and only
  finished-run files: metrics.json, config.json, history.csv, predictions_*.csv, best.pt.
  ``last.pt`` resume states are refused (they need unsafe unpickling).
* Imported ``best.pt`` files are later loaded with ``torch.load(weights_only=True)``.
"""
from __future__ import annotations

import hashlib
import os
import re
import stat
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

RUN_NAME = re.compile(r"^[A-Za-z0-9-]+__[A-Za-z0-9_]+__s\d+$")
FILE_NAME = re.compile(r"^[A-Za-z0-9_.@-]+$")
# Only finished-run artefacts. ``last.pt`` (resume state) is refused: it is unpickled with
# weights_only=False on resume, so importing one from an archive would allow code execution.
ALLOWED_FILES = re.compile(r"^(metrics\.json|config\.json|history\.csv|best\.pt|predictions_[A-Za-z0-9-]+\.csv)$")


class ImportError_(Exception):
    """Archive is unusable or the import would conflict; nothing was written."""


@dataclass
class Plan:
    new_files: list[tuple[str, str]] = field(default_factory=list)       # (run, file) to write
    identical: list[tuple[str, str]] = field(default_factory=list)       # already present, same bytes
    conflicts: list[tuple[str, str]] = field(default_factory=list)       # present, different bytes
    runs: list[str] = field(default_factory=list)
    new_runs: list[str] = field(default_factory=list)                    # run dirs absent locally


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _open(archive: Path) -> zipfile.ZipFile:
    try:
        z = zipfile.ZipFile(archive)
    except (zipfile.BadZipFile, FileNotFoundError, IsADirectoryError, OSError) as e:
        raise ImportError_(f"cannot open archive {archive}: {e}") from e
    bad = z.testzip()
    if bad is not None:
        raise ImportError_(f"corrupt member in archive: {bad}")
    return z


def _members(z: zipfile.ZipFile) -> dict[tuple[str, str], zipfile.ZipInfo]:
    out: dict[tuple[str, str], zipfile.ZipInfo] = {}
    for info in z.infolist():
        name = info.filename
        if info.is_dir():
            continue
        if "\\" in name or name.startswith("/") or re.match(r"^[A-Za-z]:", name):
            raise ImportError_(f"unsafe path in archive: {name!r}")
        parts = name.split("/")
        if any(p in ("", ".", "..") for p in parts):
            raise ImportError_(f"unsafe path in archive: {name!r}")
        if stat.S_ISLNK(info.external_attr >> 16):
            raise ImportError_(f"symlink in archive: {name!r}")
        if len(parts) != 3 or parts[0] != "runs":
            raise ImportError_(f"unexpected layout (want runs/<run>/<file>): {name!r}")
        run, fname = parts[1], parts[2]
        if not RUN_NAME.match(run):
            raise ImportError_(f"bad run name: {run!r}")
        if not FILE_NAME.match(fname):
            raise ImportError_(f"bad file name: {fname!r}")
        if not ALLOWED_FILES.match(fname):
            raise ImportError_(f"file type not importable (allowed: metrics.json, config.json, history.csv, "
                               f"predictions_*.csv, best.pt): {name!r}")
        if (run, fname) in out:
            raise ImportError_(f"duplicate entry in archive: {name!r}")
        out[(run, fname)] = info
    if not out:
        raise ImportError_("archive contains no run files")
    return out


def preflight(archive: Path, runs_root: Path) -> Plan:
    """Validate the archive and compare it with ``runs_root``. Writes nothing."""
    with _open(Path(archive)) as z:
        members = _members(z)
        plan = Plan(runs=sorted({r for r, _ in members}))
        for run in plan.runs:
            if (run, "metrics.json") not in members:
                raise ImportError_(f"run {run} has no metrics.json (incomplete run)")
        plan.new_runs = [r for r in plan.runs if not (runs_root / r).exists()]
        for (run, fname), info in sorted(members.items()):
            dest = runs_root / run / fname
            if not dest.exists():
                plan.new_files.append((run, fname))
            elif dest.is_file() and dest.stat().st_size == info.file_size and _sha256_file(dest) == _sha256(z.read(info)):
                plan.identical.append((run, fname))
            else:
                plan.conflicts.append((run, fname))
    return plan


def import_runs(archive: Path, runs_root: Path, dry_run: bool = False) -> Plan:
    """Preflight, then write only the missing files. Raises ImportError_ on any problem."""
    runs_root = Path(runs_root)
    plan = preflight(archive, runs_root)
    if plan.conflicts:
        listing = ", ".join(f"{r}/{f}" for r, f in plan.conflicts)
        raise ImportError_(f"{len(plan.conflicts)} conflicting existing file(s), nothing written: {listing}")
    if dry_run:
        return plan
    with zipfile.ZipFile(archive) as z:
        for run, fname in plan.new_files:
            dest = runs_root / run / fname
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_name(dest.name + ".part")
            tmp.write_bytes(z.read(f"runs/{run}/{fname}"))
            os.replace(tmp, dest)
    return plan


def main(argv: list[str]) -> None:
    import sys

    from mritrust.config import runs_dir

    args = [a for a in argv if not a.startswith("--")]
    dry = "--dry-run" in argv
    if len(args) != 1:
        sys.exit("usage: mritrust import-runs ARCHIVE.zip [--dry-run]")
    try:
        plan = import_runs(Path(args[0]), runs_dir(), dry_run=dry)
    except ImportError_ as e:
        sys.exit(f"import refused: {e}")
    verb = "would import" if dry else "imported"
    print(f"{verb}: {len(plan.new_runs)} new run(s), {len(plan.new_files)} new file(s); "
          f"{len(plan.identical)} identical file(s) skipped")
    for r in plan.new_runs:
        print("  +", r)
