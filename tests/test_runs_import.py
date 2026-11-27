"""Importer tests use temporary zip fixtures only; they never touch the real runs/ tree."""
import zipfile
from pathlib import Path

import pytest

from mritrust.runs_import import ImportError_, import_runs, preflight

RUN = "F-P__resnet18_ft__s1"


def make_zip(path: Path, entries: dict[str, bytes], dup: list[tuple[str, bytes]] | None = None) -> Path:
    with zipfile.ZipFile(path, "w") as z:
        for name, data in entries.items():
            z.writestr(name, data)
        for name, data in dup or []:
            with pytest.warns(UserWarning):  # zipfile warns on duplicate names
                z.writestr(name, data)
    return path


def good_entries(run: str = RUN) -> dict[str, bytes]:
    return {f"runs/{run}/metrics.json": b"{}", f"runs/{run}/history.csv": b"epoch\n1\n"}


def tree(root: Path) -> dict[str, bytes]:
    return {str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


def test_imports_new_run_and_is_idempotent(tmp_path):
    z = make_zip(tmp_path / "a.zip", good_entries())
    runs = tmp_path / "runs"
    runs.mkdir()
    plan = import_runs(z, runs)
    assert plan.new_runs == [RUN] and len(plan.new_files) == 2
    assert (runs / RUN / "metrics.json").read_bytes() == b"{}"
    again = import_runs(z, runs)  # second time: nothing new, nothing changed
    assert again.new_files == [] and len(again.identical) == 2 and again.conflicts == []


def test_dry_run_writes_nothing(tmp_path):
    z = make_zip(tmp_path / "a.zip", good_entries())
    runs = tmp_path / "runs"
    runs.mkdir()
    plan = import_runs(z, runs, dry_run=True)
    assert len(plan.new_files) == 2 and tree(runs) == {}


def test_malformed_archive_rejected(tmp_path):
    bad = tmp_path / "bad.zip"
    bad.write_bytes(b"this is not a zip file")
    runs = tmp_path / "runs"
    runs.mkdir()
    with pytest.raises(ImportError_):
        import_runs(bad, runs)
    with pytest.raises(ImportError_):
        import_runs(tmp_path / "missing.zip", runs)
    assert tree(runs) == {}


@pytest.mark.parametrize("name", ["runs/../evil.txt", "../runs/" + RUN + "/metrics.json",
                                  "/abs/runs/" + RUN + "/metrics.json", "runs/" + RUN + "/../../x"])
def test_path_traversal_rejected(tmp_path, name):
    entries = good_entries()
    entries[name] = b"x"
    z = make_zip(tmp_path / "t.zip", entries)
    runs = tmp_path / "runs"
    runs.mkdir()
    with pytest.raises(ImportError_):
        import_runs(z, runs)
    assert tree(runs) == {} and not (tmp_path / "evil.txt").exists()


def test_bad_layout_and_incomplete_run_rejected(tmp_path):
    runs = tmp_path / "runs"
    runs.mkdir()
    deep = make_zip(tmp_path / "deep.zip", {"runs/" + RUN + "/sub/metrics.json": b"{}"})
    with pytest.raises(ImportError_):
        import_runs(deep, runs)
    no_metrics = make_zip(tmp_path / "nm.zip", {"runs/" + RUN + "/history.csv": b"x"})
    with pytest.raises(ImportError_, match="metrics.json"):
        import_runs(no_metrics, runs)
    assert tree(runs) == {}


def test_duplicate_entry_rejected(tmp_path):
    z = make_zip(tmp_path / "d.zip", good_entries(), dup=[(f"runs/{RUN}/history.csv", b"different")])
    runs = tmp_path / "runs"
    runs.mkdir()
    with pytest.raises(ImportError_, match="duplicate"):
        import_runs(z, runs)
    assert tree(runs) == {}


def test_conflicting_existing_file_blocks_whole_import(tmp_path):
    runs = tmp_path / "runs"
    (runs / RUN).mkdir(parents=True)
    (runs / RUN / "history.csv").write_bytes(b"LOCAL VERSION")  # same name, different bytes
    other = "K-A__resnet18_ft__s1"
    entries = {**good_entries(), **good_entries(other)}
    z = make_zip(tmp_path / "c.zip", entries)
    before = tree(runs)
    assert preflight(z, runs).conflicts == [(RUN, "history.csv")]
    with pytest.raises(ImportError_, match="conflicting"):
        import_runs(z, runs)
    assert tree(runs) == before and not (runs / other).exists()  # nothing at all was written


def test_existing_identical_files_and_extra_local_files_preserved(tmp_path):
    runs = tmp_path / "runs"
    (runs / RUN).mkdir(parents=True)
    (runs / RUN / "metrics.json").write_bytes(b"{}")      # identical to archive
    (runs / RUN / "last.pt").write_bytes(b"local only")   # not in archive
    z = make_zip(tmp_path / "i.zip", good_entries())
    plan = import_runs(z, runs)
    assert plan.identical == [(RUN, "metrics.json")] and plan.new_files == [(RUN, "history.csv")]
    assert (runs / RUN / "last.pt").read_bytes() == b"local only"
