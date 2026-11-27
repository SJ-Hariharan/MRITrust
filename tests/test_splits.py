import numpy as np
import pandas as pd
import pytest
from mritrust.data.split import three_way, PROTOCOLS
from conftest import needs_manifests


def test_three_way_respects_groups_and_stratifies():
    rng = np.random.default_rng(0)
    n = 600
    df = pd.DataFrame({"label": rng.choice(["a", "b", "c"], n), "g": rng.integers(0, 120, n)})
    df["label"] = df.groupby("g").label.transform("first")  # one label per group, like patients
    s = three_way(df, "g", seed=0)
    assert df.assign(s=s).groupby("g").s.nunique().max() == 1
    frac = s.value_counts(normalize=True)
    assert 0.12 < frac["test"] < 0.28 and 0.1 < frac["val"] < 0.25
    assert set(df.assign(s=s).query("s=='test'").label) == {"a", "b", "c"}


@needs_manifests
@pytest.mark.parametrize("proto", ["K-B", "K-C", "F-P"])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_saved_splits_have_no_cross_partition_leakage(proto, seed):
    from mritrust.config import manifests_dir
    sp = pd.read_csv(manifests_dir() / "splits" / f"{proto}_seed{seed}.csv")
    a = pd.read_csv(manifests_dir() / "audit_images.csv", dtype={"linked_pid": str})
    d = sp.merge(a, on="uid")
    keys = ["dup_group"] + (["linked_pid"] if proto in ("K-C", "F-P") else [])
    for k in keys:
        per = d.dropna(subset=[k]).groupby(k).split.nunique()
        assert per.max() == 1, f"{proto} seed{seed}: {k} crosses partitions"


@needs_manifests
def test_official_split_is_leaky_as_audited():
    from mritrust.config import manifests_dir
    sp = pd.read_csv(manifests_dir() / "splits" / "K-A_seed0.csv")
    a = pd.read_csv(manifests_dir() / "audit_images.csv", dtype={"linked_pid": str})
    d = sp.merge(a, on="uid")
    tr = set(d[d.split == "train"].linked_pid.dropna()) | set(d[d.split == "val"].linked_pid.dropna())
    te = set(d[d.split == "test"].linked_pid.dropna())
    assert len(tr & te) >= 200


@needs_manifests
def test_external_set_excludes_figshare_derived_images():
    from mritrust.config import manifests_dir
    fx = pd.read_csv(manifests_dir() / "splits" / "F-X_seed0.csv")
    a = pd.read_csv(manifests_dir() / "audit_images.csv").set_index("uid")
    assert (a.loc[fx.uid, "provenance"] == "non_figshare").all()
    assert a.loc[fx.uid, "dup_group"].is_unique
    assert set(fx.label) <= {"glioma", "meningioma", "pituitary"}
