import numpy as np
from mritrust.evaluation.metrics import point_metrics, cluster_bootstrap, expected_calibration_error, brier

C = ["a", "b", "c"]


def test_perfect_predictions():
    y = np.array([0, 1, 2, 0, 1, 2])
    p = np.eye(3)[y]
    m = point_metrics(y, p, C)
    assert m["accuracy"] == 1 and m["macro_f1"] == 1 and m["roc_auc_ovr_macro"] == 1
    assert m["ece"] == 0 and m["brier"] == 0
    assert m["confusion_matrix"] == [[2, 0, 0], [0, 2, 0], [0, 0, 2]]


def test_known_confusion_and_macro_f1():
    y = np.array([0, 0, 1, 1, 2, 2])
    pred = np.array([0, 1, 1, 1, 2, 0])
    m = point_metrics(y, np.eye(3)[pred] * 0.9 + 0.1 / 3, C)
    assert abs(m["accuracy"] - 4 / 6) < 1e-9
    # per-class F1: a: P=1/2 R=1/2 ->.5 ; b: P=2/3 R=1 ->.8 ; c: P=1 R=.5 -> 2/3
    assert abs(m["macro_f1"] - (0.5 + 0.8 + 2 / 3) / 3) < 1e-9


def test_ece_overconfident_model():
    y = np.array([0, 1] * 50)
    p = np.tile([[0.9, 0.1]], (100, 1))  # always says class 0 with 0.9; correct half the time
    ece, table = expected_calibration_error(p, y)
    assert abs(ece - 0.4) < 1e-9 and table[0]["n"] == 100
    assert abs(brier(p, y) - (0.5 * (0.01 + 0.01) + 0.5 * (0.81 + 0.81))) < 1e-9


def test_cluster_bootstrap_interval_contains_estimate_and_is_wider_than_naive():
    rng = np.random.default_rng(0)
    clusters = np.repeat(np.arange(40), 10)
    y = rng.integers(0, 3, 400)
    # correctness is shared within a cluster -> strong intra-cluster correlation
    good = rng.random(40) < 0.7
    pred = np.where(np.repeat(good, 10), y, (y + 1) % 3)
    p = np.eye(3)[pred] * 0.8 + 0.2 / 3
    acc = (pred == y).mean()
    ci = cluster_bootstrap(y, p, clusters, n_boot=300)
    naive = cluster_bootstrap(y, p, np.arange(400), n_boot=300)
    assert ci["accuracy"][0] <= acc <= ci["accuracy"][1]
    assert (ci["accuracy"][1] - ci["accuracy"][0]) > 1.5 * (naive["accuracy"][1] - naive["accuracy"][0])
