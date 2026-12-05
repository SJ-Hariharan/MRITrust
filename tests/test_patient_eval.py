import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mritrust.config import runs_dir
from mritrust.reliability.patient_eval import _align, bootstrap, concentration, evaluate, policy_table, validate_msp, write_markdown


def test_policy_counts_and_per_class():
    labels = np.array(["a", "a", "b", "b"])
    pred = labels.copy()
    out = policy_table(labels, pred, np.array([.9, .4, .4, .9]), np.array([1., 0., 1., 0.]), ["a", "b"], .5, .5)
    assert out["rejections"] == {"low_confidence_not_ood": 1, "ood_not_low_confidence": 1, "both": 1, "combined": 3}
    assert out["per_class"]["a"]["rejections"]["combined"] == 2 and out["per_class"]["b"]["rejections"]["combined"] == 1
    assert out["confidence_only"]["coverage"] == .5
    assert out["per_class"]["a"]["confidence_only"]["coverage"] == .5


def test_alignment_fails_for_uid_and_labels():
    expected = pd.DataFrame({"uid": ["u1", "u2"], "label": ["a", "b"]})
    pred = pd.DataFrame({"uid": ["u2", "u1"], "label": ["b", "a"], "pred": ["b", "a"], "p_a": [.1, .9], "p_b": [.9, .1]})
    aligned = _align(pred, expected, ["a", "b"], "test")
    assert aligned.uid.tolist() == ["u1", "u2"]
    with pytest.raises(ValueError): _align(pred.iloc[:1], expected, ["a", "b"], "test")


def test_msp_mismatch_fails():
    with pytest.raises(ValueError, match="float32"):
        validate_msp(np.array([.9]), np.array([.5]), .5, "test")


def test_bootstrap_deterministic_patient_clusters():
    frame = pd.DataFrame({"patient_id": ["p1"] * 8 + ["p2"], "cal_conf": [.9] * 9,
                          "mahalanobis": [0.] * 9, "pred": ["a"] * 8 + ["b"],
                          "label": ["a"] * 8 + ["a"]})
    a = bootstrap(frame, ["a", "b"], .5, 1., 100, 4)
    b = bootstrap(frame, ["a", "b"], .5, 1., 100, 4)
    assert a == b
    assert a["full_coverage_accuracy"]["upper"] == pytest.approx(1.0)


def test_no_patient_ids_in_serialized_aggregate():
    ids = {"synthetic-patient-alpha", "synthetic-patient-beta"}
    frame = pd.DataFrame({"patient_id": list(ids), "label": ["a", "b"], "pred": ["a", "a"]})
    out = concentration(frame, np.array([True, True]))
    serialized = json.dumps(out) + "# Patient-level Markdown aggregate"
    assert not any(pid in serialized for pid in ids)


@pytest.mark.skipif(not (runs_dir() / "F-P__efficientnet_b0_ft__s0" / "predictions_test.csv").exists(), reason="real run artifacts absent")
def test_real_deployed_run(tmp_path):
    out = evaluate(repetitions=10)
    md = tmp_path / "report.md"
    write_markdown(out, md)
    encoded = json.dumps(out) + md.read_text()
    images = pd.read_csv(Path(__file__).parents[1] / "data/manifests/images.csv", dtype={"patient_id": str})
    assert out["n"] == 614 and out["test_patients"] == 46
    assert out["errors"]["meningioma_to_glioma_slices"] == 22
    assert round(out["policy"]["test"]["confidence_only"]["coverage"], 3) == .936
    assert round(out["policy"]["test"]["combined"]["coverage"], 3) == .899
    assert round(out["policy"]["kaggle_no_tumour"]["coverage"]["combined"], 3) == .199
    assert round(out["policy"]["fx_source_shift"]["combined"]["coverage"], 3) == .475
    assert not any(str(pid) in encoded for pid in images.patient_id.dropna().unique())
    assert "/Users/" not in encoded and "/home/" not in encoded  # no local paths in provenance
    assert all(v["matches"] for d in out["policy"]["matches_recorded"].values() for v in d.values())
    assert out["patient_level"]["errors"] == 3 and out["errors"]["affected_patient_concentration"]["affected_patients"] == 7


def test_committed_patient_reports_contain_no_patient_ids():
    """Runs in CI (no data needed): the committed aggregate outputs must not contain any patient id."""
    root = Path(__file__).parents[1]
    out = [root / "reports/patients/patient_analysis.json", root / "reports/patients/PATIENT_ANALYSIS.md"]
    if not all(p.exists() for p in out):
        pytest.skip("patient reports not generated")
    text = "".join(p.read_text() for p in out)
    ids = pd.read_csv(root / "data/manifests/images.csv", usecols=["patient_id"], dtype={"patient_id": str}).patient_id.dropna().unique()
    assert len(ids) > 200 and not any(pid in text for pid in ids)
    assert "/Users/" not in text and "/home/" not in text
    r = json.loads(out[0].read_text())
    assert r["provenance"]["msp_reconstruction"]["test_changed_decisions_at_tau"] == 0
    assert all(v["matches"] for d in r["policy"]["matches_recorded"].values() for v in d.values())
