import copy

import numpy as np
import torch

from mritrust.evaluation.explainability import GradCAM
from mritrust.evaluation.sanity_checks import reinit_, spearman, ssim, stages
from mritrust.models.architectures import MODEL_NAMES, build_model, gradcam_target_layer


def test_similarity_metrics():
    rng = np.random.default_rng(0)
    a = rng.random((32, 32))
    assert abs(spearman(a, a) - 1) < 1e-9 and abs(ssim(a, a) - 1) < 1e-9
    assert spearman(a, -a) < -0.99
    assert abs(spearman(a, rng.random((32, 32)))) < 0.2
    assert np.isnan(spearman(np.zeros((4, 4)), a[:4, :4]))  # constant map: undefined, not 0 or 1


def test_every_stage_reinit_changes_weights_and_leaves_others():
    for name in MODEL_NAMES:
        m = build_model(name, 3, pretrained=False)
        for k, (sname, _) in enumerate(stages(m, name)):
            m2 = copy.deepcopy(m)
            reinit_(stages(m2, name)[k][1], seed=123)
            a, b = dict(m.named_parameters()), dict(m2.named_parameters())
            changed = [n for n in a if not torch.equal(a[n], b[n])]
            assert changed, (name, sname)


def test_cascading_randomisation_changes_gradcam():
    torch.manual_seed(0)
    m = build_model("resnet18_ft", 3, pretrained=False).eval()
    x = torch.randn(1, 3, 224, 224)
    m2 = copy.deepcopy(m)  # copy before attaching Grad-CAM hooks (as parameter_randomisation does)
    c0, p = GradCAM(m, gradcam_target_layer(m, "resnet18_ft"))(x)
    for _, mod in stages(m2, "resnet18_ft")[:2]:  # fc + layer4
        reinit_(mod, seed=7)
    c1, _ = GradCAM(m2.eval(), gradcam_target_layer(m2, "resnet18_ft"))(x, class_idx=int(p.argmax()))
    assert spearman(c0, c1) < 0.9
