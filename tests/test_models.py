import numpy as np
import torch
from torch import nn
from mritrust.models.architectures import MODEL_NAMES, build_model, gradcam_target_layer
from mritrust.evaluation.explainability import GradCAM, mask_agreement


def test_all_models_forward_shapes():
    x = torch.randn(2, 3, 224, 224)
    for name in MODEL_NAMES:
        m = build_model(name, 3, pretrained=False).eval()
        assert m(x).shape == (2, 3)
        gradcam_target_layer(m, name)  # exists


def test_frozen_backbone_keeps_batchnorm_stats_and_weights():
    m = build_model("resnet18_frozen", 3, pretrained=False)
    m.train()
    bn = m.net.bn1
    before_rm = bn.running_mean.clone()
    before_w = m.net.conv1.weight.clone()
    head_before = m.head.weight.clone()
    opt = torch.optim.SGD([p for p in m.parameters() if p.requires_grad], lr=0.1)
    for _ in range(3):
        opt.zero_grad()
        nn.functional.cross_entropy(m(torch.randn(4, 3, 64, 64) * 3 + 1), torch.tensor([0, 1, 2, 0])).backward()
        opt.step()
    assert not bn.training, "backbone BatchNorm must stay in eval mode"
    assert torch.equal(bn.running_mean, before_rm), "running stats changed"
    assert torch.equal(m.net.conv1.weight, before_w), "frozen weights changed"
    assert not torch.equal(m.head.weight, head_before), "head did not train"
    assert all(not p.requires_grad for n, p in m.net.named_parameters() if not n.startswith("fc."))


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.conv = nn.Conv2d(3, 4, 3, padding=1)
        self.fc = nn.Linear(4, 2)

    def forward(self, x):
        a = torch.relu(self.conv(x))
        return self.fc(a.mean((2, 3)))


def test_gradcam_matches_manual_computation():
    m = Tiny().eval()
    x = torch.randn(1, 3, 8, 8)
    cam, probs = GradCAM(m, m.conv)(x, class_idx=1)
    # manual: d y1 / d A_k = fc.weight[1,k] / (H*W) * relu'(.)  -> hook is on conv output (pre-ReLU)
    A = m.conv(x).detach()
    grad = (m.fc.weight[1].detach()[None, :, None, None] / 64.0) * (A > 0).float()
    w = grad.mean((2, 3), keepdim=True)
    manual = torch.relu((w * A).sum(1))[0].numpy()
    manual = manual / manual.max() if manual.max() > 0 else manual
    assert np.allclose(cam, manual, atol=1e-5)
    assert abs(float(probs.sum()) - 1) < 1e-6


def test_gradcam_works_through_frozen_backbone():
    m = build_model("resnet18_frozen", 3, pretrained=False).eval()
    cam, _ = GradCAM(m, gradcam_target_layer(m, "resnet18_frozen"))(torch.randn(1, 3, 224, 224))
    assert cam.shape == (224, 224) and 0 <= cam.min() and cam.max() <= 1


def test_mask_agreement_metrics():
    mask = np.zeros((10, 10), bool); mask[2:4, 2:4] = True
    cam = np.zeros((10, 10)); cam[2:4, 2:4] = 1.0
    r = mask_agreement(cam, mask, tolerance=0)
    assert r["energy_in_mask"] == 1 and r["pointing_game"] == 1 and r["iou_at_0.5"] == 1
    assert abs(r["enrichment"] - 25) < 1e-9
    flat = mask_agreement(np.ones((10, 10)), mask, tolerance=0)
    assert abs(flat["enrichment"] - 1) < 1e-9
