import pytest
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


@pytest.mark.parametrize("name", ["smallcnn", "resnet18_frozen", "resnet18_ft", "efficientnet_b0_ft"])
def test_model_stages_reproduce_forward_exactly(name):
    """The hook-free split used by the app performs exactly the operations of model(x), and its
    embedding is the input of the final linear layer (what the Mahalanobis detector was fitted on)."""
    from mritrust.models.architectures import ModelStages
    from mritrust.reliability.ood import FeatureExtractor
    torch.manual_seed(0)
    m = build_model(name, 3, pretrained=False).eval()
    x = torch.randn(2, 3, 224, 224)
    fx = FeatureExtractor(m, name)
    with torch.inference_mode():
        ref = m(x)
        acts, emb, logits = ModelStages(m, name).forward(x)
    fx.remove()
    assert torch.equal(logits, ref) and torch.equal(emb, fx.feats) and acts.ndim == 4


@pytest.mark.parametrize("name", ["smallcnn", "resnet18_frozen", "efficientnet_b0_ft"])
def test_request_gradcam_matches_reference_implementation(name, tmp_path, monkeypatch):
    """Predictor's hook-free Grad-CAM equals the hook-based GradCAM used by the evaluation scripts."""
    import numpy as np
    from PIL import Image
    from mritrust.models.predict import Predictor
    torch.manual_seed(1)
    m = build_model(name, 3, pretrained=False).eval()
    ck = tmp_path / "best.pt"
    torch.save({"model": m.state_dict(), "model_name": name, "classes": ["glioma", "meningioma", "pituitary"],
                "protocol": "F-P", "seed": 0, "input_size": 224}, ck)
    monkeypatch.setenv("MRITRUST_MANIFEST", str(tmp_path / "none.json"))
    p = Predictor(ck, "cpu")
    img = Image.fromarray(np.random.default_rng(0).integers(0, 255, (256, 256), dtype=np.uint8))
    preds = {t: p.predict(img, target_class=t, explain=True) for t in (None, "pituitary")}
    assert all(q.grad is None for q in p.model.parameters())  # explain never writes parameter gradients
    x, _, _ = p._prepare(img)
    for target, pred in preds.items():
        ref_cam, _ = GradCAM(p.model, gradcam_target_layer(p.model, name))(x, class_idx=None if target is None else 2)
        assert np.allclose(pred.explanation.cam, ref_cam, atol=1e-5), name
        assert pred.explanation.target_class == (target or pred.top_class)


def test_ordinary_prediction_never_backpropagates(tmp_path, monkeypatch):
    import numpy as np
    from PIL import Image
    from mritrust.models.predict import Predictor
    m = build_model("smallcnn", 3, pretrained=False).eval()
    ck = tmp_path / "best.pt"
    torch.save({"model": m.state_dict(), "model_name": "smallcnn", "classes": ["glioma", "meningioma", "pituitary"],
                "protocol": "F-P", "seed": 0, "input_size": 224}, ck)
    monkeypatch.setenv("MRITRUST_MANIFEST", str(tmp_path / "none.json"))
    p = Predictor(ck, "cpu")
    monkeypatch.setattr(torch.autograd, "grad", lambda *a, **k: (_ for _ in ()).throw(AssertionError("backprop in predict")))
    monkeypatch.setattr(torch.Tensor, "backward", lambda *a, **k: (_ for _ in ()).throw(AssertionError("backward in predict")))
    pred = p.predict(Image.fromarray(np.random.default_rng(0).integers(0, 255, (128, 128), dtype=np.uint8)))
    assert pred.explanation is None and pred.logits.shape == (3,) and pred.embedding.shape == (256,)
    assert not hasattr(p, "cam") and not hasattr(p, "features")  # no shared hook state on the predictor


def test_concurrent_requests_do_not_mix_state(tmp_path, monkeypatch):
    """Many threads share one Predictor (as the API threadpool does): every result must equal the
    sequential result for the same image and target class (logits, embedding, heatmap)."""
    from concurrent.futures import ThreadPoolExecutor
    import numpy as np
    from PIL import Image
    from mritrust.models.predict import Predictor
    torch.manual_seed(2)
    m = build_model("smallcnn", 3, pretrained=False).eval()
    ck = tmp_path / "best.pt"
    classes = ["glioma", "meningioma", "pituitary"]
    torch.save({"model": m.state_dict(), "model_name": "smallcnn", "classes": classes, "protocol": "F-P", "seed": 0,
                "input_size": 224}, ck)
    monkeypatch.setenv("MRITRUST_MANIFEST", str(tmp_path / "none.json"))
    p = Predictor(ck, "cpu")
    rng = np.random.default_rng(0)
    imgs = [Image.fromarray(rng.integers(0, 255, (160 + 8 * i, 160), dtype=np.uint8)) for i in range(6)]
    jobs = [(i, t) for i in range(len(imgs)) for t in (None, "glioma", "pituitary")]
    ref = {j: p.predict(imgs[j[0]], explain=True, target_class=j[1]) for j in jobs}
    with ThreadPoolExecutor(8) as ex:
        got = list(ex.map(lambda j: (j, p.predict(imgs[j[0]], explain=True, target_class=j[1])), jobs * 4))
    for j, g in got:
        r = ref[j]
        assert np.allclose(g.logits, r.logits, atol=1e-6) and np.allclose(g.embedding, r.embedding, atol=1e-6)
        assert np.allclose(g.explanation.cam, r.explanation.cam, atol=1e-6) and g.explanation.target_class == r.explanation.target_class
