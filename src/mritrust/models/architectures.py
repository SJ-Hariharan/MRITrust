"""Model zoo — deliberately small and conventional.

All models take a 3x224x224 ImageNet-normalised tensor (the grayscale MRI is
replicated to 3 channels) so preprocessing, inference and Grad-CAM are identical
across architectures.

* ``smallcnn``          stride-2 stem + 4 conv blocks trained from scratch (~1.2M params): "how far
                        do you get without ImageNet features?"
* ``resnet18_frozen``   ImageNet ResNet-18, backbone frozen *and kept in eval mode*
                        (BatchNorm running statistics are not updated), linear head trained.
* ``resnet18_ft``       ImageNet ResNet-18, all layers fine-tuned.
* ``efficientnet_b0_ft`` ImageNet EfficientNet-B0, all layers fine-tuned.
"""
from __future__ import annotations

import torch
from torch import nn
from torchvision import models

MODEL_NAMES = ["smallcnn", "resnet18_frozen", "resnet18_ft", "efficientnet_b0_ft"]


class SmallCNN(nn.Module):
    def __init__(self, num_classes: int):
        super().__init__()

        def block(cin, cout):
            return nn.Sequential(
                nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            )

        # stride-2 stem keeps it cheap enough to train on a laptop GPU
        stem = nn.Sequential(nn.Conv2d(3, 32, 5, stride=2, padding=2, bias=False), nn.BatchNorm2d(32), nn.ReLU(inplace=True))
        self.features = nn.Sequential(stem, block(32, 32), block(32, 64), block(64, 128), block(128, 256))
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(256, num_classes))

    def forward(self, x):
        return self.classifier(torch.flatten(self.pool(self.features(x)), 1))


class FrozenBackbone(nn.Module):
    """Wraps a model whose backbone must stay frozen and in eval mode.

    ``model.train()`` normally flips every BatchNorm layer into training mode,
    which would silently update the ImageNet running statistics even though no
    gradients flow. We override ``train`` so only the head is ever put in train mode.
    """

    def __init__(self, net: nn.Module, head: nn.Module):
        super().__init__()
        self.net = net
        self.head = head
        for p in self.net.parameters():
            p.requires_grad = False
        for p in self.head.parameters():
            p.requires_grad = True

    def train(self, mode: bool = True):
        super().train(mode)
        self.net.eval()
        self.head.train(mode)
        return self

    def forward(self, x):
        return self.net(x)


def build_model(name: str, num_classes: int, pretrained: bool = True) -> nn.Module:
    # keep downloaded ImageNet weights inside the project's data/cache (git-ignored)
    import os

    from mritrust.config import cache_dir

    os.environ.setdefault("TORCH_HOME", str(cache_dir() / "torch"))
    if name == "smallcnn":
        return SmallCNN(num_classes)
    if name.startswith("resnet18"):
        w = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        net = models.resnet18(weights=w)
        net.fc = nn.Linear(net.fc.in_features, num_classes)
        return FrozenBackbone(net, net.fc) if name == "resnet18_frozen" else net
    if name == "efficientnet_b0_ft":
        w = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        net = models.efficientnet_b0(weights=w)
        net.classifier[1] = nn.Linear(net.classifier[1].in_features, num_classes)
        return net
    raise ValueError(f"unknown model {name}; choose from {MODEL_NAMES}")


def gradcam_target_layer(model: nn.Module, name: str) -> nn.Module:
    """Last convolutional stage — the usual Grad-CAM target."""
    if name == "smallcnn":
        return model.features[-1]
    if name == "resnet18_frozen":
        return model.net.layer4
    if name == "resnet18_ft":
        return model.layer4
    if name == "efficientnet_b0_ft":
        return model.features[-1]
    raise ValueError(name)


class ModelStages:
    """The network split at the Grad-CAM target layer and at the final linear layer, without hooks.

    ``trunk(x)``      -> activations of the last convolutional stage (the Grad-CAM target layer)
    ``embed(acts)``   -> penultimate embedding = the input of the final linear layer (what the
                         Mahalanobis OOD detector was fitted on)
    ``head(emb)``     -> logits

    ``head(embed(trunk(x)))`` performs exactly the operations of ``model(x)`` (``tests/test_models.py``
    checks bitwise equality for every architecture). Nothing is stored on the object, so one
    instance can serve concurrent requests: each call's tensors stay local to that call.
    """

    def __init__(self, model: nn.Module, name: str):
        self.model, self.name = model, name
        if name == "efficientnet_b0_ft":
            self.trunk = model.features
            self._pool = lambda a: model.classifier[:-1](torch.flatten(model.avgpool(a), 1))
            self.head = model.classifier[-1]
        elif name in ("resnet18_ft", "resnet18_frozen"):
            net = model.net if name == "resnet18_frozen" else model
            self.trunk = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool, net.layer1, net.layer2, net.layer3, net.layer4)
            self._pool = lambda a: torch.flatten(net.avgpool(a), 1)
            self.head = net.fc
        elif name == "smallcnn":
            self.trunk = model.features
            self._pool = lambda a: model.classifier[:-1](torch.flatten(model.pool(a), 1))
            self.head = model.classifier[-1]
        else:
            raise ValueError(name)

    def embed(self, acts: torch.Tensor) -> torch.Tensor:
        return self._pool(acts)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (target-layer activations, embedding, logits)."""
        acts = self.trunk(x)
        emb = self.embed(acts)
        return acts, emb, self.head(emb)
