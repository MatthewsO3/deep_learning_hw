"""The network: lab 4's SmallCNN, how the config builds it, and how a checkpoint gives it back.

The network returns a logit. Turning that into a usability prediction is the
job of src/loss.py, so that the loss and the prediction can never disagree.
"""

from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn as nn


def conv_block(
    c_in: int, c_out: int, stride: int = 1, kernel: int = 3
) -> nn.Sequential:
    """Convolution, BatchNorm, ReLU. No bias in the convolution: the norm would subtract it again."""
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, kernel, stride=stride, padding=kernel // 2, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
    )


class SmallCNN(nn.Module):
    """Lab 4's network: a strided stem, conv-pool blocks, average and maximum pooling, one logit.

    The 7 x 7 stride-4 stem reads every pixel of the 768 px page and hands a
    192 px map to the blocks; that is what made 768 px affordable in lab 4.
    Each block runs `convs_per_stage` 3 x 3 convs at one width before halving
    the map (1 is lab 4's net; 2 is a VGG-style deeper stage at the same
    spatial resolution). The pooling concatenates the mean over all positions
    ("how sharp is the page overall") with the maximum ("how strong is the
    strongest response anywhere"). The forward pass returns a logit;
    src/loss.py turns it into a prediction.

    The network standardises its own input with the mean and standard
    deviation of the training pixels, stored in the checkpoint, so that
    prediction cannot forget to do it.
    """

    def __init__(
        self,
        widths=(8, 16, 32, 64),
        stem_stride: int = 4,
        stem_kernel: int = 7,
        dropout: float = 0.0,
        prior: float = 0.5,
        convs_per_stage: int = 1,
    ):
        super().__init__()
        layers = [conv_block(1, widths[0], stride=stem_stride, kernel=stem_kernel)]
        for c_in, c_out in zip(widths[:-1], widths[1:], strict=True):
            layers.append(conv_block(c_in, c_out))
            for _ in range(convs_per_stage - 1):
                layers.append(conv_block(c_out, c_out))
            layers.append(nn.MaxPool2d(2))
        self.features = nn.Sequential(*layers)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(2 * widths[-1], 1)
        self.register_buffer("in_mean", torch.tensor(0.5))
        self.register_buffer("in_std", torch.tensor(0.25))

        # He initialisation for the ReLU stack (lecture 4); the head starts
        # with tiny weights and its bias at logit(prior), so that step 0
        # predicts the training mean instead of 0.5.
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
        p = min(max(float(prior), 1e-3), 1 - 1e-3)
        nn.init.normal_(self.head.weight, std=1e-3)
        nn.init.constant_(self.head.bias, math.log(p / (1 - p)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = self.features((x - self.in_mean) / self.in_std)
        f = torch.cat([f.mean((2, 3)), f.amax((2, 3))], dim=1)
        return self.head(self.drop(f)).squeeze(1)


class ResNetBackbone(nn.Module):
    """A torchvision ResNet-18 as the feature extractor, with SmallCNN's contract kept.

    The three things the rest of the pipeline relies on are preserved, so
    nothing else (loss.py, train.py, predict.py, the checkpoint) changes:
      * the input is standardised inside the model with the training pixel
        statistics in `in_mean`/`in_std`, exactly as SmallCNN does;
      * the one-channel page is repeated to three channels for the pretrained
        stem (which expects RGB), so the standardisation still applies once;
      * the convolutional features are pooled by mean and maximum, concatenated,
        and read by a single-logit head whose bias starts at logit(prior).

    `pretrained` loads ImageNet weights, which is only wanted when a run starts
    from scratch: when a checkpoint is rebuilt the trained weights come from the
    state_dict, so load_checkpoint builds with pretrained=False and never
    re-downloads. The forward pass returns a logit; src/loss.py makes it a
    prediction.
    """

    def __init__(
        self,
        arch: str = "resnet18",
        dropout: float = 0.0,
        prior: float = 0.5,
        pretrained: bool = False,
    ):
        super().__init__()
        import torchvision.models as tv

        # (constructor, ImageNet weights, channels out of layer4) per arch.
        table = {
            "resnet18": (tv.resnet18, tv.ResNet18_Weights.IMAGENET1K_V1, 512),
            "resnet34": (tv.resnet34, tv.ResNet34_Weights.IMAGENET1K_V1, 512),
            "resnet50": (tv.resnet50, tv.ResNet50_Weights.IMAGENET1K_V1, 2048),
        }
        if arch not in table:
            raise ValueError(f"unknown resnet arch: {arch!r}")
        ctor, w, feat = table[arch]
        net = ctor(weights=w if pretrained else None)
        # Everything up to (not including) the global pool and the classifier:
        # conv1 ... layer4.
        self.features = nn.Sequential(
            net.conv1,
            net.bn1,
            net.relu,
            net.maxpool,
            net.layer1,
            net.layer2,
            net.layer3,
            net.layer4,
        )
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(2 * feat, 1)
        self.register_buffer("in_mean", torch.tensor(0.5))
        self.register_buffer("in_std", torch.tensor(0.25))

        p = min(max(float(prior), 1e-3), 1 - 1e-3)
        nn.init.normal_(self.head.weight, std=1e-3)
        nn.init.constant_(self.head.bias, math.log(p / (1 - p)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = (x - self.in_mean) / self.in_std
        x = x.expand(-1, 3, -1, -1)  # one grey channel -> three, the stem expects RGB
        f = self.features(x)
        f = torch.cat([f.mean((2, 3)), f.amax((2, 3))], dim=1)
        return self.head(self.drop(f)).squeeze(1)


class PretrainedBackbone(nn.Module):
    """A torchvision model whose `.features` is the extractor, with SmallCNN's contract kept.

    EfficientNet and ConvNeXt both expose their convolutional stack as
    `net.features` and their width as the channels that stack outputs. The same
    three guarantees as ResNetBackbone hold (self-standardised input, grey
    repeated to three channels, mean+max pool into a single-logit head), so
    nothing else in the pipeline changes. `pretrained` loads ImageNet weights at
    train time only; load_checkpoint rebuilds with pretrained=False.
    """

    def __init__(
        self,
        arch: str = "efficientnet_b0",
        dropout: float = 0.0,
        prior: float = 0.5,
        pretrained: bool = False,
    ):
        super().__init__()
        import torchvision.models as tv

        # (constructor, ImageNet weights, channels out of .features) per arch.
        table = {
            "efficientnet_b0": (
                tv.efficientnet_b0,
                tv.EfficientNet_B0_Weights.IMAGENET1K_V1,
                1280,
            ),
            "efficientnet_b1": (
                tv.efficientnet_b1,
                tv.EfficientNet_B1_Weights.IMAGENET1K_V1,
                1280,
            ),
            "convnext_tiny": (
                tv.convnext_tiny,
                tv.ConvNeXt_Tiny_Weights.IMAGENET1K_V1,
                768,
            ),
            "convnext_small": (
                tv.convnext_small,
                tv.ConvNeXt_Small_Weights.IMAGENET1K_V1,
                768,
            ),
            "convnext_base": (
                tv.convnext_base,
                tv.ConvNeXt_Base_Weights.IMAGENET1K_V1,
                1024,
            ),
        }
        if arch not in table:
            raise ValueError(f"unknown pretrained arch: {arch!r}")
        ctor, w, feat = table[arch]
        net = ctor(weights=w if pretrained else None)
        self.features = net.features  # the convolutional stack, no classifier
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(2 * feat, 1)
        self.register_buffer("in_mean", torch.tensor(0.5))
        self.register_buffer("in_std", torch.tensor(0.25))

        p = min(max(float(prior), 1e-3), 1 - 1e-3)
        nn.init.normal_(self.head.weight, std=1e-3)
        nn.init.constant_(self.head.bias, math.log(p / (1 - p)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = (x - self.in_mean) / self.in_std
        x = x.expand(-1, 3, -1, -1)  # one grey channel -> three, the stem expects RGB
        f = self.features(x)
        f = torch.cat([f.mean((2, 3)), f.amax((2, 3))], dim=1)
        return self.head(self.drop(f)).squeeze(1)


def build_model(cfg: dict, prior: float = 0.5, pretrained: bool = True) -> nn.Module:
    m = cfg["model"]
    # `arch` defaults to "smallcnn", so configs and checkpoints written before
    # this key existed (the reference included) rebuild unchanged. `pretrained`
    # is True for a fresh training run and False when load_checkpoint rebuilds.
    arch = m.get("arch", "smallcnn")
    if arch == "smallcnn":
        return SmallCNN(
            m["widths"],
            m["stem_stride"],
            m["stem_kernel"],
            m["dropout"],
            prior,
            m.get("convs_per_stage", 1),
        )
    if arch in ("resnet18", "resnet34", "resnet50"):
        return ResNetBackbone(arch, m.get("dropout", 0.0), prior, pretrained=pretrained)
    if arch in (
        "efficientnet_b0",
        "efficientnet_b1",
        "convnext_tiny",
        "convnext_small",
        "convnext_base",
    ):
        return PretrainedBackbone(
            arch, m.get("dropout", 0.0), prior, pretrained=pretrained
        )
    raise ValueError(f"unknown model.arch: {arch!r}")


def load_checkpoint(path: str | Path) -> tuple[nn.Module, dict]:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    # Rebuild the architecture only; the weights come from the state_dict, so a
    # pretrained backbone must not re-download ImageNet weights here.
    model = build_model(cfg, pretrained=False)
    model.load_state_dict(ck["state_dict"])
    return model, cfg
