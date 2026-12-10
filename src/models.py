"""Model definitions.

scratch          VGG-style CNN with batch norm, trained from random initialization.
resnet50         ImageNet-pretrained ResNet-50 (He et al., 2016), new 20-way head.
efficientnet_b0  ImageNet-pretrained EfficientNet-B0 (Tan & Le, 2019), new head.
resnet18         Smaller pretrained alternative if GPU time is tight.
"""
import torch
import torch.nn as nn
from torchvision import models as tvm


def conv_block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class ScratchCNN(nn.Module):
    """Five conv blocks (two 3x3 convs + BN + ReLU each, then 2x2 max-pool),
    channels 32-64-128-256-512, global average pooling, dropout, linear head.
    224x224 input -> 7x7x512 feature map -> 512-d vector -> 20 logits.
    """

    def __init__(self, num_classes=20, widths=(32, 64, 128, 256, 512), dropout=0.4):
        super().__init__()
        layers, cin = [], 3
        for w in widths:
            layers.append(conv_block(cin, w))
            cin = w
        self.backbone = nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(cin, num_classes))
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.head(self.backbone(x))


class TransferNet(nn.Module):
    """Pretrained backbone (classifier removed) + new dropout/linear head."""

    def __init__(self, arch, num_classes=20, pretrained=True, dropout=0.3):
        super().__init__()
        if arch == "resnet50":
            net = tvm.resnet50(weights=tvm.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)
            dim, net.fc = net.fc.in_features, nn.Identity()
        elif arch == "resnet18":
            net = tvm.resnet18(weights=tvm.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
            dim, net.fc = net.fc.in_features, nn.Identity()
        elif arch == "efficientnet_b0":
            net = tvm.efficientnet_b0(weights=tvm.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None)
            dim, net.classifier = net.classifier[1].in_features, nn.Identity()
        else:
            raise ValueError(arch)
        self.backbone = net
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(dim, num_classes))

    def forward(self, x):
        return self.head(self.backbone(x))


TRANSFER_ARCHS = ("resnet50", "resnet18", "efficientnet_b0")
ALL_MODELS = ("scratch",) + TRANSFER_ARCHS


def build_model(name, num_classes=20, pretrained=True):
    if name == "scratch":
        return ScratchCNN(num_classes)
    return TransferNet(name, num_classes, pretrained=pretrained)


def count_params(model, trainable_only=False):
    return sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable_only)


def set_backbone_trainable(model, trainable: bool):
    for p in model.backbone.parameters():
        p.requires_grad = trainable


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
