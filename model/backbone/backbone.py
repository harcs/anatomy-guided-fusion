import torch
import torch.nn as nn
from torchvision.models import (ResNet50_Weights, Swin_B_Weights, Swin_S_Weights, Swin_T_Weights, resnet50, swin_b, swin_s, swin_t)

import config
from .medimageinsights_backbone import MedImageInsightsSpatialBackbone

def build_backbone(backbone_name, pretrained, *, medimageinsights_options=None):
    """Build a grayscale backbone, using explicit MedImageInsights options if supplied."""
    if backbone_name == "medimageinsights":
        if not pretrained:
            raise ValueError("MedImageInsights is only supported with its released pretrained checkpoint.")
        if medimageinsights_options is None:
            medimageinsights_options = {
                "source_dir": config.MEDIMAGEINSIGHTS_SOURCE_DIR,
                "checkpoint": config.MEDIMAGEINSIGHTS_CHECKPOINT,
                "input_size": config.MEDIMAGEINSIGHTS_INPUT_SIZE,
            }
        backbone = MedImageInsightsSpatialBackbone(**medimageinsights_options)
        print(backbone.out_channels)
        return backbone, backbone.out_channels

    if backbone_name == "resnet50":
        weights = ResNet50_Weights.DEFAULT if pretrained else None
        backbone = resnet50(weights=weights)
        original_conv = backbone.conv1
        backbone.conv1 = nn.Conv2d(1, original_conv.out_channels, kernel_size=original_conv.kernel_size, stride=original_conv.stride, padding=original_conv.padding, bias=False)
        with torch.no_grad():
            backbone.conv1.weight.copy_(original_conv.weight.mean(dim=1, keepdim=True))
        return backbone, backbone.fc.in_features

    if backbone_name == "swin_t":
        weights = Swin_T_Weights.DEFAULT if pretrained else None
        backbone = swin_t(weights=weights)
    elif backbone_name == "swin_s":
        weights = Swin_S_Weights.DEFAULT if pretrained else None
        backbone = swin_s(weights=weights)
    elif backbone_name == "swin_b":
        weights = Swin_B_Weights.DEFAULT if pretrained else None
        backbone = swin_b(weights=weights)
    else:
        raise ValueError(f"Unsupported backbone: {backbone_name}")

    original_proj = backbone.features[0][0]
    backbone.features[0][0] = nn.Conv2d(1, original_proj.out_channels, kernel_size=original_proj.kernel_size, stride=original_proj.stride, padding=original_proj.padding, bias=original_proj.bias is not None)
    with torch.no_grad():
        backbone.features[0][0].weight.copy_(original_proj.weight.mean(dim=1, keepdim=True))
        if original_proj.bias is not None:
            backbone.features[0][0].bias.copy_(original_proj.bias)
    print(backbone.head.in_features)
    return backbone, backbone.head.in_features


def extract_feature_map(backbone, backbone_name, x):
    """Return spatial features before global pooling and image classification."""
    if backbone_name in {"apvit", "medimageinsights"}:
        return backbone(x)

    if backbone_name == "resnet50":
        x = backbone.conv1(x)
        x = backbone.bn1(x)
        x = backbone.relu(x)
        x = backbone.maxpool(x)
        x = backbone.layer1(x)
        x = backbone.layer2(x)
        x = backbone.layer3(x)
        x = backbone.layer4(x)
        return x

    x = backbone.features(x)
    x = backbone.norm(x)
    return x.permute(0, 3, 1, 2).contiguous()
