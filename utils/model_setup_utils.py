import torch
import torch.nn as nn
from torchvision.models import Swin_B_Weights, swin_b
from model.standard_model.palsy_model import PalsyModel
from model.component_ablation_models.no_asym_model.palsy_model import PalsyModelNoAsymmetryCrossAttn
from model.component_ablation_models.no_local_guided_model.palsy_model import PalsyModelNoCrossAttn
from model.component_ablation_models.no_concept_vector_model.palsy_model import PalsyModelDirectConcatLogits

def build_mlp_head(in_features, num_classes):
    return nn.Sequential(
        nn.Linear(in_features, 256),
        nn.LayerNorm(256),
        nn.ReLU(inplace=True),
        nn.Dropout(p=0.2),
        nn.Linear(256, 64),
        nn.LayerNorm(64),
        nn.ReLU(inplace=True),
        nn.Dropout(p=0.2),
        nn.Linear(64, 32),
        nn.LayerNorm(32),
        nn.ReLU(inplace=True),
        nn.Dropout(p=0.1),
        nn.Linear(32, num_classes),
    )

def build_swin(model_name, num_classes, pretrained=True, freeze_backbone=True):
    _require_swin_b(model_name)
    weights = Swin_B_Weights.DEFAULT if pretrained else None
    model = swin_b(weights=weights)

    for param in model.parameters():
        param.requires_grad = not freeze_backbone

    original_proj = model.features[0][0]
    model.features[0][0] = nn.Conv2d(1, original_proj.out_channels, kernel_size=original_proj.kernel_size,
        stride=original_proj.stride, padding=original_proj.padding, bias=original_proj.bias is not None,
    )

    with torch.no_grad():
        model.features[0][0].weight.copy_(original_proj.weight.mean(dim=1, keepdim=True))
        if original_proj.bias is not None:
            model.features[0][0].bias.copy_(original_proj.bias)

    model.head = build_mlp_head(model.head.in_features, num_classes)

    for param in model.features[0][0].parameters():
        param.requires_grad = not freeze_backbone
    for param in model.head.parameters():
        param.requires_grad = True

    return model

def _require_swin_b(model_name):
    if model_name != "swin_b":
        raise ValueError(f"Only swin_b is supported, got {model_name!r}.")


# ============
# MODEL FACTORY FUNCTIONS FOR BUILDING MODEL
# ============
def build_model(model_name, num_classes, pretrained=True, freeze_backbone=True):
    return build_swin(model_name, num_classes, pretrained, freeze_backbone)

# ===
# Standard Anatomy-guided Model
# ===
def build_anatomy_guided_model(config):
    _require_swin_b(config.MODEL)
    return PalsyModel(
        backbone_name=config.MODEL,
        num_classes=len(config.CLASS_NAMES),

        freeze_backbone=config.FREEZE_BACKBONE,
    )

# ===
# Single-Stream Model
# ===
def build_single_stream_model(config, stream):
    """Construct the eye-only or mouth-only model from experiment settings."""
    from model.single_stream_model.palsy_model import PalsyModel

    _require_swin_b(config.MODEL)
    if stream not in {"eye", "mouth"}:
        raise ValueError("stream must be either eye or mouth.")

    return PalsyModel(backbone_name=config.MODEL, num_classes=len(config.CLASS_NAMES), freeze_backbone=config.FREEZE_BACKBONE, stream=stream)

# ===
# Component Ablation Models
# ===

# No bilateral asymmetry
def build_no_bilateral_asymmetry_model(config):
    _require_swin_b(config.MODEL)

    return PalsyModelNoAsymmetryCrossAttn(
        backbone_name=config.MODEL,
        num_classes=len(config.CLASS_NAMES),
        pretrained=True,
        attn_dim=256,
        num_heads=4,
        eye_roi_size=(8, 8),
        mouth_roi_size=(8, 8),
        face_grid_size=(4, 4),
        roi_box_scale=0.2,
        freeze_backbone=config.FREEZE_BACKBONE,
    )

# No local region-guided attn
def build_no_cross_attn_model(config):
    _require_swin_b(config.MODEL)

    return PalsyModelNoCrossAttn(
        backbone_name=config.MODEL,
        num_classes=len(config.CLASS_NAMES),
        pretrained=True,
        eye_roi_size=(8, 8),
        mouth_roi_size=(8, 8),
        face_grid_size=(4, 4),
        roi_box_scale=0.2,
        freeze_backbone=config.FREEZE_BACKBONE,
    )

# No concept vector modelling
def build_direct_concat_model(config):
    _require_swin_b(config.MODEL)
    
    return PalsyModelDirectConcatLogits(
        backbone_name=config.MODEL,
        num_classes=len(config.CLASS_NAMES),
        pretrained=True,

        num_heads=1,
        freeze_backbone=config.FREEZE_BACKBONE,
    )


def build_optimizer(model, config):
    """Build Adam over trainable parameters in their existing order."""
    _require_swin_b(config.MODEL)
    return torch.optim.Adam(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=config.LR,
    )
