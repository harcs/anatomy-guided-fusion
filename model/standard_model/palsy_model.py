import torch.nn as nn

from ..backbone.backbone import build_backbone, extract_feature_map
from .local_guided_attn import BaseLocalGuidedAttn
from .concept_vector_modelling import BaseConceptVectorModelling
from .bilateral_asymmetry_modelling import BilateralAsymmetryModelling

class PalsyModel(nn.Module):
    """
    Anatomy-guided Concept Routing Model

    Inputs:
    - x: image tensor of shape (B, 1, H, W)
    - landmarks: pixel-space MediaPipe landmarks of shape (B, N, 2)
    """

    def __init__(self, backbone_name="resnet50", num_classes=5, pretrained=True, attn_dim=256,
        num_heads=1, eye_roi_size=(8, 8), mouth_roi_size=(8, 8), forehead_roi_size=(8, 8), face_grid_size=(4, 4), eye_box_scale=0.2, freeze_backbone=False,
        medimageinsights_source_dir=None, medimageinsights_checkpoint=None,
        medimageinsights_input_size=480):
        super().__init__()
        self.backbone_name = backbone_name
        self.num_classes = num_classes
        self.attn_dim = attn_dim
        self.eye_roi_size = eye_roi_size
        self.mouth_roi_size = mouth_roi_size
        self.forehead_roi_size = forehead_roi_size
        self.face_grid_size = face_grid_size
        self.eye_box_scale = eye_box_scale

        self.medimageinsights_source_dir = medimageinsights_source_dir
        self.medimageinsights_checkpoint = medimageinsights_checkpoint
        self.medimageinsights_input_size = medimageinsights_input_size
        self.backbone, backbone_dim = build_backbone(backbone_name=backbone_name, pretrained=pretrained)
        self.backbone_dim = backbone_dim

        # ===
        # Init the 3 main components
        # ===
        self.bilateral_asymmetry_modelling = BilateralAsymmetryModelling(eye_roi_size, mouth_roi_size, eye_box_scale)
        self.local_guided_attn_pipeline = BaseLocalGuidedAttn(backbone_dim, attn_dim, face_grid_size, num_heads)
        self.concept_vector_modelling = BaseConceptVectorModelling(num_classes)

        # ===
        # Freeze the backbone if specified
        # ===
        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False


    def forward(self, x, landmarks, return_aux=False, return_details=False):
        feature_map = extract_feature_map(self.backbone, self.backbone_name, x)
        landmarks = landmarks.to(feature_map.device)

        # ===
        # Normal mode
        # ===
        eye_stream, mouth_stream = self.bilateral_asymmetry_modelling(feature_map, landmarks, x.shape[-2:])
        enriched_regions = self.local_guided_attn_pipeline(feature_map, eye_stream, mouth_stream)
        logits, stream_aux_logits, concept_stream_weights = self.concept_vector_modelling(enriched_regions)

        if return_details:
            return logits, {
                "aux_logits": stream_aux_logits,
                "concept_stream_weights": concept_stream_weights,
            }
        return (logits, stream_aux_logits) if return_aux else logits
