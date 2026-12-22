"""Build bilateral eye/mouth vectors from landmark-guided ROIs."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import roi_align

from ..model_utils.build_rois import build_region_boxes

class BilateralAsymmetryModelling(nn.Module):
    """Pool left/right ROIs and form [L, R, |L-R|] vectors for each region."""

    def __init__(self, eye_roi_size=(8, 8), mouth_roi_size=(8, 8), eye_box_scale=0.2):
        super().__init__()
        self.eye_roi_size = eye_roi_size
        self.mouth_roi_size = mouth_roi_size
        self.eye_box_scale = eye_box_scale

    def _pool_region_pair(self, feature_map, left_boxes, right_boxes, output_size, spatial_scale):
        # ===
        # ROI-align the left and right feature maps so we can compute |L-R|
        # ===
        left_aligned = roi_align(feature_map, left_boxes, output_size=output_size, spatial_scale=spatial_scale, aligned=True)
        right_aligned = roi_align(feature_map, right_boxes, output_size=output_size, spatial_scale=spatial_scale, aligned=True)

        right_aligned = torch.flip(right_aligned, dims=[-1])
        left_vecs = F.adaptive_avg_pool2d(left_aligned, (1, 1)).flatten(1)
        right_vecs = F.adaptive_avg_pool2d(right_aligned, (1, 1)).flatten(1)
        diff_vec = torch.abs(left_vecs - right_vecs)
        return torch.cat([left_vecs, right_vecs, diff_vec], dim=1)

    def forward(self, feature_map, landmarks, image_size):
        # ===
        # First, map the ROI coords from the input image onto the smaller feature map
        # ===
        image_h, image_w = image_size
        feat_h, feat_w = feature_map.shape[-2:]
        spatial_scale = feat_w / float(image_w)
        spatial_scale_y = feat_h / float(image_h)
        if abs(spatial_scale - spatial_scale_y) > 1e-6:
            raise ValueError(f"Non-uniform feature scaling is not supported: {spatial_scale} vs {spatial_scale_y}")

        # ===
        # Now, obtain the eye/mouth boxes on the feature map
        # ===
        left_eye_boxes, right_eye_boxes = build_region_boxes(landmarks, image_h, image_w, region="eye", box_scale=self.eye_box_scale)
        left_mouth_boxes, right_mouth_boxes = build_region_boxes(landmarks, image_h, image_w, region="mouth", box_scale=self.eye_box_scale)

        # ===
        # Pool each region pair to get L;R;L-R for each of the eye
        # ===
        eye_stream = self._pool_region_pair(feature_map, left_eye_boxes, right_eye_boxes, self.eye_roi_size, spatial_scale)
        mouth_stream = self._pool_region_pair(feature_map, left_mouth_boxes, right_mouth_boxes, self.mouth_roi_size, spatial_scale)
        
        return eye_stream, mouth_stream