import torch

# These specify some bounding box landmark coordinates for computing the ROIs
# Link to landmark documentation: https://storage.googleapis.com/mediapipe-assets/documentation/mediapipe_face_landmark_fullsize.png
LEFT_EYE_IDXS = [33, 133, 158, 159, 160, 161, 7, 144, 145, 153, 163, 468]
RIGHT_EYE_IDXS = [263, 362, 384, 385, 386, 387, 373, 374, 380, 381, 390, 473]
LEFT_MOUTH_IDXS = [61, 39, 37, 0, 191, 81, 13, 178, 84, 17]
RIGHT_MOUTH_IDXS = [267, 269, 291, 0, 311, 415, 13, 402, 314, 17]

LEFT_EYE_COORDS = []

def build_region_boxes(landmarks, image_h, image_w, region, box_scale=0.2):
    """Build left/right ROI boxes using the selected region's landmarks."""
    region_indices = {
        "eye": (LEFT_EYE_IDXS, RIGHT_EYE_IDXS),
        "mouth": (LEFT_MOUTH_IDXS, RIGHT_MOUTH_IDXS),
    }
    if region not in region_indices:
        raise ValueError(f"Unknown ROI region: {region!r}. Expected 'eye' or 'mouth'.")
    left_idxs, right_idxs = region_indices[region]
    return (
        points_to_boxes(landmarks[:, left_idxs, :], image_h, image_w, box_scale),
        points_to_boxes(landmarks[:, right_idxs, :], image_h, image_w, box_scale),
    )

def points_to_boxes(points, image_h, image_w, box_scale):
    x_min = points[..., 0].min(dim=1).values
    y_min = points[..., 1].min(dim=1).values
    x_max = points[..., 0].max(dim=1).values
    y_max = points[..., 1].max(dim=1).values

    widths = (x_max - x_min).clamp(min=1.0)
    heights = (y_max - y_min).clamp(min=1.0)
    x_margin = widths * box_scale
    y_margin = heights * box_scale

    x1 = (x_min - x_margin).clamp(min=0.0, max=float(image_w))
    y1 = (y_min - y_margin).clamp(min=0.0, max=float(image_h))
    x2 = (x_max + x_margin).clamp(min=0.0, max=float(image_w))
    y2 = (y_max + y_margin).clamp(min=0.0, max=float(image_h))

    batch_idx = torch.arange(points.shape[0], device=points.device, dtype=points.dtype)
    return torch.stack([batch_idx, x1, y1, x2, y2], dim=1)

def setup_region_boxes(feature_map, landmarks, image_size, region, box_scale=0.2):
    image_h, image_w = image_size
    feat_h, feat_w = feature_map.shape[-2:]
    left_boxes, right_boxes = build_region_boxes(landmarks, image_h, image_w, region=region, box_scale=box_scale)
    spatial_scale_x = feat_w / float(image_w)
    spatial_scale_y = feat_h / float(image_h)
    if abs(spatial_scale_x - spatial_scale_y) > 1e-6:
        raise ValueError(
            f"Non-uniform feature scaling is not supported: "
            f"{spatial_scale_x} vs {spatial_scale_y}"
        )
    return spatial_scale_x, left_boxes, right_boxes


def build_single_box( landmarks, image_h, image_w, left_idx, top_idx, right_idx, bottom_idx):
    x1 = torch.floor(landmarks[:, left_idx, 0]).clamp(min=0.0, max=float(image_w - 1))
    y1 = torch.floor(landmarks[:, top_idx, 1]).clamp(min=0.0, max=float(image_h - 1))
    x2 = torch.ceil(landmarks[:, right_idx, 0]).clamp(min=0.0, max=float(image_w))
    y2 = torch.ceil(landmarks[:, bottom_idx, 1]).clamp(min=0.0, max=float(image_h))

    x2 = torch.maximum(x2, x1 + 1.0)
    y2 = torch.maximum(y2, y1 + 1.0)
    batch_idx = torch.arange(landmarks.shape[0], device=landmarks.device, dtype=landmarks.dtype)
    return torch.stack([batch_idx, x1, y1, x2, y2], dim=1)
