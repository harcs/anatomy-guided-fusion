import os
import torch
from PIL import Image
from .base_dataset import BasePalsyDataset

class PalsyLandmarkDataset(BasePalsyDataset):
    def __init__(self, img_dir, gt_dir, landmark_dir, split_source, transform, split_name=None, fold_idx=None, concept_indices=None):
        super().__init__(img_dir, gt_dir, split_source, split_name=split_name, fold_idx=fold_idx)
        self.landmark_dir = landmark_dir
        self.transform = transform
        self.concept_indices = concept_indices

    def __getitem__(self, idx):
        # Get the paths for the image, the GT, and the landmark tensor
        img_file_path = self.image_metadata[idx]["file_name"]
        img_stem = os.path.splitext(img_file_path)[0]
        img_path = os.path.join(self.img_dir, img_file_path)
        landmark_path = os.path.join(self.landmark_dir, img_stem + ".pt")

        img = Image.open(img_path)

        # This will fail if the landmark does not exist
        landmarks = torch.load(landmark_path).float()

        # Transform the image and scale the landmarks accordingly
        transformed = self.transform(img, landmarks)
        img, landmarks = transformed
        gt_label = self._load_gt(img_stem)

        # We only use the 4 identified symptoms
        if self.concept_indices is not None:
            gt_label = gt_label[self.concept_indices]

        return img, landmarks, gt_label
