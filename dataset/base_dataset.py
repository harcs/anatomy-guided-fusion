import torch
from torch.utils.data import Dataset
import os
import re
import csv

# This is the regex for identifying images that follow the CK+/healthy dataset images. This is only used in
# is_ck_plus_healthy()
_CK_PLUS_HEALTHY_STEM = re.compile(r"^S\d{3}(?:_|$)")

class BasePalsyDataset(Dataset):
    """
    Each instance of BasePalsyDataset represents a single split for a selected fold.
    For example, for Fold 2, the train split contains images from all folds except Fold 2
    But the test split contains images from Fold 2 only
    """
    def __init__(self, img_dir, gt_dir, split_source, split_name=None, fold_idx=None):
        # Init the raw image dirs and the GT label dirs
        self.img_dir = img_dir
        self.gt_dir = gt_dir
        self.image_metadata = self._load_image_metadata(split_source, split_name=split_name, fold_idx=fold_idx)

    def is_ck_plus_healthy(self, img_stem):
        """Our dataset contains both palsy and healthy images. In our experiments, the healthy images all come from
        the CK+ dataset, where all images follow the naming convention SXXX_XXX.png where the first 3 Xs
        are a number. Hence, we identify healthy images by the CK+ dataset naming convention"""
        return _CK_PLUS_HEALTHY_STEM.match(img_stem) is not None

    def _load_image_metadata(self, csv_path, split_name=None, fold_idx=None):
        # ===
        # Validate CSV split spec. Only accept train/test splits. Also, the fold index must always be specified
        # ===
        if split_name not in {"train", "test"}:
            raise ValueError("CSV split loading requires split_name to be 'train' or 'test'.")
        if fold_idx is None:
            raise ValueError("CSV split loading requires fold_idx.")

        # ===
        # We store the metadata for each image in the specified image list
        # ===
        images = []
        with open(csv_path, newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                row_fold = int(row["fold"])
                # For Testing, inlude images belonging to the current Fold Idx
                # For Training, include the images belonging to all other folds
                in_split = row_fold == fold_idx if split_name == "test" else row_fold != fold_idx
                if not in_split:
                    continue

                # The base image name stored in the GT CSVs.
                stem = os.path.splitext(os.path.basename(row["image_name"]))[0]

                # Metadata for the current image row.
                images.append(
                    {
                        "id": len(images),
                        "file_name": stem + ".png",
                        "patient_id": row["subject"],
                        "fold": row_fold,
                    }
                )
        return images

    def _load_gt(self, img_stem):
        # Given an image basename, fetch the corresponding .pt GT label for the image
        gt_path = os.path.join(self.gt_dir, img_stem + ".pt")

        # ===
        # If the image is a healthy image, we just return an empty GT label
        # ===
        if self.is_ck_plus_healthy(img_stem):
            gt_label = torch.zeros(5, dtype=torch.float32)
            return gt_label

        # ===
        # For Palsy images, there MUST be a corresponding symptom label.
        # ===
        if not os.path.isfile(gt_path):
            raise FileNotFoundError(f"Missing GT label for palsy image '{img_stem}': {gt_path}")

        # Load the raw GT
        gt_label = torch.load(gt_path, map_location="cpu")
        gt_label = gt_label.float().reshape(-1)

        # Validate
        if gt_label.numel() != 5:
            raise ValueError(f"Expected a 5-dimensional binary label at '{gt_path}', but found shape {tuple(gt_label.shape)}.")
        if not torch.all((gt_label == 0) | (gt_label == 1)):
            raise ValueError(f"Expected only binary values (0 or 1) at '{gt_path}', but found {gt_label.tolist()}.")

        return gt_label

    def __len__(self):
        return len(self.image_metadata)
