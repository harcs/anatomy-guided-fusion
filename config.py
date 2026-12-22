from datetime import datetime
import os
from pathlib import Path

import torch

# ======
# RNG
# ======
SEED = 42
INITIALISATION_DIR = Path("/home/nicoleoo/palsy4/initialisation/standard_new_modules")

# ======
# Directories for dataset loading
# ======
IMG_DIR = "/home/nicoleoo/palsy3/imgs_cropped"

# Directory containing one five-dimensional binary .pt label per image.
GT_DIR = "/home/nicoleoo/tmi/palsy_probes/gt_final_binary_labels_v2"
LANDMARK_DIR = "/home/nicoleoo/palsy3/imgs_cropped_landmarks"

# This stores the image/patient distribution across folds
SPLITS_CSV = "/home/nicoleoo/palsy3/all_fold_images_final_binary_labels_v2.csv"

# ======
# Model settings
# ======
IMAGE_SIZE = 512
INFERENCE_ONLY = False
MODEL = 'swin_b'
FREEZE_BACKBONE = True

# ======
# Training hyperparameters
# ======
BATCH_SIZE = 16
LR = 1e-4
EPOCHS = 20 #22
NUM_FOLDS = 5

# Number of validation subjects
NUM_VAL_PALSY_SUBJECTS = 3
NUM_VAL_HEALTHY_SUBJECTS = 3
AUX_LOSS_WEIGHT = 0.25
SAVE_FOLD_WEIGHTS = True

CLASS_NAMES = ["Bell's Phenomenon", "Ptosis", "Mouth Droop", "Nasolabial Fold Loss"]
device = "cuda:0" if torch.cuda.is_available() else "cpu"

# =====
# Output directories
# =====
RUN_TIMESTAMP = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
RUN_NAME = f"splitds_{SPLITS_CSV}_model_{MODEL}_eyestream_only_lr_{LR}_bs_{BATCH_SIZE}_nfolds{NUM_FOLDS}_freeze_backbone_{FREEZE_BACKBONE}_img_dir_{IMG_DIR}"
RUN_DIR = Path(os.environ["PALSY_EXPT_OUTPUT_DIR"]) if os.environ.get("PALSY_EXPT_OUTPUT_DIR") else Path(RUN_NAME) / RUN_TIMESTAMP
RUN_DIR.mkdir(parents=True, exist_ok=True)

RESULTS_CSV = RUN_DIR / "training_results_anatomy_guided.csv"
LOSS_LOG_CSV = RUN_DIR / "loss_log_anatomy_guided.csv"
PREDICTIONS_CSV = RUN_DIR / "training_results_anatomy_guided_predictions.csv"
WEIGHTS_DIR = RUN_DIR / "weights_anatomy_guided"
VALIDATION_PLOT_DIR = RUN_DIR / "main_anatomy_guided"
