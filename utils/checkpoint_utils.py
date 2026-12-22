"""Save and load model state dictionaries for individual folds."""
from pathlib import Path
import torch

def save_fold_weights(model, weights_dir, model_name, fold_idx, checkpoint_name="last_training"):
    weights_path = get_fold_weights_path(weights_dir, model_name, fold_idx, checkpoint_name)
    weights_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), weights_path)
    print(f"Saved fold {fold_idx} weights to {weights_path}")

def get_fold_weights_path(weights_dir, model_name, fold_idx, checkpoint_name="last_training"):
    return Path(weights_dir) / model_name / f"fold_{fold_idx}_{checkpoint_name}_weights.pth"

def load_fold_weights(model, weights_dir, model_name, fold_idx, device, checkpoint_name="last_training"):
    weights_path = get_fold_weights_path(weights_dir, model_name, fold_idx, checkpoint_name)
    if not weights_path.exists():
        raise FileNotFoundError(f"Missing fold {fold_idx} weights at {weights_path}")
    state_dict = torch.load(weights_path, map_location=device)
    model.load_state_dict(state_dict)
    print(f"Loaded fold {fold_idx} weights from {weights_path}")