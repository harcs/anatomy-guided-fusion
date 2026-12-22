from utils.checkpoint_utils import save_fold_weights, load_fold_weights
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from pathlib import Path
import os

from utils.reproducibility_utils import seed_everything, make_loader_generator, reproduce_rng_state
from dataset.full_dataset import PalsyLandmarkDataset
import config
from utils import csv_utils, img_trsm

# Basic expt utils
from utils.dataset_split_utils import split_train_validation_by_subject
from utils.plot_utils import save_validation_plot
from utils.model_setup_utils import build_anatomy_guided_model, build_optimizer

# Import training, validation, and test utils
from utils.train_utils import train_landmark
from utils.val_utils_anatomy_guided import evaluate_anatomy_guided_val_metrics, test_anatomy_guided

# Make PyTorch GPU computations deterministic
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

def main():
    if config.NUM_VAL_PALSY_SUBJECTS <= 0 or config.NUM_VAL_HEALTHY_SUBJECTS <= 0:
        raise ValueError("NUM_VAL_PALSY_SUBJECTS and NUM_VAL_HEALTHY_SUBJECTS must both be greater than zero.")

    # =====
    # Run setup and tracking
    # =====
    seed_everything(config.SEED)

    # ====
    # Image dimensions setup
    # ====
    image_size = config.IMAGE_SIZE
    train_transform = img_trsm.PadResizeGrayscaleToTensor(image_size, horizontal_flip_prob=0.5)
    test_transform = img_trsm.PadResizeGrayscaleToTensor(image_size)

    fold_results = []
    fold_concept_stream_weights = []
    all_prediction_rows = []

    for fold_idx in range(config.NUM_FOLDS):
        # We use PalsyLandmarkDataset as the model requires both the facial image and corresponding facial landmarks for ROI estimation
        # ===
        # Create the train and test sets. Then, to obtain the validation set, move the selected palsy and healthy subject samples from the train
        # to the validation set. All images belonging to the same subject are grouped together
        # ===
        train_ds = PalsyLandmarkDataset(config.IMG_DIR, config.GT_DIR, config.LANDMARK_DIR, config.SPLITS_CSV, train_transform, split_name="train", fold_idx=fold_idx, concept_indices=[0, 2, 3, 4])
        test_ds = PalsyLandmarkDataset(config.IMG_DIR, config.GT_DIR, config.LANDMARK_DIR, config.SPLITS_CSV, test_transform, split_name="test", fold_idx=fold_idx, concept_indices=[0, 2, 3, 4])

        val_ds = PalsyLandmarkDataset(config.IMG_DIR, config.GT_DIR, config.LANDMARK_DIR, config.SPLITS_CSV, test_transform, split_name="train", fold_idx=fold_idx, concept_indices=[0, 2, 3, 4])
        # After selecting the val subjects, we will update the train_ds/val_ds subject lists
        val_subjects = split_train_validation_by_subject(train_ds, val_ds, config.SEED, fold_idx, config.NUM_VAL_PALSY_SUBJECTS, config.NUM_VAL_HEALTHY_SUBJECTS)
        
        # We wil always use a validation set so it should be non-empty
        if not len(val_ds):
            raise ValueError(f"Fold {fold_idx} has an empty validation split.")

        print(f"Fold {fold_idx} | Validation subjects: {val_subjects} | Train images: {len(train_ds)} | Validation images: {len(val_ds)}")

        # ===
        # Create the dataloaders
        # ===
        train_loader = DataLoader(train_ds, batch_size=config.BATCH_SIZE, shuffle=True, generator=make_loader_generator(config.SEED, fold_idx, "train"))
        val_loader = DataLoader(val_ds, batch_size=config.BATCH_SIZE, shuffle=False, generator=make_loader_generator(config.SEED, fold_idx, "val"))
        test_loader = DataLoader(test_ds, batch_size=config.BATCH_SIZE, shuffle=False, generator=make_loader_generator(config.SEED, fold_idx, "test"))

        # ===
        # Build the model, loss function, and optimiser
        # ===
        model = build_anatomy_guided_model(config).to(config.device)
        
        criterion = nn.BCEWithLogitsLoss()
        optimizer = None
        
        if not config.INFERENCE_ONLY:
            initialisation_dir = Path("initialisation/standard_new_modules")
            reproduce_rng_state(initialisation_dir, fold_idx, train_loader, val_loader, test_loader, config.SEED, model=model, training_device=config.device)
            print(f"Restored fold {fold_idx} RNG state from {initialisation_dir}")
            optimizer = build_optimizer(model, config)

        # ===
        # We train. If we are in inference mode only, we just load the saved weights for this experimment
        # ===
        if config.INFERENCE_ONLY:
            load_fold_weights(model, config.WEIGHTS_DIR, config.MODEL, fold_idx, config.device)

        else:
            history = {
                "epoch": [], "train_loss": [], "eval_loss": [],
                "precision": [], "recall": [], "f1": [], "auroc": [], "auprc": [],
            }
            best_validation_loss = float("inf")
            best_validation_epoch = None
            best_validation_state = None

            # ===
            # We train for 20 epochs per train/test split
            # ===
            for epoch in range(config.EPOCHS):
                # ===
                # Train
                # ===
                train_loss = train_landmark(model, train_loader, criterion, optimizer, config.device, config.AUX_LOSS_WEIGHT)

                # ===
                # Save and log train/validation metrics
                # ===
                print(f"Fold {fold_idx} | Epoch {epoch + 1}/{config.EPOCHS} | Loss: {train_loss:.4f}")
                val_loss, val_precision, val_recall, val_f1, val_auroc, val_auprc, val_per_class_metrics = evaluate_anatomy_guided_val_metrics(model, val_loader, criterion, config.device, config.AUX_LOSS_WEIGHT, return_per_class=True)
                print(
                    f"Fold {fold_idx} | Epoch {epoch + 1}/{config.EPOCHS} | "
                    f"Validation Loss: {val_loss:.4f} | Precision: {val_precision:.4f} | "
                    f"Recall: {val_recall:.4f} | F1: {val_f1:.4f} | "
                    f"AUROC: {val_auroc:.4f} | AUPRC: {val_auprc:.4f}"
                )

                history["epoch"].append(epoch + 1)
                history["train_loss"].append(train_loss)
                history["eval_loss"].append(val_loss)
                history["precision"].append(val_precision)
                history["recall"].append(val_recall)
                history["f1"].append(val_f1)
                history["auroc"].append(val_auroc)
                history["auprc"].append(val_auprc)

                # ===
                # Update if this checkpoint has the lowest validation loss
                # ===
                if val_loss < best_validation_loss:
                    best_validation_loss = val_loss
                    best_validation_epoch = epoch + 1
                    best_validation_state = {
                        name: value.detach().cpu().clone() for name, value in model.state_dict().items()
                    }

                csv_utils.append_loss_log(config.LOSS_LOG_CSV, [config.RUN_TIMESTAMP, config.MODEL, image_size, fold_idx, epoch + 1, f"{train_loss:.6f}", f"{val_loss:.6f}", f"{val_auroc:.6f}", f"{val_auprc:.6f}"], class_names=config.CLASS_NAMES, per_class_metrics=val_per_class_metrics, macro_metrics={"f1": val_f1, "precision": val_precision, "recall": val_recall})

            save_validation_plot(history, fold_idx, "Validation", output_dir=config.VALIDATION_PLOT_DIR, model_name=config.MODEL)

            if best_validation_state is None:
                raise RuntimeError(f"Fold {fold_idx} did not produce a valid validation checkpoint.")
            
            model.load_state_dict(best_validation_state)
            print(f"Fold {fold_idx} | Restored epoch {best_validation_epoch} with best validation loss {best_validation_loss:.4f}")

            if config.SAVE_FOLD_WEIGHTS:
                save_fold_weights(model, config.WEIGHTS_DIR, config.MODEL, fold_idx)

        # ===
        # Compute metrics per-fold and save, then print
        # ===
        (precision, recall, f1, per_class_metrics, avg_concept_stream_weights, stream_names, prediction_rows) = test_anatomy_guided(model, test_loader, config.CLASS_NAMES, config.device, config.RUN_TIMESTAMP, config.MODEL, image_size, fold_idx)
        defined_aurocs = [metrics["auroc"] for metrics in per_class_metrics if "auroc" in metrics and metrics["auroc"] == metrics["auroc"]]
        test_auroc = (sum(defined_aurocs) / len(defined_aurocs) if defined_aurocs else float("nan"))
        defined_auprcs = [metrics["auprc"] for metrics in per_class_metrics if "auprc" in metrics and metrics["auprc"] == metrics["auprc"]]
        test_auprc = (sum(defined_auprcs) / len(defined_auprcs) if defined_auprcs else float("nan"))
        fold_results.append(
            {
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "auroc": test_auroc,
                "auprc": test_auprc,
                "per_class_metrics": per_class_metrics,
            }
        )
        all_prediction_rows.extend(prediction_rows)

        print(f"Fold {fold_idx} | Precision: {precision:.4f} | Recall: {recall:.4f} | F1: {f1:.4f} | AUROC: {test_auroc:.4f} | AUPRC: {test_auprc:.4f}")
        for class_name, metrics in zip(config.CLASS_NAMES, per_class_metrics):
            print(
                f"Fold {fold_idx} | {class_name} | "
                f"Precision: {metrics['precision']:.4f} | "
                f"Recall: {metrics['recall']:.4f} | "
                f"F1: {metrics['f1']:.4f} | "
                f"AUROC: {metrics.get('auroc', float('nan')):.4f} | "
                f"AUPRC: {metrics.get('auprc', float('nan')):.4f}"
            )
        if avg_concept_stream_weights is not None:
            fold_concept_stream_weights.append(avg_concept_stream_weights)

    csv_utils.write_prediction_details_csv(config.PREDICTIONS_CSV, config.CLASS_NAMES, stream_names, all_prediction_rows)
    csv_utils.write_results_csv(config.RESULTS_CSV, config.MODEL, image_size, fold_results, config.CLASS_NAMES, config.NUM_FOLDS)

if __name__ == "__main__":
    main()
