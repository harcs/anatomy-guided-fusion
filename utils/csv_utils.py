from datetime import datetime
import csv
import os
from pathlib import Path

import numpy as np

METRICS = ("f1", "precision", "recall", "auroc", "auprc")
METRIC_LABELS = ("F1", "Precision", "Recall", "AUROC", "AUPRC")


def _mean_std(values):
    """Population standard deviation over folds with a defined metric."""
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return float("nan"), float("nan"), 0
    return float(values.mean()), float(values.std(ddof=0)), len(values)


def build_results_headers(CLASS_NAMES, NUM_FOLDS):
    top_header = ["Run Timestamp", "Model", "Image Size"]
    top_header.extend(f"Ave {name}" for name in METRIC_LABELS)
    top_header.extend(f"Std Dev {name}" for name in METRIC_LABELS)
    for class_name in CLASS_NAMES:
        top_header.extend(f"{class_name} Ave {name}" for name in METRIC_LABELS)
        top_header.extend(f"{class_name} Std Dev {name}" for name in METRIC_LABELS)
    sub_header = [""] * len(top_header)
    for fold_idx in range(NUM_FOLDS):
        width = len(METRICS) * (1 + len(CLASS_NAMES))
        top_header.extend([f"Fold {fold_idx + 1}"] + [""] * (width - 1))
        sub_header.extend(f"Macro {name}" for name in METRIC_LABELS)
        for class_name in CLASS_NAMES:
            sub_header.extend(f"{class_name} {name}" for name in METRIC_LABELS)
    return top_header, sub_header


def build_results_row(run_timestamp, model_name, image_size, fold_results):
    row = [run_timestamp, model_name, image_size]
    groups = [fold_results]
    groups.extend(
        [fold["per_class_metrics"][i] for fold in fold_results]
        for i in range(len(fold_results[0]["per_class_metrics"]))
    )
    for group in groups:
        summaries = [_mean_std([item.get(metric, float("nan")) for item in group]) for metric in METRICS]
        row.extend(f"{mean:.4f}" for mean, std, count in summaries)
        row.extend(f"{std:.4f}" for mean, std, count in summaries)
    for fold in fold_results:
        for group in [fold, *fold["per_class_metrics"]]:
            row.extend(f"{group.get(metric, float('nan')):.4f}" for metric in METRICS)
    return row


def _check_csv_headers(path, headers):
    """Prevent appending a new row layout under an older CSV header."""
    if os.path.exists(path) and os.path.getsize(path):
        with open(path, newline="") as handle:
            reader = csv.reader(handle)
            existing = [next(reader, []) for _ in headers]
        if existing != headers:
            raise ValueError(f"CSV schema differs at {path}; use a new output file or run directory.")
        return True
    return False


def write_results_csv(results_csv_path, model_name, image_size, fold_results, CLASS_NAMES, NUM_FOLDS):
    if not fold_results or len(fold_results) != NUM_FOLDS:
        raise ValueError("Expected one result for each configured fold.")
    if any(len(fold["per_class_metrics"]) != len(CLASS_NAMES) for fold in fold_results):
        raise ValueError("Per-symptom metrics do not match CLASS_NAMES.")
    headers = build_results_headers(CLASS_NAMES, NUM_FOLDS)
    file_exists = _check_csv_headers(results_csv_path, list(headers))
    run_timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    row = build_results_row(run_timestamp, model_name, image_size, fold_results)
    with open(results_csv_path, "a", newline="") as handle:
        writer = csv.writer(handle)
        if not file_exists:
            writer.writerows(headers)
        writer.writerow(row)

    # A compact companion CSV records means, population SDs, and valid fold counts.
    summary_path = Path(results_csv_path).with_name(Path(results_csv_path).stem + "_summary.csv")
    summary_header = ["run_timestamp", "model", "image_size", "scope", "metric", "mean", "std", "mean_pm_std", "valid_folds", "total_folds"]
    summary_exists = _check_csv_headers(summary_path, [summary_header])
    groups = [("Macro", fold_results)] + [
        (name, [fold["per_class_metrics"][i] for fold in fold_results])
        for i, name in enumerate(CLASS_NAMES)
    ]
    with summary_path.open("a", newline="") as handle:
        writer = csv.writer(handle)
        if not summary_exists:
            writer.writerow(summary_header)
        for scope, group in groups:
            printed = []
            for metric, label in zip(METRICS, METRIC_LABELS):
                mean, std, count = _mean_std([item.get(metric, float("nan")) for item in group])
                formatted = f"{mean:.4f} ± {std:.4f}"
                writer.writerow([run_timestamp, model_name, image_size, scope, metric, mean, std, formatted, count, len(fold_results)])
                printed.append(f"{label}: {formatted} (n={count})")
            print(f"Across folds | {scope} | " + " | ".join(printed))
    print(f"Saved fold results to {results_csv_path}; mean/std summary to {summary_path}")


def concept_name_to_key(class_name):
    return class_name.lower().replace(" ", "_").replace("-", "_").replace("'", "")

def build_prediction_csv_fieldnames(class_names, stream_names):
    fieldnames = ["run_timestamp", "model", "image_size", "fold", "image_name", "patient_id", "gt_concept_labels", "pred_concept_labels"]

    for class_name in class_names:
        concept_key = concept_name_to_key(class_name)
        fieldnames.extend([f"gt_{concept_key}", f"pred_{concept_key}", f"prob_{concept_key}"])
        for stream_name in stream_names:
            stream_key = stream_name.lower().replace(" ", "_")
            fieldnames.append(f"{concept_key}_{stream_key}_weight")

    return fieldnames

def write_prediction_details_csv(predictions_csv_path, class_names, stream_names, rows):
    fieldnames = build_prediction_csv_fieldnames(class_names, stream_names)
    with open(predictions_csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved per-image predictions to {predictions_csv_path}")

def append_loss_log(loss_log_csv_path, row, *, class_names=(), per_class_metrics=None, macro_metrics=None):
    header = ["run_timestamp", "model", "image_size", "fold", "epoch", "train_loss", "val_loss"]
    if len(row) == 9:
        header.extend(["val_auroc", "val_auprc"])
    elif len(row) != 7:
        raise ValueError("Expected 7 or 9 base loss-log values.")
    row = list(row)
    if macro_metrics is not None:
        for metric in ("f1", "precision", "recall"):
            header.append(f"val_macro_{metric}")
            row.append(macro_metrics[metric])
    if per_class_metrics is not None:
        if len(class_names) != len(per_class_metrics):
            raise ValueError("Validation metrics do not match class names.")
        for name, values in zip(class_names, per_class_metrics):
            for metric in METRICS:
                header.append(f"val_{concept_name_to_key(name)}_{metric}")
                row.append(values.get(metric, float("nan")))
    file_exists = _check_csv_headers(loss_log_csv_path, [header])
    with open(loss_log_csv_path, "a", newline="") as handle:
        writer = csv.writer(handle)
        if not file_exists:
            writer.writerow(header)
        writer.writerow(row)
