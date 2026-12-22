import torch
from .losses import compute_composite_outputs
from .metrics import compute_classification_metrics

# =================
# HELPER FUNCTIONS
# =================
def concept_name_to_key(class_name):
    return class_name.lower().replace(" ", "_").replace("-", "_").replace("'", "")

def active_concept_labels(label_values, class_names):
    return "|".join(class_name for class_name, label_value in zip(class_names, label_values) if int(label_value) == 1)

# ============
# VALIDATION/TEST FUNCTIONS FOR THE ANATOMY-GUIDED MODEL
# ============
@torch.no_grad()
def evaluate_anatomy_guided_val_metrics(model, data_loader, criterion, device, aux_loss_weight, *, return_per_class=False):
    """
    Lightweight function for computing validation metrics. We don't need detailed sample output logging like for the test set
    """
    model.eval()
    total_loss = 0
    total_valid = 0
    targets, probabilities = [], []
    
    for images, landmarks, labels in data_loader:
        images, landmarks, labels = [x.to(device) for x in (images, landmarks, labels)]
        logits, loss = compute_composite_outputs(model, images, landmarks, labels, criterion, aux_loss_weight)
        total_loss += loss.item() * len(labels)
        total_valid += len(labels)
        targets.append(labels.cpu())
        probabilities.append(logits.sigmoid().cpu())

    targets = torch.cat(targets).numpy()
    probabilities = torch.cat(probabilities).numpy()
    precision, recall, f1, auroc, auprc, per_class = compute_classification_metrics(targets, probabilities)
    result = (total_loss / total_valid, precision, recall, f1, auroc, auprc)
    return (*result, per_class) if return_per_class else result

def test_anatomy_guided(model, test_loader, class_names, device, run_timestamp, model_name, image_size, fold_idx):
    """
    Full function with detailed logging for computing metrics on the test set
    """
    model.eval()

    # Track model GTs, preds, and build prediction_rows with prediction/gt result rows for per-sample logging/audit purposes
    # Ranking metrics use probabilities; thresholded predictions give precision/recall/F1.
    all_gts, all_preds, all_scores, prediction_rows = [], [], [], []

    # =======
    # We track the eye/mouth concept weights per-sample so that we can compute the eye/mouth routing weight
    # averages across the whole dataset
    # =======
    concept_weight_sum = None

    # We have only eye and mouth streams
    stream_names = ["Eye", "Mouth"]
    sample_offset = 0

    with torch.no_grad():
        for images, landmarks, labels in test_loader:
            batch_size = labels.shape[0]

            # batch_image_infos retrieves the patient ID and image ID so that we can store them per data row inside prediction_rows for logging/auditing
            batch_image_infos = test_loader.dataset.image_metadata[sample_offset:sample_offset+batch_size]
            sample_offset += batch_size

            images, landmarks, labels = images.to(device), landmarks.to(device), labels.to(device)

            # ======
            # Get and store model predictions and GTs
            # ======
            logits, details = model(images, landmarks, return_details=True)
            scores = torch.sigmoid(logits)
            preds = (scores >= 0.5).int()
            labels_cpu, preds_cpu = labels.int().cpu(), preds.cpu()
            all_gts.append(labels_cpu)
            all_preds.append(preds_cpu)
            all_scores.append(scores.cpu())

            # -----------------------
            # Storing concept routing weights for logging/auditing per-sample
            # -----------------------
            concept_weights = details.get("concept_stream_weights")
            concept_weights_cpu = concept_weights.cpu() if concept_weights is not None else None

            if concept_weights_cpu is not None:
                batch_weight_sum = concept_weights_cpu.sum(dim=0).double()
                if concept_weight_sum is None:
                    concept_weight_sum = batch_weight_sum
                else:
                    concept_weight_sum += batch_weight_sum

            # -----------------------
            # Save per-image outputs for logging and auditing
            # -----------------------
            label_rows = labels_cpu.tolist()
            pred_rows = preds_cpu.tolist()

            # Iterate each sample for this batch
            for sample_idx, image_info in enumerate(batch_image_infos):
                row = {
                    "run_timestamp": run_timestamp,
                    "model": model_name,
                    "image_size": image_size,
                    "fold": fold_idx,
                    "image_name": image_info["file_name"],
                    "patient_id": image_info.get("patient_id", ""),
                    "gt_concept_labels": active_concept_labels(label_rows[sample_idx], class_names),
                    "pred_concept_labels": active_concept_labels(pred_rows[sample_idx], class_names),
                }


                for concept_idx, class_name in enumerate(class_names):
                    concept_key = concept_name_to_key(class_name)

                    row[f"gt_{concept_key}"] = label_rows[sample_idx][concept_idx]
                    row[f"pred_{concept_key}"] = pred_rows[sample_idx][concept_idx]
                    row[f"prob_{concept_key}"] = scores[sample_idx, concept_idx].item()

                    if concept_weights_cpu is not None:
                        for stream_idx, stream_name in enumerate(stream_names):
                            stream_key = concept_name_to_key(stream_name)

                            row[f"{concept_key}_{stream_key}_weight"] = concept_weights_cpu[sample_idx, concept_idx, stream_idx].item()

                prediction_rows.append(row)

    # -----------------------
    # Classification metrics
    # -----------------------
    y_true, y_pred = torch.cat(all_gts).numpy(), torch.cat(all_preds).numpy()
    y_score = torch.cat(all_scores).numpy()

    precision, recall, f1, _, _, per_class_metrics = compute_classification_metrics(y_true, y_score)
    
    avg_concept_stream_weights = (concept_weight_sum / len(test_loader.dataset) if concept_weight_sum is not None else None)

    return (precision, recall, f1, per_class_metrics, avg_concept_stream_weights, stream_names, prediction_rows)