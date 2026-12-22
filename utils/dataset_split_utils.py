import random

def split_train_validation_by_subject(train_ds, val_ds, seed, fold_idx, num_palsy, num_healthy):
    """Move the specified numbers of palsy and healthy subjects from the training set into the 
    validation set."""
    if num_palsy < 0 or num_healthy < 0:
        raise ValueError("Validation subject counts cannot be negative.")

    # ===
    # Collect all palsy vs healthy subjects
    # ===
    subjects = sorted({image["patient_id"] for image in train_ds.image_metadata})
    palsy_subjects = [s for s in subjects if not train_ds.is_ck_plus_healthy(s)]
    healthy_subjects = [s for s in subjects if train_ds.is_ck_plus_healthy(s)]

    # ===
    # We prevent the selection of the validation subjects from moving all available subjects/more than avaialble
    # subjects from the training set into the validation set.
    # ===
    if num_palsy >= len(palsy_subjects) and num_palsy > 0:
        raise ValueError(f"Fold {fold_idx} cannot hold out {num_palsy} of its {len(palsy_subjects)} training palsy subjects.")
    if num_healthy >= len(healthy_subjects) and num_healthy > 0:
        raise ValueError(f"Fold {fold_idx} cannot hold out {num_healthy} of its {len(healthy_subjects)} training CK+ subjects.")

    # ===
    # Now, we randomly select the validation subject images and remove their images from the training set
    # ===
    rng = random.Random(seed + fold_idx)
    val_subjects = set(rng.sample(palsy_subjects, num_palsy))
    val_subjects.update(rng.sample(healthy_subjects, num_healthy))

    train_ds.image_metadata = [image for image in train_ds.image_metadata if image["patient_id"] not in val_subjects]
    val_ds.image_metadata = [image for image in val_ds.image_metadata if image["patient_id"] in val_subjects]
    
    return sorted(val_subjects)