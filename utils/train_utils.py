from .losses import compute_total_composite_loss

# ============
# TRAIN FXN FOR VANILLA BASELINES
# ============
def train(model, train_loader, criterion, optimizer, device):
    model.train()
    total_loss = total_samples = 0
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        loss = criterion(model(images), labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(labels)
        total_samples += len(labels)
    return total_loss / max(total_samples, 1)


# ============
# TRAIN FXN FOR ANATOMY-GUIDED MODEL
# ============
def train_landmark(model, train_loader, criterion, optimizer, device, aux_loss_weight):
    model.train()
    total_loss, total_valid = 0.0, 0

    for images, landmarks, labels in train_loader:
        # The landmarks need to be passed into the model for eye and mouth ROI extraction from the facial image
        images = images.to(device)
        landmarks = landmarks.to(device)
        labels = labels.to(device)

        # Reset gradients
        optimizer.zero_grad()

        # ======
        # Compute auxiliary losses with aux classifiers f_eye and f_mouth
        # ======
        loss = compute_total_composite_loss(model, images, landmarks, labels, criterion, aux_loss_weight)

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)
        total_valid += images.size(0)

    return total_loss / max(total_valid, 1)
