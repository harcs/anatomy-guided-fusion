import torch
import torch.nn as nn

# ================
# LOSS COMPUTATION FUNCTIONS
# ================
def compute_stream_aux_presence_loss(stream_aux_preds, labels, mouth_only=False):
    '''
    This function computes L_aux = L_aux-eye and L_aux=mouth for the auxiliary classifiers during training
    The classifier is discarded at inference time
    '''
    if stream_aux_preds is None:
        return None

    # Mask [0 1 2 3]: [Bell's Phenomenon, Ptosis, Mouth Droop, Nasolabial Fold Loss]
    stream_masks = torch.tensor(
        [
            [1, 1, 0, 0],  # Eye preds for eye stream: Bell's Phenomenon, Ptosis
            [0, 0, 1, 1],  # Mouth preds for mouth stream: Mouth Droop, Nasolabial Fold Loss
        ], dtype=torch.bool, device=labels.device)

    stream_losses = []
    for stream_idx in range(stream_aux_preds.shape[1]):
        active_mask = stream_masks[1 if mouth_only else stream_idx]
        stream_losses.append(nn.functional.binary_cross_entropy_with_logits(stream_aux_preds[:, stream_idx, active_mask], labels[:, active_mask]))
    
    # Average the aux losses
    aux_loss = torch.stack(stream_losses).mean()
    return aux_loss

def compute_composite_outputs(model, images, landmarks, labels, criterion, aux_loss_weight):
    '''
    This function computes the total loss L = L_main + λ(L_aux-eye + L_aux-mouth)
    '''
    # The landmarks need to be passed into the model for eye and mouth ROI extraction from the facial image
    logits, aux_logits = model(images, landmarks, return_aux=True)

    # Compute L_main
    main_loss = criterion(logits, labels)

    # Compute L_aux-eye + L_aux-mouth
    aux_loss = compute_stream_aux_presence_loss(aux_logits, labels, mouth_only=getattr(model, "mouth_stream_only_always", False))

    # L = L_main + λ(L_aux-eye + L_aux-mouth)
    loss = main_loss if aux_loss is None else main_loss + aux_loss_weight * aux_loss

    return logits, loss

def compute_total_composite_loss(model, images, landmarks, labels, criterion, aux_loss_weight):
    # Keep the loss-only interface used by the training loop
    _, loss = compute_composite_outputs(model, images, landmarks, labels, criterion, aux_loss_weight)
    return loss
