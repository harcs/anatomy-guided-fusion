import torch
import torch.nn as nn
import torch.nn.functional as F

class BaseConceptVectorModelling(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.num_classes = num_classes

        # ====
        # Modules
        # ====
        # This is the fusion weight prediction module for the eye/mouth weights per-class. It outputs the fusion weight matrix
        self.multistream_fusion_weights_predictor = nn.Sequential(
            nn.Linear(512 * 2, 512),
            nn.LayerNorm(512),
            nn.LeakyReLU(0.2),
            nn.Linear(512, self.num_classes * 2),
        )

        # This is the main final per-symptom score predictor module
        self.main_logit_pred_head = nn.Sequential(
            nn.Linear(512, 128),
            nn.LayerNorm(128),
            nn.LeakyReLU(0.2),
            nn.Linear(128, 32),
            nn.LayerNorm(32),
            nn.LeakyReLU(0.2),
            nn.Linear(32, 1),
        )

        # These are the auxiliary eye and mouth classifiers
        self.aux_classifiers = nn.ModuleList([
            nn.Sequential(
                nn.Linear(512, 128),
                nn.LayerNorm(128),
                nn.LeakyReLU(0.2),
                nn.Linear(128, 32),
                nn.LayerNorm(32),
                nn.LeakyReLU(0.2),
                nn.Linear(32, self.num_classes),
            ) for _ in range(2)])

    def _compute_two_stream_outputs(self, stream_feats):
        # We first flatten the concatenated eye/mouth stream outputs into the same long vector per sample
        stream_feats_flat = stream_feats.reshape(stream_feats.shape[0], -1)

        # Now, we predict the fusion weights for the concatenated sample vector
        concept_stream_logits = self.multistream_fusion_weights_predictor(stream_feats_flat)
        concept_stream_weights = F.softmax(concept_stream_logits.view(stream_feats.shape[0], self.num_classes, 2), dim=-1)

        # Using the predicted fusion weights, do a weighted combination of the eye and mouth features per concept
        # b: batch example
        # c: concept
        # s: stream (eye/mouth)
        # d: feature dim (512)

        # concept_stream_weights  (B, C, 2)
        # stream_feats            (B, 2, 512)
        # concept_vectors         (B, C, 512)
        concept_vectors = torch.einsum("bcs,bsd->bcd", concept_stream_weights, stream_feats)

        # Using each of the 4 symptom/concept vectors, we compute the corresponding symptom scores using the main prediction heads and save
        concept_logits = []
        for concept_idx in range(self.num_classes):
            concept_logits.append(self.main_logit_pred_head(concept_vectors[:, concept_idx, :]))
        logits = torch.cat(concept_logits, dim=1)

        # We compute the symptom scores using the auxiliary classifiers here too
        stream_aux_logits = []
        for stream_idx in range(2):
            stream_aux_logits.append(self.aux_classifiers[stream_idx](stream_feats[:, stream_idx, :]).unsqueeze(1))
        stream_aux_logits = torch.cat(stream_aux_logits, dim=1)

        return logits, stream_aux_logits, concept_stream_weights

    def forward(self, enriched_regions):
        logits, stream_aux_logits, concept_stream_weights = self._compute_two_stream_outputs(enriched_regions)
        return logits, stream_aux_logits, concept_stream_weights
