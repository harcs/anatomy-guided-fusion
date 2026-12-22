import torch
import torch.nn as nn
import torch.nn.functional as F


class BaseLocalGuidedAttn(nn.Module):
    """Attention computations for pre-pooled anatomy streams."""
    def __init__(self, backbone_dim, attn_dim, face_grid_size, num_heads):
        super().__init__()
        self.face_grid_size = face_grid_size
        self.face_token_proj = nn.Linear(backbone_dim, attn_dim)
        self.local_guided_attn = nn.MultiheadAttention(embed_dim=attn_dim, num_heads=num_heads, batch_first=True)
        self.local_guided_multistream_region_proj_two_stream = nn.ModuleList([nn.Linear(backbone_dim * 3, attn_dim) for _ in range(2)])
        self.local_guided_multistream_stream_down_proj_two_stream = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(backbone_dim * 3 + attn_dim, 768),
                    nn.LayerNorm(768),
                    nn.LeakyReLU(0.2),
                    nn.Linear(768, 512),
                    nn.LayerNorm(512),
                    nn.LeakyReLU(0.2),
                ) for _ in range(2)
            ]
        )

    def forward(self, feature_map, eye_stream, mouth_stream):
        region_stream_items = [eye_stream, mouth_stream]
        grid_feat = F.adaptive_avg_pool2d(feature_map, self.face_grid_size)
        face_tokens = grid_feat.flatten(2).transpose(1, 2)
        face_tokens = self.face_token_proj(face_tokens)

        enriched_region_streams = []
        for stream_idx, stream_tensor in enumerate(region_stream_items):
            q = self.local_guided_multistream_region_proj_two_stream[stream_idx](stream_tensor)
            context_vector, _ = self.local_guided_attn(q.unsqueeze(1), face_tokens, face_tokens)

            # Enrich the local region stream features w the context vector
            concat_fused = torch.cat([stream_tensor, context_vector.squeeze(1)], dim=1)

            # Downsample
            downsampled_stream = self.local_guided_multistream_stream_down_proj_two_stream[stream_idx](concat_fused)

            # Store the final enriched eye/mouth streams
            enriched_region_streams.append(downsampled_stream.unsqueeze(1))

        stream_feats = torch.cat(enriched_region_streams, dim=1)
        return stream_feats
