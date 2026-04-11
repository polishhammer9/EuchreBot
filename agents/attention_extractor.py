"""
Custom feature extractor for MaskablePPO that applies multi-head self-attention
over the card-group slots in the observation, then combines with a context MLP.

Observation layout (224-dim):
  Card groups (7 × 24):
    [  0: 24]  My hand
    [ 24: 48]  My played cards
    [ 48: 72]  Partner's played cards
    [ 72: 96]  Left opp's played cards
    [ 96:120]  Right opp's played cards
    [128:152]  Flipped card
    [178:202]  Current trick cards

  Context features (56-dim):
    [120:128]  Trump / led suit (8)
    [152:178]  Phase, dealer, caller, scores, trick state (26)
    [202:224]  Trick history + padding (22)
"""
import torch
import torch.nn as nn
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

# Slices of the 224-dim obs that are 24-dim card one-hot groups
_CARD_SLICES = [
    (0,   24),   # my hand
    (24,  48),   # my played cards
    (48,  72),   # partner's played cards
    (72,  96),   # left opp's played cards
    (96,  120),  # right opp's played cards
    (128, 152),  # flipped card
    (178, 202),  # current trick cards
]

# Remaining slices treated as flat context
_CONTEXT_SLICES = [
    (120, 128),  # trump, led suit          (8)
    (152, 178),  # phase/dealer/scores etc  (26)
    (202, 224),  # trick history + padding  (22)
]

N_CARD_GROUPS = len(_CARD_SLICES)   # 7
CARD_DIM      = 24
CONTEXT_DIM   = sum(b - a for a, b in _CONTEXT_SLICES)   # 56


class CardAttentionExtractor(BaseFeaturesExtractor):
    """
    Architecture:
      1. Embed each of the 7 card groups (24-dim) → embed_dim via linear
      2. Multi-head self-attention over the 7 embeddings (with residual + LayerNorm)
      3. Context MLP: 56-dim → embed_dim
      4. Concatenate (7 × embed_dim) + embed_dim → Linear → features_dim (ReLU)
    """

    def __init__(
        self,
        observation_space,
        features_dim: int = 512,
        embed_dim: int = 64,
        n_heads: int = 4,
    ):
        super().__init__(observation_space, features_dim)

        self.card_embed = nn.Linear(CARD_DIM, embed_dim)

        self.attn      = nn.MultiheadAttention(
            embed_dim=embed_dim, num_heads=n_heads, batch_first=True
        )
        self.attn_norm = nn.LayerNorm(embed_dim)

        self.context_net = nn.Sequential(
            nn.Linear(CONTEXT_DIM, embed_dim),
            nn.ReLU(),
        )

        combined_dim = N_CARD_GROUPS * embed_dim + embed_dim   # 7*64 + 64 = 512
        self.final = nn.Sequential(
            nn.Linear(combined_dim, features_dim),
            nn.ReLU(),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        # --- Card attention ---
        groups = torch.stack(
            [obs[:, a:b] for a, b in _CARD_SLICES], dim=1
        )                                              # (B, 7, 24)
        emb = self.card_embed(groups)                 # (B, 7, embed_dim)
        attn_out, _ = self.attn(emb, emb, emb)        # (B, 7, embed_dim)
        card_out = self.attn_norm(emb + attn_out)     # residual + norm
        card_flat = card_out.reshape(obs.shape[0], -1) # (B, 7*embed_dim)

        # --- Context MLP ---
        ctx = torch.cat([obs[:, a:b] for a, b in _CONTEXT_SLICES], dim=1)
        ctx_out = self.context_net(ctx)               # (B, embed_dim)

        # --- Combine ---
        combined = torch.cat([card_flat, ctx_out], dim=1)
        return self.final(combined)                   # (B, features_dim)
