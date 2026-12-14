"""Training-only cross-modal alignment of spatial self-similarity."""
import math

import torch
from torch import nn
from torch.nn import functional as F


class SpatialSelfSimilarityAlignment(nn.Module):
    """Align within-modality cosine relations, separately for template/search.

    Modes:
    - ``pairwise``: Inputs are [B, template_tokens + search_tokens, C]. Every
      regional patch is paired with every patch in that region (N x N matrix).
    - ``cls``: Inputs are [B, template_tokens + search_tokens + 1, C], where
      the trailing token is the learnable CLS token. Aligns the 1-D vector of
      patch-to-CLS cosine similarities (N values per region) across modalities.
    """

    def __init__(self, dim, template_weight=0.5, search_weight=0.5, mode="pairwise"):
        super().__init__()
        if (not all(math.isfinite(w) and w >= 0 for w in (template_weight, search_weight))
                or template_weight + search_weight <= 0):
            raise ValueError("SS region weights must be finite, nonnegative and not both zero")
        if mode not in ("pairwise", "cls"):
            raise ValueError(f"Unsupported SS mode: {mode!r}; expected 'pairwise' or 'cls'")
        self.dim = dim
        self.template_weight = template_weight
        self.search_weight = search_weight
        self.mode = mode

    def similarity(self, tokens):
        # Casting alone is insufficient: AMP would cast matmul back to FP16.
        with torch.autocast(device_type=tokens.device.type, enabled=False):
            normalized = F.normalize(tokens.float(), dim=-1, eps=1e-6)
            return normalized @ normalized.transpose(-2, -1)

    def cls_similarity(self, patches, cls_token):
        # Compute cosine similarity between each patch [B, N, C] and CLS [B, 1, C] -> [B, N].
        with torch.autocast(device_type=patches.device.type, enabled=False):
            patch_norm = F.normalize(patches.float(), dim=-1, eps=1e-6)
            cls_norm = F.normalize(cls_token.float(), dim=-1, eps=1e-6)
            return (patch_norm * cls_norm).sum(dim=-1)

    def forward(self, rgb, auxiliary, template_length):
        if rgb.ndim != 3 or rgb.shape != auxiliary.shape or rgb.shape[-1] != self.dim:
            raise ValueError("SS expects two matching [B,N,C] tensors")
        if self.mode == "cls":
            patch_length = rgb.shape[1] - 1
            if not 0 < template_length < patch_length:
                raise ValueError("CLS SS needs nonempty template, search regions, and trailing CLS token")
            rgb_patches, rgb_cls = rgb[:, :-1], rgb[:, -1:]
            aux_patches, aux_cls = auxiliary[:, :-1], auxiliary[:, -1:]
            with torch.autocast(device_type=rgb.device.type, enabled=False):
                zero = rgb.new_zeros((), dtype=torch.float32)
                loss_z = (F.mse_loss(self.cls_similarity(rgb_patches[:, :template_length], rgb_cls),
                                     self.cls_similarity(aux_patches[:, :template_length], aux_cls))
                          if self.template_weight > 0 else zero)
                loss_s = (F.mse_loss(self.cls_similarity(rgb_patches[:, template_length:], rgb_cls),
                                     self.cls_similarity(aux_patches[:, template_length:], aux_cls))
                          if self.search_weight > 0 else zero)
        else:
            if not 0 < template_length < rgb.shape[1]:
                raise ValueError("SS needs nonempty template and search regions")
            with torch.autocast(device_type=rgb.device.type, enabled=False):
                # A disabled region is not evaluated (nor attached to the graph).
                zero = rgb.new_zeros((), dtype=torch.float32)
                loss_z = (F.mse_loss(self.similarity(rgb[:, :template_length]),
                                     self.similarity(auxiliary[:, :template_length]))
                          if self.template_weight > 0 else zero)
                loss_s = (F.mse_loss(self.similarity(rgb[:, template_length:]),
                                     self.similarity(auxiliary[:, template_length:]))
                          if self.search_weight > 0 else zero)
        return {"ss_loss": self.template_weight * loss_z + self.search_weight * loss_s,
                "ss_template": loss_z, "ss_search": loss_s}
