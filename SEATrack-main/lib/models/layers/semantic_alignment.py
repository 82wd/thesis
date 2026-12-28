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
      patch-to-CLS cosine similarities across modalities via MSE.
    - ``cls_kl``: Same trailing learnable CLS token as ``cls``, but converts
      patch-to-CLS cosine similarities to temperature-scaled softmax spatial
      distributions and aligns them via symmetric KL divergence.
    - ``prototype``: Inputs are [B, template_tokens + search_tokens, C] with no
      extra tokens. Pools the central foreground region of the template as a
      target prototype anchor, computes patch-to-prototype cosine similarities,
      and aligns their temperature-scaled softmax spatial distributions via
      symmetric KL divergence.
    """

    def __init__(self, dim, template_weight=0.5, search_weight=0.5, mode="pairwise", temperature=0.1):
        super().__init__()
        if (not all(math.isfinite(w) and w >= 0 for w in (template_weight, search_weight))
                or template_weight + search_weight <= 0):
            raise ValueError("SS region weights must be finite, nonnegative and not both zero")
        if mode not in ("pairwise", "cls", "cls_kl", "prototype", "prototype_mse"):
            raise ValueError(
                f"Unsupported SS mode: {mode!r}; expected 'pairwise', 'cls', 'cls_kl', 'prototype', or 'prototype_mse'"
            )
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("SS temperature must be finite and positive")
        self.dim = dim
        self.template_weight = template_weight
        self.search_weight = search_weight
        self.mode = mode
        self.temperature = float(temperature)

    def similarity(self, tokens):
        # Casting alone is insufficient: AMP would cast matmul back to FP16.
        with torch.autocast(device_type=tokens.device.type, enabled=False):
            normalized = F.normalize(tokens.float(), dim=-1, eps=1e-6)
            return normalized @ normalized.transpose(-2, -1)

    def cls_similarity(self, patches, anchor):
        # Cosine similarity between each patch [B, N, C] and anchor [B, 1, C] -> [B, N].
        with torch.autocast(device_type=patches.device.type, enabled=False):
            patch_norm = F.normalize(patches.float(), dim=-1, eps=1e-6)
            anchor_norm = F.normalize(anchor.float(), dim=-1, eps=1e-6)
            return (patch_norm * anchor_norm).sum(dim=-1)

    def template_center_prototype(self, template_tokens):
        """Pool the central foreground patches of an HxH template grid -> [B, 1, C]."""
        bsz, n_z, dim = template_tokens.shape
        side = int(round(math.sqrt(n_z)))
        if side * side == n_z and side >= 4:
            start = side // 4
            end = side - start
            grid = template_tokens.view(bsz, side, side, dim)
            center = grid[:, start:end, start:end, :].reshape(bsz, -1, dim)
            return center.mean(dim=1, keepdim=True)
        return template_tokens.mean(dim=1, keepdim=True)

    def prototype_kl(self, rgb_patches, rgb_proto, aux_patches, aux_proto):
        """Symmetric KL divergence between temperature-scaled patch-to-prototype distributions."""
        with torch.autocast(device_type=rgb_patches.device.type, enabled=False):
            sim_rgb = self.cls_similarity(rgb_patches, rgb_proto) / self.temperature
            sim_aux = self.cls_similarity(aux_patches, aux_proto) / self.temperature
            log_p = F.log_softmax(sim_rgb, dim=-1)
            log_q = F.log_softmax(sim_aux, dim=-1)
            p = log_p.exp()
            q = log_q.exp()
            kl_pq = (p * (log_p - log_q)).sum(dim=-1).mean()
            kl_qp = (q * (log_q - log_p)).sum(dim=-1).mean()
            return 0.5 * (kl_pq + kl_qp)

    def forward(self, rgb, auxiliary, template_length):
        if rgb.ndim != 3 or rgb.shape != auxiliary.shape or rgb.shape[-1] != self.dim:
            raise ValueError("SS expects two matching [B,N,C] tensors")
        if self.mode in ("cls", "cls_kl"):
            patch_length = rgb.shape[1] - 1
            if not 0 < template_length < patch_length:
                raise ValueError("CLS SS needs nonempty template, search regions, and trailing CLS token")
            rgb_patches, rgb_cls = rgb[:, :-1], rgb[:, -1:]
            aux_patches, aux_cls = auxiliary[:, :-1], auxiliary[:, -1:]
            with torch.autocast(device_type=rgb.device.type, enabled=False):
                zero = rgb.new_zeros((), dtype=torch.float32)
                if self.mode == "cls_kl":
                    loss_z = (self.prototype_kl(rgb_patches[:, :template_length], rgb_cls,
                                                aux_patches[:, :template_length], aux_cls)
                              if self.template_weight > 0 else zero)
                    loss_s = (self.prototype_kl(rgb_patches[:, template_length:], rgb_cls,
                                                aux_patches[:, template_length:], aux_cls)
                              if self.search_weight > 0 else zero)
                else:
                    loss_z = (F.mse_loss(self.cls_similarity(rgb_patches[:, :template_length], rgb_cls),
                                         self.cls_similarity(aux_patches[:, :template_length], aux_cls))
                              if self.template_weight > 0 else zero)
                    loss_s = (F.mse_loss(self.cls_similarity(rgb_patches[:, template_length:], rgb_cls),
                                         self.cls_similarity(aux_patches[:, template_length:], aux_cls))
                              if self.search_weight > 0 else zero)
        elif self.mode in ("prototype", "prototype_mse"):
            if not 0 < template_length < rgb.shape[1]:
                raise ValueError("Prototype SS needs nonempty template and search regions")
            with torch.autocast(device_type=rgb.device.type, enabled=False):
                zero = rgb.new_zeros((), dtype=torch.float32)
                rgb_z, rgb_s = rgb[:, :template_length], rgb[:, template_length:]
                aux_z, aux_s = auxiliary[:, :template_length], auxiliary[:, template_length:]
                rgb_proto = self.template_center_prototype(rgb_z)
                aux_proto = self.template_center_prototype(aux_z)
                if self.mode == "prototype_mse":
                    loss_z = (F.mse_loss(self.cls_similarity(rgb_z, rgb_proto),
                                         self.cls_similarity(aux_z, aux_proto))
                              if self.template_weight > 0 else zero)
                    loss_s = (F.mse_loss(self.cls_similarity(rgb_s, rgb_proto),
                                         self.cls_similarity(aux_s, aux_proto))
                              if self.search_weight > 0 else zero)
                else:
                    loss_z = (self.prototype_kl(rgb_z, rgb_proto, aux_z, aux_proto)
                              if self.template_weight > 0 else zero)
                    loss_s = (self.prototype_kl(rgb_s, rgb_proto, aux_s, aux_proto)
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
