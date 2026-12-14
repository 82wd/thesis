"""Parameter-free radial frequency fusion of spatial search tokens."""
import math

import torch
from torch import nn


class FrequencyFusion(nn.Module):
    """Mix complex spectra per channel; weights denote RGB contribution.

    gain=2 with weights=(.5,.5) corresponds to the original RGB + X sum.
    No parameters or persistent buffers: baseline checkpoints remain compatible.
    """

    def __init__(self, cutoff=0.25, low_rgb_weight=1., high_rgb_weight=0., gain=2.):
        super().__init__()
        if not math.isfinite(cutoff) or not 0 < cutoff <= math.sqrt(.5):
            raise ValueError('Frequency cutoff must be in (0, sqrt(0.5)] cycles/token')
        if not all(math.isfinite(w) and 0 <= w <= 1 for w in (low_rgb_weight, high_rgb_weight)):
            raise ValueError('Frequency RGB weights must be in [0, 1]')
        if not math.isfinite(gain) or gain <= 0:
            raise ValueError('Frequency gain must be positive and finite')
        self.cutoff = cutoff
        self.low_rgb_weight = low_rgb_weight
        self.high_rgb_weight = high_rgb_weight
        self.gain = gain

    def forward(self, rgb, auxiliary, grid_size):
        h, w = grid_size
        if (rgb.ndim != 3 or rgb.shape != auxiliary.shape or
                h <= 0 or w <= 0 or rgb.shape[1] != h * w):
            raise ValueError('Frequency fusion expects matching [B,H*W,C] tokens')
        if rgb.device != auxiliary.device or rgb.dtype != auxiliary.dtype:
            raise ValueError('Frequency inputs must share dtype and device')
        if not rgb.is_floating_point():
            raise ValueError('Frequency inputs must be floating point')
        # Preserve exact baseline arithmetic for the equal-weight sum control.
        if self.low_rgb_weight == self.high_rgb_weight == .5 and self.gain == 2:
            return rgb + auxiliary
        b, _, c = rgb.shape
        # FFT in FP32 also supports non-power-of-two grids under AMP.
        with torch.autocast(device_type=rgb.device.type, enabled=False):
            a = rgb.float().transpose(1, 2).reshape(b, c, h, w)
            x = auxiliary.float().transpose(1, 2).reshape(b, c, h, w)
            fy = torch.fft.fftfreq(h, device=rgb.device)[:, None]
            fx = torch.fft.rfftfreq(w, device=rgb.device)[None, :]
            low = fy.square() + fx.square() <= self.cutoff ** 2
            alpha = torch.where(low, self.low_rgb_weight, self.high_rgb_weight)
            spectrum = alpha * torch.fft.rfft2(a) + (1 - alpha) * torch.fft.rfft2(x)
            fused = self.gain * torch.fft.irfft2(spectrum, s=(h, w))
        return fused.flatten(2).transpose(1, 2).to(rgb.dtype)


class DecisionFrequencyFusion(nn.Module):
    """Learnable radial-band fusion of RGB/X centre-score logits (decision-map level).

    Inputs are pre-sigmoid centre logits ``[B,1,H,W]``:
      * ``base``: head(F_rgb + F_x), i.e. the original baseline decision map;
      * ``rgb`` / ``aux``: head(F_rgb) and head(F_x) from the same shared head.

    One learnable RGB weight per band, ``alpha_b = sigmoid(band_logits[b])``; X uses
    ``1 - alpha_b``. Band 0 is low frequency (radius <= cutoff), band 1 is high.

    mode='residual' (default)::
        out = base + gain * IFFT2( (alpha - 0.5) * (FFT2(rgb) - FFT2(aux)) )
      alpha=(0.5, 0.5) gives exactly ``base``; training starts from the baseline output.
    mode='replace' (experiment-2 style)::
        out = gain * IFFT2( alpha * FFT2(rgb) + (1 - alpha) * FFT2(aux) )
      alpha=(0.5, 0.5) gives head(F_rgb)+head(F_x), which is NOT the baseline because
      the head is nonlinear.
    """

    MODES = ('residual', 'replace')

    def __init__(self, cutoff=0.25, init_low_rgb=0.5, init_high_rgb=0.5, gain=2.,
                 mode='residual', learnable=True):
        super().__init__()
        if not math.isfinite(cutoff) or not 0 < cutoff <= math.sqrt(.5):
            raise ValueError('Frequency cutoff must be in (0, sqrt(0.5)] cycles/token')
        if not all(math.isfinite(w) and 0 < w < 1 for w in (init_low_rgb, init_high_rgb)):
            raise ValueError('Initial band weights must be in the open interval (0, 1)')
        if not math.isfinite(gain) or gain <= 0:
            raise ValueError('Frequency gain must be positive and finite')
        if mode not in self.MODES:
            raise ValueError(f'Decision frequency mode must be one of {self.MODES}')
        self.cutoff, self.gain, self.mode = cutoff, gain, mode
        init = torch.tensor([init_low_rgb, init_high_rgb], dtype=torch.float32)
        # logit(0.5) == 0 exactly, so equal init reproduces the baseline bit-for-bit.
        self.band_logits = nn.Parameter(torch.log(init) - torch.log1p(-init),
                                        requires_grad=learnable)

    def alphas(self):
        """RGB weights (low, high) in (0, 1)."""
        return torch.sigmoid(self.band_logits)

    def forward(self, base, rgb, aux):
        if not (base.shape == rgb.shape == aux.shape) or base.ndim != 4 or base.shape[1] != 1:
            raise ValueError('Decision frequency fusion expects matching [B,1,H,W] logits')
        h, w = base.shape[-2:]
        with torch.autocast(device_type=base.device.type, enabled=False):
            fy = torch.fft.fftfreq(h, device=base.device)[:, None]
            fx = torch.fft.rfftfreq(w, device=base.device)[None, :]
            low = fy.square() + fx.square() <= self.cutoff ** 2
            a = self.alphas().float()
            alpha = torch.where(low, a[0], a[1])
            r, x = torch.fft.rfft2(rgb.float()), torch.fft.rfft2(aux.float())
            if self.mode == 'residual':
                out = base.float() + self.gain * torch.fft.irfft2((alpha - .5) * (r - x), s=(h, w))
            else:
                out = self.gain * torch.fft.irfft2(alpha * r + (1 - alpha) * x, s=(h, w))
        return out.to(base.dtype)


class DynamicFrequencyFusion(nn.Module):
    """Input-dependent, per-channel, smooth-band feature-level frequency fusion.

    Computes per-sample, per-channel RGB band weights ``alpha_low, alpha_high in (0, 1)``
    via a zero-initialised residual gate + per-channel band bias, then fuses:
        F_out = (F_rgb + F_aux)
                + gain * IRFFT2( ((alpha_low - 0.5) * M_low + (alpha_high - 0.5) * M_high)
                                 * (RFFT2(F_rgb) - RFFT2(F_aux)) )
    where ``M_low`` is a smooth raised-cosine radial mask around ``cutoff`` and
    ``M_high = 1 - M_low``. At initialisation ``alpha == 0.5`` everywhere, so
    ``F_out == F_rgb + F_aux`` bit-for-bit.
    """

    def __init__(self, embed_dim=768, cutoff=0.25, transition=0.08, hidden_dim=64, gain=2.):
        super().__init__()
        if not isinstance(embed_dim, int) or embed_dim <= 0:
            raise ValueError('embed_dim must be a positive integer')
        if not math.isfinite(cutoff) or not 0 < cutoff <= math.sqrt(.5):
            raise ValueError('Frequency cutoff must be in (0, sqrt(0.5)] cycles/token')
        if not math.isfinite(transition) or transition < 0:
            raise ValueError('Frequency transition width must be non-negative and finite')
        if not isinstance(hidden_dim, int) or hidden_dim <= 0:
            raise ValueError('hidden_dim must be a positive integer')
        if not math.isfinite(gain) or gain <= 0:
            raise ValueError('Frequency gain must be positive and finite')
        self.embed_dim = embed_dim
        self.cutoff = cutoff
        self.transition = transition
        self.hidden_dim = hidden_dim
        self.gain = gain

        # Per-channel static band bias (low, high), zero-initialised -> alpha = 0.5.
        self.band_bias = nn.Parameter(torch.zeros(2, embed_dim))
        # Lightweight input-dependent gate from global pooled [F_rgb, F_aux].
        self.gate_in = nn.Linear(embed_dim * 2, hidden_dim)
        self.gate_norm = nn.LayerNorm(hidden_dim)
        self.gate_act = nn.GELU()
        self.gate_out = nn.Linear(hidden_dim, embed_dim * 2)
        nn.init.zeros_(self.gate_out.weight)
        nn.init.zeros_(self.gate_out.bias)

    def _low_mask(self, h, w, device):
        fy = torch.fft.fftfreq(h, device=device)[:, None]
        fx = torch.fft.rfftfreq(w, device=device)[None, :]
        radius = torch.sqrt(fy.square() + fx.square())
        if self.transition == 0:
            return (radius <= self.cutoff).to(torch.float32)
        lo = self.cutoff - 0.5 * self.transition
        t = ((radius - lo) / self.transition).clamp(0.0, 1.0)
        return 0.5 * (1.0 + torch.cos(math.pi * t))

    def compute_alphas(self, rgb, auxiliary):
        """Return per-sample, per-channel (low, high) RGB weights of shape [B, 2, C]."""
        pooled = torch.cat([rgb.float().mean(dim=1), auxiliary.float().mean(dim=1)], dim=-1)
        h = self.gate_act(self.gate_norm(self.gate_in(pooled)))
        delta_logits = self.gate_out(h).view(rgb.shape[0], 2, self.embed_dim)
        logits = self.band_bias.unsqueeze(0) + delta_logits
        return torch.sigmoid(logits)

    def forward(self, rgb, auxiliary, grid_size):
        h, w = grid_size
        if (rgb.ndim != 3 or rgb.shape != auxiliary.shape or
                h <= 0 or w <= 0 or rgb.shape[1] != h * w or rgb.shape[2] != self.embed_dim):
            raise ValueError('DynamicFrequencyFusion expects matching [B,H*W,C] tokens')
        if rgb.device != auxiliary.device or rgb.dtype != auxiliary.dtype:
            raise ValueError('Frequency inputs must share dtype and device')
        if not rgb.is_floating_point():
            raise ValueError('Frequency inputs must be floating point')
        b, _, c = rgb.shape
        base = rgb + auxiliary
        with torch.autocast(device_type=rgb.device.type, enabled=False):
            alphas = self.compute_alphas(rgb, auxiliary)  # [B, 2, C]
            d_low = (alphas[:, 0] - 0.5).view(b, c, 1, 1)
            d_high = (alphas[:, 1] - 0.5).view(b, c, 1, 1)
            m_low = self._low_mask(h, w, rgb.device).view(1, 1, h, w // 2 + 1)
            m_high = 1.0 - m_low
            delta_w = d_low * m_low + d_high * m_high
            diff = (rgb.float() - auxiliary.float()).transpose(1, 2).reshape(b, c, h, w)
            residual = self.gain * torch.fft.irfft2(delta_w * torch.fft.rfft2(diff), s=(h, w))
            fused = base.float() + residual.flatten(2).transpose(1, 2)
        stats = {
            'dynfreq_low_mean': alphas[:, 0].detach().mean(),
            'dynfreq_high_mean': alphas[:, 1].detach().mean(),
            'dynfreq_low_std': alphas[:, 0].detach().std(unbiased=False),
            'dynfreq_high_std': alphas[:, 1].detach().std(unbiased=False),
        }
        return fused.to(rgb.dtype), stats
