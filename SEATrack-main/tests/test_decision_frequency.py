"""CPU checks for decision-map frequency fusion (11.9 idea) and baseline initialisation."""
from copy import deepcopy
from pathlib import Path
import hashlib
import os
import tempfile
import unittest

import torch
from torch import nn

from lib.config.seatrack.config import cfg, update_config_from_file
from lib.models.layers.attn import MergedLinear
from lib.models.layers.frequency_fusion import DecisionFrequencyFusion
from lib.models.layers.head import CenterPredictor
from lib.models.seatrack.seatrack import SEATrack, load_init_checkpoint
from lib.train.base_functions import get_optimizer_scheduler

ROOT = Path(__file__).resolve().parents[1]


class TinyBackbone(nn.Module):
    """Stands in for the ViT: returns fused search tokens plus per-modality tokens."""

    def __init__(self, c=16, hw=16):
        super().__init__()
        self.lora_proj = nn.Linear(c, c)  # name contains 'lora' -> trainable under PEFT
        self.frozen = nn.Linear(c, c)
        self.c, self.hw = c, hw
        self.return_modal_search = False

    def forward(self, z, x, **kwargs):
        b = x.shape[0]
        tok = x.flatten(2).transpose(1, 2)[..., :self.c]  # [B,HW,C]
        r = self.lora_proj(tok)
        t = self.frozen(tok.flip(1))
        aux = {}
        if self.return_modal_search:
            aux['search_rgb'], aux['search_aux'] = r, t
        return r + t, aux


def tiny_model(decision=None, c=16, hw=16):
    head = CenterPredictor(inplanes=c, channel=32, feat_sz=hw, stride=16).eval()
    return SEATrack(TinyBackbone(c, hw), head, head_type='CENTER', decision_frequency=decision)


class ModuleTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        torch.set_num_threads(1)

    def test_residual_equal_init_is_exact_baseline(self):
        base, r, x = torch.randn(3, 2, 1, 16, 16).unbind(0)
        m = DecisionFrequencyFusion()
        torch.testing.assert_close(m.alphas(), torch.tensor([.5, .5]), rtol=0, atol=0)
        torch.testing.assert_close(m(base, r, x), base, rtol=0, atol=0)

    def test_residual_band_semantics(self):
        base = torch.zeros(1, 1, 8, 8)
        dc = torch.ones(1, 1, 8, 8)
        y, x = torch.meshgrid(torch.arange(8), torch.arange(8), indexing='ij')
        checker = ((-1.) ** (x + y)).reshape(1, 1, 8, 8)
        rgb, aux = dc + checker, torch.zeros_like(dc)
        # Low band fully RGB, high band 0.5: only the DC of (rgb-aux) is added, scaled by gain*0.5.
        m = DecisionFrequencyFusion(init_low_rgb=.5, init_high_rgb=.5)
        with torch.no_grad():
            m.band_logits.copy_(torch.tensor([20., 0.]))
        torch.testing.assert_close(m(base, rgb, aux), dc * 2 * (torch.sigmoid(torch.tensor(20.)) - .5),
                                   rtol=1e-5, atol=1e-5)

    def test_replace_mode_matches_reference(self):
        r, x = torch.randn(2, 1, 1, 5, 7).unbind(0)
        m = DecisionFrequencyFusion(cutoff=.3, init_low_rgb=.8, init_high_rgb=.2, mode='replace')
        fy, fx = torch.fft.fftfreq(5)[:, None], torch.fft.fftfreq(7)[None, :]
        a = m.alphas().detach()
        w = torch.where(fy ** 2 + fx ** 2 <= .3 ** 2, a[0], a[1])
        ref = 2 * torch.fft.ifft2(w * torch.fft.fft2(r) + (1 - w) * torch.fft.fft2(x)).real
        torch.testing.assert_close(m(torch.zeros_like(r), r, x), ref, rtol=1e-5, atol=1e-5)

    def test_gradients_reach_band_weights_at_init(self):
        base, r, x = torch.randn(3, 2, 1, 16, 16).unbind(0)
        m = DecisionFrequencyFusion()
        (m(base, r, x) * torch.randn(2, 1, 16, 16)).sum().backward()
        self.assertTrue(torch.isfinite(m.band_logits.grad).all())
        self.assertGreater(m.band_logits.grad.abs().min().item(), 0)

    def test_guards(self):
        for kw in [{'init_low_rgb': 0.}, {'init_high_rgb': 1.}, {'mode': 'x'}, {'cutoff': 0}, {'gain': 0}]:
            with self.assertRaises(ValueError):
                DecisionFrequencyFusion(**kw)


class ModelTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        torch.set_num_threads(1)

    def test_model_equal_init_reproduces_baseline_outputs(self):
        baseline = tiny_model().eval()
        dfreq = tiny_model(DecisionFrequencyFusion()).eval()
        dfreq.load_state_dict(baseline.state_dict(), strict=False)
        z, x = torch.randn(2, 6, 8, 8), torch.randn(2, 16, 16, 16)
        with torch.no_grad():
            a, b = baseline(z, x), dfreq(z, x)
        for k in ['pred_boxes', 'score_map', 'size_map', 'offset_map']:
            torch.testing.assert_close(b[k], a[k], rtol=0, atol=0, msg=k)
        self.assertNotIn('search_rgb', b)
        with torch.no_grad():
            dfreq.decision_frequency.band_logits.fill_(3.)
            self.assertFalse(torch.equal(dfreq(z, x)['score_map'], a['score_map']))

    def test_peft_optimizer_groups(self):
        model = tiny_model(DecisionFrequencyFusion())
        c = deepcopy(cfg)
        c.TRAIN.PEFT, c.TRAIN.LR = True, 4e-5
        c.MODEL.DECISION_FREQUENCY.LR_MULT = 25.
        opt, _ = get_optimizer_scheduler(model, c)
        self.assertEqual(len(opt.param_groups), 2)
        freq = opt.param_groups[1]
        self.assertIs(freq['params'][0], model.decision_frequency.band_logits)
        self.assertAlmostEqual(freq['lr'], 1e-3)
        self.assertEqual(freq['weight_decay'], 0.)
        trainable = {n for n, p in model.named_parameters() if p.requires_grad}
        self.assertEqual(trainable, {'backbone.lora_proj.weight', 'backbone.lora_proj.bias',
                                     'decision_frequency.band_logits'})


class InitCheckpointTests(unittest.TestCase):
    def _cfg(self, path, sha='', merged=True):
        c = deepcopy(cfg)
        c.MODEL.INIT_CHECKPOINT, c.MODEL.INIT_CHECKPOINT_SHA256 = path, sha
        c.MODEL.INIT_CHECKPOINT_LORA_MERGED = merged
        return c

    def test_loads_baseline_and_unmerges_lora_once(self):
        torch.manual_seed(0)
        src = nn.Sequential(MergedLinear(8, 24, r=2, enable_lora=[True, False, True]))
        nn.init.normal_(src[0].lora_B)  # non-zero LoRA delta
        src.eval()  # merge LoRA, like a checkpoint saved after validation
        x = torch.randn(4, 8)
        with torch.no_grad():
            expected = src(x)
        dst = nn.Sequential(MergedLinear(8, 24, r=2, enable_lora=[True, False, True]))
        dst.decision_frequency = DecisionFrequencyFusion()
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, 'base.pth.tar')
            torch.save({'net': src.state_dict()}, p)
            sha = hashlib.sha256(open(p, 'rb').read()).hexdigest()
            load_init_checkpoint(dst, self._cfg(p, sha))
            self.assertFalse(dst[0].merged)
            self.assertTrue(dst.training)
            with torch.no_grad():
                torch.testing.assert_close(dst[0](x), expected, rtol=1e-5, atol=1e-5)  # unmerged path
                dst.eval()
                torch.testing.assert_close(dst[0](x), expected, rtol=1e-5, atol=1e-5)  # re-merged
            with self.assertRaises(ValueError):
                load_init_checkpoint(dst, self._cfg(p, '0' * 64))

    def test_rejects_unexpected_or_missing_old_keys(self):
        dst = nn.Sequential(nn.Linear(4, 4))
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, 'bad.pth.tar')
            torch.save({'net': {'0.weight': torch.zeros(4, 4)}}, p)  # bias missing
            with self.assertRaises(RuntimeError):
                load_init_checkpoint(dst, self._cfg(p, merged=False))


class ConfigTests(unittest.TestCase):
    def test_yaml_pair_differs_only_in_fusion_switch(self):
        loaded = {}
        for name in ['rgbt_dfreq_learned', 'rgbt_dfreq_control']:
            c = deepcopy(cfg)
            update_config_from_file(ROOT / f'experiments/seatrack/{name}.yaml', c)
            self.assertFalse(c.MODEL.SS.ENABLED)
            self.assertFalse(c.MODEL.FREQUENCY.ENABLED)
            self.assertTrue(c.TRAIN.FIX_BN)
            self.assertEqual(c.MODEL.INIT_CHECKPOINT_SHA256,
                             'e2547abb9c45b5b47601fae155ee3ede8e6946b6448f694ed34996b18e09da4d')
            self.assertEqual(c.TRAIN.EPOCH % c.TRAIN.VAL_EPOCH_INTERVAL, 0)
            loaded[name] = c
        self.assertTrue(loaded['rgbt_dfreq_learned'].MODEL.DECISION_FREQUENCY.ENABLED)
        self.assertFalse(loaded['rgbt_dfreq_control'].MODEL.DECISION_FREQUENCY.ENABLED)
        loaded['rgbt_dfreq_control'].MODEL.DECISION_FREQUENCY.ENABLED = True
        self.assertEqual(loaded['rgbt_dfreq_control'], loaded['rgbt_dfreq_learned'])


if __name__ == '__main__':
    unittest.main()
