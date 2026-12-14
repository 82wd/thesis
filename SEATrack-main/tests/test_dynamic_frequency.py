"""CPU checks for feature-level DynamicFrequencyFusion and baseline initialisation."""
from copy import deepcopy
from pathlib import Path
import hashlib
import os
import tempfile
import unittest

import torch
from torch import nn

from lib.config.seatrack.config import cfg, update_config_from_file
from lib.models.layers.frequency_fusion import DynamicFrequencyFusion
from lib.models.seatrack.seatrack import load_init_checkpoint
from lib.models.seatrack.vit_ci import VisionTransformerCE
from lib.train.base_functions import get_optimizer_scheduler

ROOT = Path(__file__).resolve().parents[1]


class DynamicModuleTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        torch.set_num_threads(1)

    def test_zero_init_is_exact_baseline_sum(self):
        m = DynamicFrequencyFusion(embed_dim=16, cutoff=0.25, transition=0.08, hidden_dim=8)
        rgb, aux = torch.randn(2, 64, 16), torch.randn(2, 64, 16)
        out, stats = m(rgb, aux, (8, 8))
        torch.testing.assert_close(out, rgb + aux, rtol=0, atol=0)
        self.assertAlmostEqual(stats['dynfreq_low_mean'].item(), 0.5, places=6)
        self.assertAlmostEqual(stats['dynfreq_high_mean'].item(), 0.5, places=6)
        self.assertAlmostEqual(stats['dynfreq_low_std'].item(), 0.0, places=6)

    def test_smooth_mask_properties(self):
        m = DynamicFrequencyFusion(embed_dim=8, cutoff=0.25, transition=0.08, hidden_dim=4)
        mask = m._low_mask(16, 16, torch.device('cpu'))
        self.assertEqual(tuple(mask.shape), (16, 9))
        self.assertAlmostEqual(mask[0, 0].item(), 1.0, places=6)  # DC is fully low-pass
        self.assertAlmostEqual(mask[8, 8].item(), 0.0, places=6)  # Nyquist corner is fully high-pass
        self.assertTrue(((mask >= 0.0) & (mask <= 1.0)).all())
        # Smooth mask must contain strictly intermediate transition values on 16x16 grid
        self.assertTrue(((mask > 0.0) & (mask < 1.0)).any())

    def test_dynamic_gate_varies_by_sample_and_gets_gradients(self):
        m = DynamicFrequencyFusion(embed_dim=16, cutoff=0.25, transition=0.08, hidden_dim=8)
        rgb, aux = torch.randn(3, 64, 16), torch.randn(3, 64, 16)
        target = torch.randn(3, 64, 16)
        # Step 1: band_bias and gate_out get non-zero gradients right from zero init
        out, _ = m(rgb, aux, (8, 8))
        ((out - target) ** 2).mean().backward()
        self.assertTrue(torch.isfinite(m.band_bias.grad).all())
        self.assertGreater(m.band_bias.grad.abs().max().item(), 0.0)
        self.assertGreater(m.gate_out.weight.grad.abs().max().item(), 0.0)
        # Apply one SGD step so gate_out becomes non-zero
        with torch.no_grad():
            for p in m.parameters():
                if p.grad is not None:
                    p.sub_(0.5 * p.grad)
        m.zero_grad()
        # Step 2: gate_in now gets non-zero gradients and alphas differ across samples
        alphas = m.compute_alphas(rgb, aux)
        self.assertGreater(alphas.std(dim=0).max().item(), 0.0)
        out2, _ = m(rgb, aux, (8, 8))
        ((out2 - target) ** 2).mean().backward()
        self.assertGreater(m.gate_in.weight.grad.abs().max().item(), 0.0)

    def test_guards(self):
        for kw in [{'embed_dim': 0}, {'cutoff': 0.0}, {'transition': -0.1}, {'hidden_dim': 0}, {'gain': 0.0}]:
            with self.assertRaises(ValueError):
                DynamicFrequencyFusion(**kw)


class BackboneAndConfigTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        torch.set_num_threads(1)

    def test_backbone_init_parity_and_checkpoint_load(self):
        c = deepcopy(cfg)
        c.MODEL.DYNAMIC_FREQUENCY.ENABLED = False
        base = VisionTransformerCE(
            img_size=64, patch_size=16, embed_dim=768, depth=2, num_heads=12,
            search_size=(64, 64), template_size=(32, 32), new_patch_size=16,
            ce_loc=[], ce_keep_ratio=[], amglora_rank=8, hmoe_rank=4,
            ss_cfg=c.MODEL.SS, frequency_cfg=c.MODEL.FREQUENCY,
            dynamic_frequency_cfg=c.MODEL.DYNAMIC_FREQUENCY).eval()

        c2 = deepcopy(c)
        c2.MODEL.DYNAMIC_FREQUENCY.ENABLED = True
        c2.MODEL.DYNAMIC_FREQUENCY.HIDDEN_DIM = 8
        dyn = VisionTransformerCE(
            img_size=64, patch_size=16, embed_dim=768, depth=2, num_heads=12,
            search_size=(64, 64), template_size=(32, 32), new_patch_size=16,
            ce_loc=[], ce_keep_ratio=[], amglora_rank=8, hmoe_rank=4,
            ss_cfg=c2.MODEL.SS, frequency_cfg=c2.MODEL.FREQUENCY,
            dynamic_frequency_cfg=c2.MODEL.DYNAMIC_FREQUENCY).eval()

        # Simulate loading baseline checkpoint into wrapper with `.backbone`
        base_wrap = nn.Module()
        base_wrap.backbone = base
        dyn_wrap = nn.Module()
        dyn_wrap.backbone = dyn
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, 'base.pth.tar')
            torch.save({'net': base_wrap.state_dict()}, p)
            with open(p, 'rb') as f:
                sha = hashlib.sha256(f.read()).hexdigest()
            c2.MODEL.INIT_CHECKPOINT = p
            c2.MODEL.INIT_CHECKPOINT_SHA256 = sha
            c2.MODEL.INIT_CHECKPOINT_LORA_MERGED = False
            load_init_checkpoint(dyn_wrap, c2)

        dyn.eval()
        z, x = torch.randn(2, 6, 32, 32), torch.randn(2, 6, 64, 64)
        with torch.no_grad():
            expected, _ = base(z, x)
            actual, aux = dyn(z, x)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        self.assertIn('dynfreq_low_mean', aux)
        self.assertIn('dynfreq_high_std', aux)

        # Verify PEFT optimizer groups include dynamic_frequency with LR_MULT
        c2.TRAIN.PEFT = True
        c2.TRAIN.LR = 4e-5
        c2.MODEL.DYNAMIC_FREQUENCY.LR_MULT = 10.0
        opt, _ = get_optimizer_scheduler(dyn_wrap, c2)
        self.assertEqual(len(opt.param_groups), 3)  # lora/moe, dynfreq_decay, dynfreq_no_decay
        self.assertAlmostEqual(opt.param_groups[1]['lr'], 4e-4)
        self.assertAlmostEqual(opt.param_groups[2]['lr'], 4e-4)
        self.assertEqual(opt.param_groups[2]['weight_decay'], 0.0)
        dyn_param_ids = {id(p) for p in dyn.dynamic_frequency.parameters()}
        opt_dyn_ids = {id(p) for g in opt.param_groups[1:] for p in g['params']}
        self.assertEqual(dyn_param_ids, opt_dyn_ids)

    def test_yaml_pair_differs_only_in_switch(self):
        loaded = {}
        for name in ['rgbt_dynfreq_learned', 'rgbt_dynfreq_control']:
            c = deepcopy(cfg)
            update_config_from_file(ROOT / f'experiments/seatrack/{name}.yaml', c)
            self.assertFalse(c.MODEL.SS.ENABLED)
            self.assertFalse(c.MODEL.FREQUENCY.ENABLED)
            self.assertFalse(c.MODEL.DECISION_FREQUENCY.ENABLED)
            self.assertEqual(c.MODEL.INIT_CHECKPOINT_SHA256,
                             'e2547abb9c45b5b47601fae155ee3ede8e6946b6448f694ed34996b18e09da4d')
            loaded[name] = c
        self.assertTrue(loaded['rgbt_dynfreq_learned'].MODEL.DYNAMIC_FREQUENCY.ENABLED)
        self.assertFalse(loaded['rgbt_dynfreq_control'].MODEL.DYNAMIC_FREQUENCY.ENABLED)
        loaded['rgbt_dynfreq_control'].MODEL.DYNAMIC_FREQUENCY.ENABLED = True
        self.assertEqual(loaded['rgbt_dynfreq_control'], loaded['rgbt_dynfreq_learned'])


if __name__ == '__main__':
    unittest.main()
