"""Check the actual 12-block path for the layer-six insertion experiment."""
from copy import deepcopy
from pathlib import Path
import unittest

import torch

from lib.config.seatrack.config import cfg, update_config_from_file
from lib.models.seatrack.seatrack import build_seatrack


class RegisterInsertionTests(unittest.TestCase):
    def test_six_visual_blocks_then_six_register_blocks_and_spatial_head(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)
        root = Path(__file__).resolve().parents[1]
        original, candidate = deepcopy(cfg), deepcopy(cfg)
        update_config_from_file(root/'experiments/seatrack/rgbt_register.yaml', original)
        update_config_from_file(root/'experiments/seatrack/rgbt_register_l6.yaml', candidate)
        expected = deepcopy(original)
        expected.MODEL.REGISTER.INSERT_LAYER = 6
        self.assertEqual(candidate, expected)
        guided = deepcopy(cfg)
        update_config_from_file(root/'experiments/seatrack/rgbt_register_l6_guidance.yaml', guided)
        guided.MODEL.REGISTER.GUIDANCE_SCALE = 0.0
        self.assertEqual(guided, candidate)

        # Keep all twelve real blocks and CENTER head; reduce only the image grid.
        candidate.DATA.SEARCH.SIZE = candidate.TEST.SEARCH_SIZE = 64
        candidate.DATA.TEMPLATE.SIZE = candidate.TEST.TEMPLATE_SIZE = 32
        model = build_seatrack(candidate, training=False).eval()
        lengths, moe_lengths, handles = [], [], []
        for block in model.backbone.blocks:
            handles.append(block.register_forward_pre_hook(
                lambda module, args: lengths.append(tuple(s.shape[1] for s in args[0]))))
            if hasattr(block, 'attn_moe'):
                for name in ['attn_moe', 'ffn_moe']:
                    handles.append(getattr(block, name).register_forward_pre_hook(
                        lambda module, args: moe_lengths.append(args[0].shape[1])))
        z, x = torch.randn(1, 6, 32, 32), torch.randn(1, 6, 64, 64)
        with torch.no_grad():
            out = model(z, x)
        self.assertEqual(lengths, [(20, 20)]*6 + [(24, 24)]*6)
        self.assertEqual(moe_lengths, [8, 32, 8, 32]*6)
        self.assertEqual(out['backbone_feat'].shape, (1, 16, 768))
        self.assertEqual(out['score_map'].shape, (1, 1, 4, 4))
        self.assertTrue(torch.isfinite(out['pred_boxes']).all())

        # Disabling registers must remove all extra slots, independent of insertion.
        lengths.clear()
        with torch.no_grad():
            without6, _ = model.backbone.forward_features(z, x, use_registers=False)
            self.assertEqual(lengths, [(20, 20)]*12)
            model.backbone.register_insert_layer = 9
            without9, _ = model.backbone.forward_features(z, x, use_registers=False)
        torch.testing.assert_close(without6, without9, rtol=0, atol=0)
        for handle in handles:
            handle.remove()


if __name__ == '__main__':
    unittest.main()
