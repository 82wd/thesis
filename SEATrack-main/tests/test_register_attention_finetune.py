"""Real parameter updates and merged-LoRA resume checks for expanded register PEFT."""
import ast
from copy import deepcopy
from pathlib import Path
import unittest

import torch

from lib.config.seatrack.config import cfg, update_config_from_file
from lib.models.layers.attn import MergedLinear
from lib.models.seatrack.seatrack import build_seatrack

ROOT = Path(__file__).resolve().parents[1]


def optimizer_for(model, config):
    tree = ast.parse((ROOT/'lib/train/base_functions.py').read_text())
    fn = next(node for node in tree.body if isinstance(node, ast.FunctionDef)
              and node.name == 'get_optimizer_scheduler')
    scope = {'torch': torch, 'is_main_process': lambda: False}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), '<real optimizer>', 'exec'), scope)
    return scope['get_optimizer_scheduler'](model, config)


def configuration(name='rgbt_register_l6_attn'):
    config = deepcopy(cfg)
    update_config_from_file(ROOT/f'experiments/seatrack/{name}.yaml', config)
    config.DATA.SEARCH.SIZE = config.TEST.SEARCH_SIZE = 64
    config.DATA.TEMPLATE.SIZE = config.TEST.TEMPLATE_SIZE = 32
    return config


def expected_base_names():
    return {f'backbone.blocks.{i}.{suffix}' for i in range(6, 12)
            for suffix in ['norm1.weight', 'norm1.bias', 'attn.qkv.weight',
                           'attn.qkv.bias', 'attn.proj.weight', 'attn.proj.bias']}


class AttentionFinetuneTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)
        self.z = torch.randn(1, 6, 32, 32)
        self.x = torch.randn(1, 6, 64, 64)

    def test_exact_scope_learning_rates_and_real_updates(self):
        config = configuration()
        model = build_seatrack(config, training=False).train()
        # LoRA deliberately freezes these during construction; the optimizer must undo it.
        self.assertFalse(model.backbone.blocks[7].attn.qkv.weight.requires_grad)
        optimizer, _ = optimizer_for(model, config)
        names = {id(p): n for n, p in model.named_parameters()}
        groups = {g['name']: g for g in optimizer.param_groups}
        base = {names[id(p)] for p in groups['attention_finetune']['params']}
        self.assertEqual(base, expected_base_names())
        self.assertAlmostEqual(groups['peft']['lr'], 4e-4)
        self.assertAlmostEqual(groups['attention_finetune']['lr'], 4e-5)
        tags = ('moe', 'scaling', 'lora', 'register_tokens')
        expected = base | {n for n, p in model.named_parameters() if any(t in n for t in tags)}
        actual = {n for n, p in model.named_parameters() if p.requires_grad}
        self.assertEqual(actual, expected)
        ids = [id(p) for group in optimizer.param_groups for p in group['params']]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(set(ids), {id(p) for p in model.parameters() if p.requires_grad})
        selected = ['backbone.blocks.6.attn.qkv.weight', 'backbone.blocks.7.attn.qkv.weight',
                    'backbone.blocks.11.attn.proj.weight', 'backbone.blocks.6.norm1.weight',
                    'backbone.register_tokens']
        frozen = ['backbone.blocks.5.attn.qkv.weight', 'backbone.blocks.6.mlp.fc1.weight',
                  'backbone.blocks.6.norm2.weight', 'backbone.patch_embed.proj.weight',
                  'box_head.conv5_ctr.weight']
        parameters = dict(model.named_parameters())
        before = {n: parameters[n].detach().clone() for n in selected+frozen}
        optimizer.zero_grad()
        out = model(self.z, self.x)
        loss = out['backbone_feat'][..., 0].square().mean()
        loss.backward()
        for name in selected:
            grad = parameters[name].grad
            self.assertIsNotNone(grad, name)
            self.assertTrue(torch.isfinite(grad).all(), name)
            self.assertGreater(grad.abs().sum().item(), 0, name)
        # Q has no LoRA. Explicitly prove the original Q projection gets gradients.
        self.assertGreater(parameters[selected[0]].grad[:768].abs().sum().item(), 0)
        optimizer.step()
        for name in selected:
            self.assertFalse(torch.equal(parameters[name], before[name]), name)
        for name in frozen:
            self.assertIsNone(parameters[name].grad, name)
            torch.testing.assert_close(parameters[name], before[name], rtol=0, atol=0)

    def test_validation_merged_checkpoint_and_optimizer_resume(self):
        config = configuration()
        model = build_seatrack(config, training=False).train()
        optimizer, scheduler = optimizer_for(model, config)

        def step(network, opt):
            torch.manual_seed(123)
            opt.zero_grad()
            network(self.z, self.x)['backbone_feat'][..., 0].square().mean().backward()
            opt.step()

        step(model, optimizer)
        scheduler.step()
        model.eval()  # Real trainer validates before saving: LoRA weights are merged.
        checkpoint = deepcopy(dict(net=model.state_dict(), optimizer=optimizer.state_dict(),
                                   scheduler=scheduler.state_dict()))
        with torch.no_grad():
            expected = model(self.z, self.x)['backbone_feat']
        restored = build_seatrack(config, training=False)
        restored_optimizer, restored_scheduler = optimizer_for(restored, config)
        restored.load_state_dict(checkpoint['net'], strict=True)
        restored_optimizer.load_state_dict(checkpoint['optimizer'])
        restored_scheduler.load_state_dict(checkpoint['scheduler'])
        for module in restored.modules():
            if isinstance(module, MergedLinear):
                module.merged = True
        restored.train()  # Same merged-save convention as the server launcher/Tracker.
        restored.eval()
        with torch.no_grad():
            actual = restored(self.z, self.x)['backbone_feat']
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=2e-5)
        model.train()
        restored.train()
        step(model, optimizer)
        step(restored, restored_optimizer)
        for name, p in model.named_parameters():
            if p.requires_grad:
                torch.testing.assert_close(dict(restored.named_parameters())[name], p,
                                           rtol=2e-4, atol=2e-6, msg=name)
        self.assertEqual([g['lr'] for g in optimizer.param_groups],
                         [g['lr'] for g in restored_optimizer.param_groups])

    def test_old_scope_configs_and_invalid_expansion_guards(self):
        old, new = configuration('rgbt_register_l6'), configuration()
        old.TRAIN.ATTENTION_FINETUNE.ENABLED = True
        self.assertEqual(old, new)
        guided = configuration('rgbt_register_l6_attn_guidance')
        guided.MODEL.REGISTER.GUIDANCE_SCALE = 0.0
        self.assertEqual(guided, new)
        model = build_seatrack(new, training=False)
        disabled = deepcopy(new)
        disabled.TRAIN.ATTENTION_FINETUNE.ENABLED = False
        optimizer_for(model, disabled)
        self.assertFalse(model.backbone.blocks[6].attn.qkv.weight.requires_grad)
        self.assertFalse(model.backbone.blocks[7].attn.qkv.weight.requires_grad)
        for key, value in [('START_LAYER', -1), ('START_LAYER', 12), ('START_LAYER', True),
                           ('LR_MULTIPLIER', 0), ('LR_MULTIPLIER', float('nan')),
                           ('LR_MULTIPLIER', float('inf')), ('LR_MULTIPLIER', True),
                           ('LR_MULTIPLIER', '0.1')]:
            invalid = deepcopy(new)
            invalid.TRAIN.ATTENTION_FINETUNE[key] = value
            with self.assertRaises(ValueError):
                optimizer_for(model, invalid)
        invalid = deepcopy(new)
        invalid.TRAIN.PEFT = False
        with self.assertRaises(ValueError):
            optimizer_for(model, invalid)


if __name__ == '__main__':
    unittest.main()
