"""Isolated startup with effective batch 32, strict failures and smoke evidence."""
import json
import os
from pathlib import Path
import sys

def main():
    root = Path(__file__).resolve().parent
    sys.path[:0] = [str(root/'code'), str(root/'code/lib/train')]
    os.chdir(root/'code')
    import torch
    from lib.models.layers.attn import MergedLinear
    import lib.train.train_script as ts
    from lib.train.trainers.base_trainer import BaseTrainer

    if '--preflight' in sys.argv:
        import queue
        assert Path(queue.__file__).resolve().parent != root
        assert hasattr(queue, 'Queue')
        print('REGISTER_IMPORT_PREFLIGHT_OK', torch.__version__, queue.__file__, flush=True)
        return

    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(0.28)
    smoke = '--smoke' in sys.argv
    old_settings = ts.update_settings
    def settings(state, cfg):
        old_settings(state, cfg)
        state.accumulation_steps = 8
        state.env.tensorboard_dir = str(root/('smoke_tensorboard' if smoke else 'tensorboard'))
    ts.update_settings = settings
    old_loaders = ts.build_dataloaders
    def loaders(cfg, state):
        result = old_loaders(cfg, state)
        for loader in result:
            if not loader.training:
                loader.num_workers = 0
                loader.timeout = 0
                loader.prefetch_factor = None
        return result
    ts.build_dataloaders = loaders
    old_load = BaseTrainer.load_checkpoint
    def load(self, *args, **kwargs):
        result = old_load(self, *args, **kwargs)
        if result:
            # This run saves only after validation (every fifth epoch), with LoRA merged.
            for module in self.actor.net.modules():
                if isinstance(module, MergedLinear):
                    module.merged = True
            self.actor.net.train()
        return result
    BaseTrainer.load_checkpoint = load
    old_train = BaseTrainer.train
    def train(self, *args, **kwargs):
        cfg = self.actor.cfg
        assert cfg.MODEL.REGISTER.ENABLED and not cfg.MODEL.SS.ENABLED and not cfg.MODEL.FREQUENCY.ENABLED
        assert cfg.MODEL.REGISTER.INSERT_LAYER == 6 and cfg.MODEL.REGISTER.NUM_TOKENS == 4
        assert cfg.MODEL.REGISTER.GUIDANCE_SCALE == 0 and cfg.TRAIN.PEFT
        assert cfg.TRAIN.ATTENTION_FINETUNE.ENABLED
        assert cfg.TRAIN.ATTENTION_FINETUNE.START_LAYER == 6
        assert cfg.TRAIN.ATTENTION_FINETUNE.LR_MULTIPLIER == 0.1
        net = self.actor.net
        names = {id(q): name for name, q in net.named_parameters()}
        groups = {g['name']: g for g in self.optimizer.param_groups}
        expected_base = {f'backbone.blocks.{i}.{suffix}' for i in range(6, 12)
                         for suffix in ['norm1.weight', 'norm1.bias', 'attn.qkv.weight',
                                        'attn.qkv.bias', 'attn.proj.weight', 'attn.proj.bias']}
        actual_base = {names[id(q)] for q in groups['attention_finetune']['params']}
        assert actual_base == expected_base
        assert groups['peft']['lr'] == cfg.TRAIN.LR
        assert groups['attention_finetune']['lr'] == cfg.TRAIN.LR * 0.1
        assert {id(q) for q in net.parameters() if q.requires_grad} == {
            id(q) for g in self.optimizer.param_groups for q in g['params']}
        p = net.backbone.register_tokens
        assert p.requires_grad
        parameters = dict(net.named_parameters())
        selected = ['backbone.register_tokens', 'backbone.blocks.6.attn.qkv.weight',
                    'backbone.blocks.7.attn.qkv.weight', 'backbone.blocks.11.attn.qkv.weight',
                    'backbone.blocks.6.attn.proj.weight', 'backbone.blocks.6.norm1.weight']
        frozen = ['backbone.blocks.4.attn.qkv.weight', 'backbone.blocks.6.mlp.fc1.weight',
                  'backbone.blocks.6.norm2.weight', 'backbone.patch_embed.proj.weight',
                  'box_head.conv5_ctr.weight']
        assert all(not parameters[name].requires_grad for name in frozen)
        before = {name: parameters[name].detach().cpu().clone() for name in selected+frozen} if smoke else {}
        scope = dict(groups={g['name']: dict(lr=g['lr'], parameters=sum(q.numel() for q in g['params']))
                             for g in self.optimizer.param_groups},
                     trainable_names=sorted(name for name,q in net.named_parameters() if q.requires_grad))
        (root/('smoke_parameter_scope.json' if smoke else 'parameter_scope.json')).write_text(json.dumps(scope,indent=2))
        kwargs['fail_safe'] = False
        result = old_train(self, *args, **kwargs)
        if smoke:
            # Validation/checkpoint uses merged LoRA. Unmerge before checking base-weight changes.
            net.train()
            updates = {name: (parameters[name].detach().cpu()-before[name]).abs().max().item()
                       for name in selected}
            unchanged = {name: (parameters[name].detach().cpu()-before[name]).abs().max().item()
                         for name in frozen}
            assert all(torch.isfinite(parameters[name]).all() for name in selected)
            assert all(delta > 0 for delta in updates.values()), updates
            assert all(delta == 0 for delta in unchanged.values()), unchanged
            report = dict(register_max_update=updates['backbone.register_tokens'],
                          pretrained_and_register_max_updates=updates, frozen_max_updates=unchanged,
                          optimizer_groups=scope['groups'],
                          peak_allocated_mib=torch.cuda.max_memory_allocated()/1024**2,
                          peak_reserved_mib=torch.cuda.max_memory_reserved()/1024**2,
                          epoch=self.epoch, insert_layer=6, num_registers=4, seed=0)
            (root/'smoke_result.json').write_text(json.dumps(report, indent=2))
            print('REGISTER_SMOKE_COMPLETE', report, flush=True)
        return result
    BaseTrainer.train = train
    from lib.train.run_training import run_training
    run_training('seatrack', 'rgbt_register_l6_attn_smoke' if smoke else 'rgbt_register_l6_attn',
        cudnn_benchmark=False, local_rank=-1, save_dir=str(root/('smoke' if smoke else 'full')),
        base_seed=0, use_lmdb=False, use_wandb=False)
    print('REGISTER_SMOKE_EXIT' if smoke else 'REGISTER_TRAIN_COMPLETE', flush=True)


if __name__ == "__main__":
    main()
