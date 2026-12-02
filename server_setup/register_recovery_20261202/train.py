"""Validated continuation/restart; original model and training budget retained."""
import argparse
import json
import os
from pathlib import Path
import sys
import time


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--job', choices=['l6', 'attn'], required=True)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    parent = Path(__file__).resolve().parent
    root = parent/args.job
    control = json.loads((root/'control.json').read_text())
    sys.path[:0] = [str(root/'code'), str(root/'code/lib/train'), str(parent)]
    os.chdir(root/'code')
    os.environ['REGISTER_IMAGE_CACHE'] = '/tmp/seatrack_liziyan103_register_cache_20261202'
    import torch
    import lib.train.train_script as script
    from lib.train.trainers.base_trainer import BaseTrainer
    from recovery_runtime import canonical_save, finish_restore, configure_loader

    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(0.28)
    old_settings = script.update_settings

    def settings(state, config):
        old_settings(state, config)
        state.accumulation_steps = 8
        state.env.tensorboard_dir = str(root/('smoke_tensorboard' if args.smoke else 'tensorboard'))

    script.update_settings = settings
    old_loaders = script.build_dataloaders

    def loaders(config, state):
        result = old_loaders(config, state)
        for loader in result:
            configure_loader(loader)
        print('RECOVERY_LOADERS', [(l.name,l.num_workers,l.timeout,l.persistent_workers) for l in result], flush=True)
        return result

    script.build_dataloaders = loaders
    BaseTrainer.save_checkpoint = canonical_save
    original_load = BaseTrainer.load_checkpoint

    def load(self, checkpoint=None, *pos, **kw):
        own = list(Path(self._checkpoint_dir).rglob('*ep*.pth.tar'))
        if checkpoint is None and not args.smoke and not own and control['resume_from']:
            checkpoint = control['resume_from']
        result = original_load(self, checkpoint, *pos, **kw)
        if result:
            finish_restore(self)
            if not args.smoke and not own:
                assert self.epoch == 15, 'Unexpected initial resume point'
        return result

    BaseTrainer.load_checkpoint = load
    original_train = BaseTrainer.train

    def train(self, *pos, **kw):
        cfg = self.actor.cfg
        assert cfg.MODEL.REGISTER.INSERT_LAYER == 6 and cfg.MODEL.REGISTER.NUM_TOKENS == 4
        assert cfg.MODEL.REGISTER.GUIDANCE_SCALE == 0 and cfg.TRAIN.SAVE_EPOCH_INTERVAL == 1
        groups = [dict(lr=g['lr'], parameters=sum(p.numel() for p in g['params'])) for g in self.optimizer.param_groups]
        print('RECOVERY_OPTIMIZER_GROUPS', groups, flush=True)
        before = self.actor.net.backbone.register_tokens.detach().clone()
        start = time.monotonic()
        kw['fail_safe'] = False
        result = original_train(self, *pos, **kw)
        if args.smoke:
            self.actor.net.train()
            delta = (self.actor.net.backbone.register_tokens.detach()-before).abs().max().item()
            assert delta > 0
            checkpoints = sorted(Path(self._checkpoint_dir).rglob('*.pth.tar'))
            assert len(checkpoints) == 2
            # Load the epoch-one checkpoint saved without any validation that epoch.
            self.load_checkpoint(str(checkpoints[0]))
            assert self.epoch == 1 and self.lora_merged is True
            report = dict(job=args.job, register_max_update=delta, seconds=time.monotonic()-start,
                          checkpoint_epochs=[1,2], nonvalidation_checkpoint_restore=True,
                          optimizer_groups=groups,
                          peak_allocated_mib=torch.cuda.max_memory_allocated()/1024**2)
            (root/'smoke_result.json').write_text(json.dumps(report, indent=2))
            print('RECOVERY_SMOKE_COMPLETE', report, flush=True)
        return result

    BaseTrainer.train = train
    from lib.train.run_training import run_training
    config = control['config']+('_recovery_smoke' if args.smoke else '_recovery')
    run_training('seatrack', config, cudnn_benchmark=False, local_rank=-1,
                 save_dir=str(root/('smoke' if args.smoke else 'full')),
                 base_seed=0, use_lmdb=False, use_wandb=False)
    print('RECOVERY_SMOKE_EXIT' if args.smoke else 'RECOVERY_TRAIN_COMPLETE', flush=True)


if __name__ == '__main__':
    main()
