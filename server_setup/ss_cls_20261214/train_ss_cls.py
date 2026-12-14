"""Isolated launcher for Patch-to-CLS SS alignment (smoke & formal 60-epoch training)."""
import argparse
import json
import os
from pathlib import Path
import sys
import time


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()

    root = Path(__file__).resolve().parent
    code_dir = root / 'code'
    sys.path[:0] = [str(code_dir), str(code_dir / 'lib/train')]
    os.chdir(code_dir)
    os.environ.setdefault('REGISTER_IMAGE_CACHE', '/tmp/seatrack_liziyan103_ss_cls_cache_20261214')

    import torch
    import lib.train.train_script as script
    from lib.train.trainers.base_trainer import BaseTrainer

    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(0.28)

    old_settings = script.update_settings

    def settings(state, config):
        old_settings(state, config)
        # microbatch 4 x accumulation 8 = effective batch 32 (matching baseline/SS budget)
        state.accumulation_steps = 8
        state.env.tensorboard_dir = str(root / ('smoke_tensorboard' if args.smoke else 'tensorboard'))

    script.update_settings = settings

    old_loaders = script.build_dataloaders

    def loaders(config, state):
        result = old_loaders(config, state)
        for loader in result:
            if loader.training and not args.smoke and loader.num_workers > 0:
                loader.timeout = 1800
                object.__setattr__(loader, 'persistent_workers', True)
            else:
                # Use 0 workers for validation and smoke to avoid NFS worker deadlocks.
                loader.num_workers = 0
                loader.timeout = 0
                loader.prefetch_factor = None
                loader.multiprocessing_context = None
                object.__setattr__(loader, 'persistent_workers', False)
        print('SS_CLS_LOADERS', [(l.name, l.num_workers, l.timeout, l.persistent_workers) for l in result], flush=True)
        return result

    script.build_dataloaders = loaders

    original_train = BaseTrainer.train

    def train(self, *pos, **kw):
        cfg = self.actor.cfg
        assert cfg.MODEL.SS.ENABLED and cfg.MODEL.SS.MODE == 'cls'
        groups = [dict(lr=g['lr'], parameters=sum(p.numel() for p in g['params']))
                  for g in self.optimizer.param_groups]
        print('SS_CLS_OPTIMIZER_GROUPS', groups, flush=True)
        before = self.actor.net.backbone.ss_cls_token.detach().clone()
        start = time.monotonic()
        kw['fail_safe'] = False
        result = original_train(self, *pos, **kw)
        if args.smoke:
            delta = (self.actor.net.backbone.ss_cls_token.detach() - before).abs().max().item()
            assert delta > 0, 'ss_cls_token did not update during smoke training'
            checkpoints = sorted(Path(self._checkpoint_dir).rglob('*.pth.tar'))
            assert checkpoints, 'no smoke checkpoint saved'
            report = dict(
                mode=cfg.MODEL.SS.MODE,
                cls_insert_layer=cfg.MODEL.SS.CLS_INSERT_LAYER,
                ss_layers=list(cfg.MODEL.SS.LAYERS),
                ss_cls_token_max_update=delta,
                seconds=round(time.monotonic() - start, 3),
                checkpoints=[p.name for p in checkpoints],
                optimizer_groups=groups,
                peak_allocated_mib=round(torch.cuda.max_memory_allocated() / 1024**2, 2),
                peak_reserved_mib=round(torch.cuda.max_memory_reserved() / 1024**2, 2),
            )
            (root / 'smoke_result.json').write_text(json.dumps(report, indent=2))
            print('SS_CLS_SMOKE_COMPLETE', json.dumps(report), flush=True)
        return result

    BaseTrainer.train = train

    from lib.train.run_training import run_training
    config_name = 'rgbt_ss_cls_smoke' if args.smoke else 'rgbt_ss_cls_train'
    run_training('seatrack', config_name, cudnn_benchmark=False, local_rank=-1,
                 save_dir=str(root / ('smoke' if args.smoke else 'full')),
                 base_seed=0, use_lmdb=False, use_wandb=False)
    print('SS_CLS_SMOKE_EXIT' if args.smoke else 'SS_CLS_TRAIN_COMPLETE', flush=True)


if __name__ == '__main__':
    main()
