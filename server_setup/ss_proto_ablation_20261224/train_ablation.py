"""Isolated launcher for Prototype-KL IGARSS ablations (mse / alllayers), with VAL_EPOCH_INTERVAL=60."""
import argparse
import json
import os
from pathlib import Path
import sys
import time


VARIANTS = {
    'mse': {
        'train_cfg': 'rgbt_ss_proto_mse_train',
        'smoke_cfg': 'rgbt_ss_proto_mse_smoke',
        'expected_mode': 'prototype_mse',
        'expected_layers': [5, 7, 9],
    },
    'alllayers': {
        'train_cfg': 'rgbt_ss_proto_alllayers_train',
        'smoke_cfg': 'rgbt_ss_proto_alllayers_smoke',
        'expected_mode': 'prototype',
        'expected_layers': [3, 5, 7, 9, 11],
    },
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--variant', required=True, choices=sorted(VARIANTS))
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--mem-fraction', type=float, default=0.18)
    args = parser.parse_args()
    spec = VARIANTS[args.variant]

    root = Path(__file__).resolve().parent
    code_dir = root / 'code'
    sys.path[:0] = [str(code_dir), str(code_dir / 'lib/train')]
    os.chdir(code_dir)

    import torch
    import lib.train.train_script as script
    from lib.train.trainers.base_trainer import BaseTrainer

    torch.set_num_threads(2)
    if args.mem_fraction > 0:
        torch.cuda.set_per_process_memory_fraction(args.mem_fraction)

    old_settings = script.update_settings

    def settings(state, config):
        old_settings(state, config)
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
                loader.num_workers = 0
                loader.timeout = 0
                loader.prefetch_factor = None
                loader.multiprocessing_context = None
                object.__setattr__(loader, 'persistent_workers', False)
        print('SS_PROTO_ABLATION_LOADERS', [(l.name, l.num_workers, l.timeout, l.persistent_workers) for l in result], flush=True)
        return result

    script.build_dataloaders = loaders

    original_train = BaseTrainer.train

    def train(self, *pos, **kw):
        cfg = self.actor.cfg
        assert cfg.MODEL.SS.ENABLED
        assert cfg.MODEL.SS.MODE == spec['expected_mode'], f"Mode mismatch: {cfg.MODEL.SS.MODE}"
        assert list(cfg.MODEL.SS.LAYERS) == spec['expected_layers'], f"Layers mismatch: {cfg.MODEL.SS.LAYERS}"
        assert getattr(self.actor.net.backbone, 'ss_cls_token', None) is None
        groups = [dict(lr=g['lr'], parameters=sum(p.numel() for p in g['params']))
                  for g in self.optimizer.param_groups]
        print('SS_PROTO_ABLATION_OPTIMIZER_GROUPS', groups, flush=True)
        start = time.monotonic()
        kw['fail_safe'] = False
        result = original_train(self, *pos, **kw)
        if args.smoke:
            checkpoints = sorted(Path(self._checkpoint_dir).rglob('*.pth.tar'))
            assert checkpoints, 'no smoke checkpoint saved'
            report = dict(
                variant=args.variant,
                mode=cfg.MODEL.SS.MODE,
                temperature=cfg.MODEL.SS.TEMPERATURE,
                ss_layers=list(cfg.MODEL.SS.LAYERS),
                ss_weight=cfg.TRAIN.SS_WEIGHT,
                seconds=round(time.monotonic() - start, 3),
                checkpoints=[p.name for p in checkpoints],
                optimizer_groups=groups,
                peak_allocated_mib=round(torch.cuda.max_memory_allocated() / 1024**2, 2),
                peak_reserved_mib=round(torch.cuda.max_memory_reserved() / 1024**2, 2),
            )
            (root / 'smoke_result.json').write_text(json.dumps(report, indent=2))
            print('SS_PROTO_ABLATION_SMOKE_COMPLETE', json.dumps(report), flush=True)
        return result

    BaseTrainer.train = train

    from lib.train.run_training import run_training
    config_name = spec['smoke_cfg'] if args.smoke else spec['train_cfg']
    run_training('seatrack', config_name, cudnn_benchmark=False, local_rank=-1,
                 save_dir=str(root / ('smoke' if args.smoke else 'full')),
                 base_seed=0, use_lmdb=False, use_wandb=False)
    print('SS_PROTO_ABLATION_SMOKE_EXIT' if args.smoke else 'SS_PROTO_ABLATION_TRAIN_COMPLETE', flush=True)


if __name__ == '__main__':
    main()
