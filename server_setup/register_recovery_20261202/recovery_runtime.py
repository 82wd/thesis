"""Canonical merged checkpoints, compatible with existing RGB-T loading."""
import os
from pathlib import Path
import random

import numpy as np
import torch

from lib.models.layers.attn import MergedLinear


def canonical_save(self):
    net = self.actor.net.module if hasattr(self.actor.net, 'module') else self.actor.net
    previous_mode = net.training
    net.eval()
    try:
        state = dict(epoch=self.epoch, actor_type=type(self.actor).__name__,
                     net_type=type(net).__name__, net=net.state_dict(),
                     net_info=getattr(net, 'info', None), constructor=getattr(net, 'constructor', None),
                     optimizer=self.optimizer.state_dict(), stats=self.stats, settings=self.settings,
                     lora_merged=True, resume_scheduler=self.lr_scheduler.state_dict(),
                     resume_rng=dict(python=random.getstate(), numpy=np.random.get_state(),
                                     torch=torch.get_rng_state(),
                                     cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []))
        folder = Path(self._checkpoint_dir)/self.settings.project_path
        folder.mkdir(parents=True, exist_ok=True)
        target = folder/f'{type(net).__name__}_ep{self.epoch:04d}.pth.tar'
        temporary = target.with_suffix('.tmp')
        torch.save(state, temporary)
        os.replace(temporary, target)
        print('RECOVERY_CHECKPOINT_SAVED', self.epoch, target, 'lora_merged=True', flush=True)
        return target
    finally:
        net.train(previous_mode)


def finish_restore(self):
    # Legacy ep15 was saved immediately after validation, hence also merged.
    merged = getattr(self, 'lora_merged', True)
    for module in self.actor.net.modules():
        if isinstance(module, MergedLinear):
            module.merged = merged
    self.actor.net.train()
    if hasattr(self, 'resume_scheduler'):
        self.lr_scheduler.load_state_dict(self.resume_scheduler)
    if hasattr(self, 'resume_rng'):
        state = self.resume_rng
        random.setstate(state['python'])
        np.random.set_state(state['numpy'])
        torch.set_rng_state(state['torch'])
        if torch.cuda.is_available() and state['cuda']:
            torch.cuda.set_rng_state_all(state['cuda'])
    print('RECOVERY_RESTORED_EPOCH', self.epoch, 'learning_rates',
          [group['lr'] for group in self.optimizer.param_groups], flush=True)


def configure_loader(loader):
    """Configure before the first iterator; retain the existing sampler and collate."""
    if getattr(loader, '_iterator', None) is not None:
        raise RuntimeError('Cannot reconfigure an active DataLoader')
    if loader.training:
        assert loader.num_workers == 2
        loader.timeout = 1800
        # PyTorch blocks normal assignment after construction. No iterator or
        # worker exists here; preserve all original sampling/worker-init fields.
        object.__setattr__(loader, 'persistent_workers', True)
    else:
        loader.num_workers = 0
        loader.timeout = 0
        loader.prefetch_factor = None
        loader.multiprocessing_context = None
        object.__setattr__(loader, 'persistent_workers', False)
    return loader
