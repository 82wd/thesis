from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import torch

from lib.train.dataset.recovery_cache import ImageCache, install_lasher_cache
from lib.models.layers.attn import MergedLinear
from lib.train.trainers.base_trainer import BaseTrainer
from recovery_runtime import canonical_save, finish_restore, configure_loader


class TinyNet(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = MergedLinear(8,24,r=2,enable_lora=[False,True,True],bias=True)
        self.qkv.weight.requires_grad_(True)

    def forward(self,x):
        return self.qkv(x)


class RecoveryTests(unittest.TestCase):
    def test_loader_persists_workers_across_two_epochs(self):
        loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(torch.arange(8)),
                                            batch_size=2, num_workers=2,
                                            multiprocessing_context='spawn')
        loader.training = True
        configure_loader(loader)
        try:
            first = [batch[0].tolist() for batch in loader]
            workers = [worker.pid for worker in loader._iterator._workers]
            second = [batch[0].tolist() for batch in loader]
            self.assertEqual(first, second)
            self.assertEqual(workers, [worker.pid for worker in loader._iterator._workers])
            with self.assertRaises(RuntimeError):
                configure_loader(loader)
        finally:
            if loader._iterator is not None:
                loader._iterator._shutdown_workers()
        validation = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(torch.arange(4)),
                                                num_workers=2, multiprocessing_context='spawn')
        validation.training = False
        configure_loader(validation)
        self.assertEqual(sum(batch[0].numel() for batch in validation), 4)
        self.assertIsNone(validation.multiprocessing_context)

    def test_cache_exact_bytes_and_hit_without_source_access(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            source=root/'original.jpg'
            source.write_bytes(bytes(range(256))*4)
            cache=ImageCache(root/'cache',limit=8192,min_free=0)
            target=Path(cache.path(source))
            self.assertEqual(target.read_bytes(),source.read_bytes())
            source.unlink()
            self.assertEqual(Path(cache.path(source)),target)

    def test_cache_concurrency_budget_and_copy_failure(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            source=root/'a.jpg';source.write_bytes(b'x'*256)
            cache=ImageCache(root/'cache',limit=4096,min_free=0)
            with ThreadPoolExecutor(max_workers=4) as pool:
                targets=list(pool.map(lambda _:cache.path(source),range(8)))
            self.assertTrue(all(Path(p).read_bytes()==b'x'*256 for p in targets))
            self.assertLessEqual(int((cache.root/'reserved_bytes').read_text()),4096)
            small=ImageCache(root/'small',limit=32,min_free=0)
            self.assertEqual(small.path(source),str(source))
            broken=ImageCache(root/'broken',limit=4096,min_free=0)
            with patch('lib.train.dataset.recovery_cache.shutil.copyfileobj',side_effect=IOError('test')):
                with self.assertRaises(IOError):broken.path(source)
            self.assertEqual(int((broken.root/'reserved_bytes').read_text()),0)
            self.assertFalse(list(broken.root.glob('*.partial')))

    def test_annotations_cached_and_return_values_are_independent(self):
        class Dataset:
            calls=0
            def get_sequence_info(self,index):
                self.calls+=1
                return dict(bbox=torch.tensor([float(index)]),visible=torch.tensor([True]))
            def _get_frame_path(self,sequence,frame):
                return '', ''
        install_lasher_cache(Dataset)
        data=Dataset()
        a=data.get_sequence_info(2);a['bbox'].add_(100)
        b=data.get_sequence_info(2)
        self.assertEqual(data.calls,1)
        self.assertEqual(b['bbox'].item(),2)

    def test_nonvalidation_checkpoint_is_merged_and_resumes_optimizer(self):
        torch.manual_seed(42)
        torch.set_num_threads(1)
        x=torch.randn(2,4,8)
        model=TinyNet().train()
        optimizer=torch.optim.AdamW(model.parameters(),lr=1e-3)
        scheduler=torch.optim.lr_scheduler.StepLR(optimizer,48)
        def step(net,opt):
            opt.zero_grad();net(x).square().mean().backward();opt.step()
        step(model,optimizer)
        scheduler.step()
        with tempfile.TemporaryDirectory() as folder:
            def trainer(net,opt,sched):
                value=BaseTrainer.__new__(BaseTrainer)
                value.actor=SimpleNamespace(net=net)
                value.optimizer=opt;value.lr_scheduler=sched;value.stats={}
                value.settings=SimpleNamespace(project_path='tiny')
                value._checkpoint_dir=folder;value.epoch=1;value.loaders=[]
                return value
            original=trainer(model,optimizer,scheduler)
            path=canonical_save(original)
            self.assertTrue(model.training)
            self.assertFalse(model.qkv.merged)
            saved=torch.load(path,map_location='cpu',weights_only=False)
            self.assertTrue(saved['lora_merged'])
            restored=TinyNet()
            opt=torch.optim.AdamW(restored.parameters(),lr=1e-3)
            sched=torch.optim.lr_scheduler.StepLR(opt,48)
            copy=trainer(restored,opt,sched)
            BaseTrainer.load_checkpoint(copy,checkpoint=str(path))
            finish_restore(copy)
            self.assertEqual(copy.epoch,1)
            self.assertFalse(restored.qkv.merged)
            torch.testing.assert_close(restored(x),model(x),rtol=1e-5,atol=2e-6)
            step(model,optimizer);step(restored,opt)
            for a,b in zip(model.parameters(),restored.parameters()):
                torch.testing.assert_close(a,b,rtol=1e-5,atol=2e-6)


if __name__=='__main__':unittest.main()
