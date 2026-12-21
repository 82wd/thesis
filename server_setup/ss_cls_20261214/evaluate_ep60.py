"""Full LasHeR + RGBT234 evaluation for Patch-to-CLS SS ep60 using the verified protocol."""
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

base = Path('/nas/liziyan103/seatrack')
exp = base / 'training_runs/20261214_ss_cls'
code = exp / 'code'
run = exp / 'full'
out = exp / 'eval_ep60_20261217'
out.mkdir(parents=True, exist_ok=True)
lock = (out / 'lock').open('a')
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
os.chdir(out)
sys.path.insert(0, str(code))

import numpy as np
import torch
from lib.test.utils import TrackerParams
from lib.config.seatrack.config import cfg, update_config_from_file

ck = run / 'checkpoints/rgbt_ss_cls_train/SEATrack_ep0060.pth.tar'
meta = torch.load(str(ck), map_location='cpu')
assert meta['epoch'] == 60 and meta['net']
assert 'backbone.ss_cls_token' in meta['net'], 'Missing ss_cls_token in ep60 checkpoint'
del meta

digest = subprocess.check_output(['sha256sum', str(ck)]).decode().split()[0]
manifest = out / 'checkpoint_used.json'
record = dict(epoch=60, sha256=digest, checkpoint=str(ck))
if manifest.exists():
    assert json.loads(manifest.read_text()) == record
manifest.write_text(json.dumps(record, indent=2))
print('CHECKPOINT_VERIFIED', record, flush=True)

torch.set_num_threads(2)
runnerpath = base / 'training_runs/20261123_register/eval_ep60_20261125/runner_snapshot.py'
spec = importlib.util.spec_from_file_location('runner', runnerpath)
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)

update_config_from_file(str(code / 'experiments/seatrack/rgbt_ss_cls.yaml'))
assert cfg.MODEL.SS.ENABLED and cfg.MODEL.SS.MODE == 'cls' and cfg.MODEL.SS.CLS_INSERT_LAYER == 0
assert not cfg.MODEL.REGISTER.ENABLED and not cfg.MODEL.FREQUENCY.ENABLED
print('SS_CLS_CONFIG', cfg.MODEL.SS, flush=True)


def params(*args):
    p = TrackerParams()
    p.cfg, p.task, p.debug, p.save_all_boxes = cfg, 'rgbt', 0, False
    p.checkpoint = str(ck)
    for region in ['template', 'search']:
        for field in ['size', 'factor']:
            name = region + '_' + field
            setattr(p, name, getattr(cfg.TEST, name.upper()))
    return p


runner.rgbt_prompt_params.parameters = params
orig_savetxt = np.savetxt


def atomic(path, boxes):
    assert np.isfinite(boxes).all()
    orig_savetxt(path + '.tmp', boxes)
    os.replace(path + '.tmp', path)


runner.np.savetxt = atomic

for ds, folder, count in [('LasHeR', 'lasher/testingset', 245), ('RGBT234', 'rgbt234', 234)]:
    data = base / 'datasets' / folder
    old = 'self_rgbt_ep0060' + ('_rgbt234' if ds == 'RGBT234' else '')
    baseline = base / 'SEATrack/RGBT_workspace' / old
    assert json.loads((baseline / 'checkpoint_used.json').read_text())['sha256'] == \
        'e2547abb9c45b5b47601fae155ee3ede8e6946b6448f694ed34996b18e09da4d'
    names = sorted(p.name for p in data.iterdir() if p.is_dir())
    assert len(names) == count and set(names) == {p.stem for p in (baseline / ds).glob('*.txt')}
    for i, name in enumerate(names, 1):
        runner.run_sequence(
            name, str(data), ds, 'rgbt_ss_cls', num_gpu=1, epoch=60,
            script_name='seatrack', variants='ss_cls', hmoe_rank='4', amglora_rank='8',
        )
        boxes = np.loadtxt(out / 'RGBT_workspace/ss_cls' / ds / (name + '.txt'))
        rgb, ir, gt, _ = runner.genConfig(str(data / name), ds)
        assert len(boxes) == len(rgb) == len(ir) == len(gt) and boxes.shape[1] == 4 and np.isfinite(boxes).all(), name
        print('PROGRESS', ds, i, count, flush=True)
    script = base / ('pairwise_ss_20261103/evaluate_lasher.py' if ds == 'LasHeR' else 'evaluate_rgbt234.py')
    for label, results in [('ss_cls', out / 'RGBT_workspace/ss_cls' / ds), ('baseline', baseline / ds)]:
        subprocess.run(
            [sys.executable, str(script), '--data-root' if ds == 'LasHeR' else '--dataset',
             str(data), '--results', str(results), '--output', str(out / f'{ds}_{label}.json')],
            check=True,
        )

(out / 'status').write_text('COMPLETE\n')
print('SS_CLS_EVAL_COMPLETE', flush=True)
