"""Full LasHeR (245) + RGBT234 (234) evaluation for Prototype-KL & ablations ep60 using the verified protocol."""
import argparse
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

VARIANTS = {
    'proto': {
        'exp_dir': 'training_runs/20261220_ss_proto',
        'ckpt_rel': 'full/checkpoints/rgbt_ss_proto_train/SEATrack_ep0060.pth.tar',
        'cfg_name': 'rgbt_ss_proto',
        'expected_mode': 'prototype',
        'expected_layers': [5, 7, 9],
        'label': 'ss_proto',
    },
    'mse': {
        'exp_dir': 'training_runs/20261224_ss_proto_mse',
        'ckpt_rel': 'full/checkpoints/rgbt_ss_proto_mse_train/SEATrack_ep0060.pth.tar',
        'cfg_name': 'rgbt_ss_proto_mse',
        'expected_mode': 'prototype_mse',
        'expected_layers': [5, 7, 9],
        'label': 'ss_proto_mse',
    },
    'alllayers': {
        'exp_dir': 'training_runs/20261224_ss_proto_alllayers',
        'ckpt_rel': 'full/checkpoints/rgbt_ss_proto_alllayers_train/SEATrack_ep0060.pth.tar',
        'cfg_name': 'rgbt_ss_proto_alllayers',
        'expected_mode': 'prototype',
        'expected_layers': [3, 5, 7, 9, 11],
        'label': 'ss_proto_alllayers',
    },
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--variant', required=True, choices=sorted(VARIANTS))
    args = parser.parse_args()
    spec_v = VARIANTS[args.variant]

    base = Path('/nas/liziyan103/seatrack')
    exp = base / spec_v['exp_dir']
    code = exp / 'code'
    out = exp / 'eval_ep60_20261228'
    out.mkdir(parents=True, exist_ok=True)
    lock = (out / 'lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    os.chdir(out)
    sys.path.insert(0, str(code))

    import numpy as np
    import torch
    from lib.test.utils import TrackerParams
    from lib.config.seatrack.config import cfg, update_config_from_file

    ck = exp / spec_v['ckpt_rel']
    assert ck.is_file(), f'Missing checkpoint: {ck}'
    meta = torch.load(str(ck), map_location='cpu')
    assert meta['epoch'] == 60 and meta['net'], f"Unexpected epoch: {meta.get('epoch')}"
    assert 'backbone.ss_cls_token' not in meta['net'], 'Unexpected ss_cls_token in prototype checkpoint'
    del meta

    digest = subprocess.check_output(['sha256sum', str(ck)]).decode().split()[0]
    manifest = out / 'checkpoint_used.json'
    record = dict(variant=args.variant, epoch=60, sha256=digest, checkpoint=str(ck))
    if manifest.exists():
        assert json.loads(manifest.read_text()) == record
    manifest.write_text(json.dumps(record, indent=2))
    print('CHECKPOINT_VERIFIED', record, flush=True)

    torch.set_num_threads(2)
    runnerpath = base / 'training_runs/20261123_register/eval_ep60_20261125/runner_snapshot.py'
    spec = importlib.util.spec_from_file_location('runner', runnerpath)
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)

    cfg_name = spec_v['cfg_name']
    update_config_from_file(str(code / f'experiments/seatrack/{cfg_name}.yaml'))
    assert cfg.MODEL.SS.ENABLED
    assert cfg.MODEL.SS.MODE == spec_v['expected_mode'], f"Mode mismatch: {cfg.MODEL.SS.MODE}"
    assert list(cfg.MODEL.SS.LAYERS) == spec_v['expected_layers'], f"Layers mismatch: {cfg.MODEL.SS.LAYERS}"
    assert not cfg.MODEL.REGISTER.ENABLED and not cfg.MODEL.FREQUENCY.ENABLED
    print('EVAL_CONFIG', args.variant, cfg.MODEL.SS, flush=True)

    def params(*_args):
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
    label = spec_v['label']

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
                name, str(data), ds, cfg_name, num_gpu=1, epoch=60,
                script_name='seatrack', variants=label, hmoe_rank='4', amglora_rank='8',
            )
            boxes = np.loadtxt(out / 'RGBT_workspace' / label / ds / (name + '.txt'))
            rgb, ir, gt, _ = runner.genConfig(str(data / name), ds)
            assert len(boxes) == len(rgb) == len(ir) == len(gt) and boxes.shape[1] == 4 and np.isfinite(boxes).all(), name
            if i == 1 or i % 10 == 0 or i == count:
                print('PROGRESS', args.variant, ds, i, count, flush=True)
        script = base / ('pairwise_ss_20261103/evaluate_lasher.py' if ds == 'LasHeR' else 'evaluate_rgbt234.py')
        for tag, results in [(label, out / 'RGBT_workspace' / label / ds), ('baseline', baseline / ds)]:
            subprocess.run(
                [sys.executable, str(script), '--data-root' if ds == 'LasHeR' else '--dataset',
                 str(data), '--results', str(results), '--output', str(out / f'{ds}_{tag}.json')],
                check=True,
            )

    (out / 'status').write_text('COMPLETE\n')
    print(f'SS_PROTO_EVAL_COMPLETE {args.variant}', flush=True)


if __name__ == '__main__':
    main()
