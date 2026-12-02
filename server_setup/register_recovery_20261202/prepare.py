"""Create new recovery outputs without touching either failed experiment."""
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil

import yaml

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    assert not (ROOT/'manifest.json').exists()
    manifest = dict(created_utc=datetime.now(timezone.utc).isoformat(), jobs={})
    for job, source_name, name in [
        ('l6', '20261130_register_l6', 'rgbt_register_l6'),
        ('attn', '20261201_register_attn', 'rgbt_register_l6_attn')]:
        source = BASE/source_name
        assert 'FAILED' in (source/'status').read_text()
        root = ROOT/job
        root.mkdir(exist_ok=False)
        shutil.copytree(source/'code', root/'code', symlinks=True,
                        ignore=shutil.ignore_patterns('__pycache__', '*.pyc', '.git'))
        code = root/'code'
        admin = code/'lib/train/admin/local.py'
        admin.write_text(admin.read_text().replace(str(source), str(root)))
        original = yaml.safe_load((code/f'experiments/seatrack/{name}.yaml').read_text())
        assert original['TRAIN']['EPOCH'] == 60 and original['TRAIN']['BATCH_SIZE'] == 4
        assert original['DATA']['TRAIN']['SAMPLE_PER_EPOCH'] == 60000
        assert original['DATA']['VAL']['SAMPLE_PER_EPOCH'] == 60000
        config = deepcopy(original)
        config['TRAIN']['SAVE_EPOCH_INTERVAL'] = 1
        (code/f'experiments/seatrack/{name}_recovery.yaml').write_text(yaml.safe_dump(config, sort_keys=False))
        smoke = deepcopy(config)
        smoke['TRAIN'].update(EPOCH=2, PRINT_INTERVAL=1, VAL_EPOCH_INTERVAL=2)
        smoke['DATA']['TRAIN']['SAMPLE_PER_EPOCH'] = 64
        smoke['DATA']['VAL']['SAMPLE_PER_EPOCH'] = 16
        (code/f'experiments/seatrack/{name}_recovery_smoke.yaml').write_text(yaml.safe_dump(smoke, sort_keys=False))
        dataset = code/'lib/train/dataset/lasher.py'
        source_dataset_sha = sha(dataset)
        shutil.copy2(ROOT/'recovery_cache.py', dataset.parent/'recovery_cache.py')
        with dataset.open('a') as output:
            output.write('\nfrom .recovery_cache import install_lasher_cache\ninstall_lasher_cache(LasHeR)\n')
        shutil.copy2(ROOT/'test_recovery.py', code/'tests/test_recovery.py')
        # Tests import the exact canonical checkpoint implementation used at runtime.
        shutil.copy2(ROOT/'recovery_runtime.py', code/'recovery_runtime.py')
        resume = str(source/'full/checkpoints/rgbt_register_l6/SEATrack_ep0015.pth.tar') if job == 'l6' else None
        if resume:
            assert Path(resume).stat().st_size > 0
        else:
            assert not list((source/'full/checkpoints').rglob('*.pth.tar'))
        control = dict(job=job, config=name, source=str(source), resume_from=resume,
                       target_epochs=60, effective_batch=32, seed=0)
        (root/'control.json').write_text(json.dumps(control, indent=2))
        hashes = {}
        for relative in ['lib/models/seatrack/vit_ci.py', 'lib/models/layers/attn.py',
                         'lib/models/layers/attn_blocks.py', 'lib/train/base_functions.py',
                         'lib/train/trainers/accumulation.py', 'lib/train/trainers/ltr_trainer.py']:
            assert sha(code/relative) == sha(source/'code'/relative)
            hashes[relative] = sha(code/relative)
        manifest['jobs'][job] = dict(**control, unchanged_source_sha256=hashes,
            dataset_before=source_dataset_sha, dataset_after=sha(dataset),
            save_interval=1, train_workers=2, persistent_workers=True,
            train_timeout=1800, val_workers=0, val_timeout=0,
            cache='/tmp/seatrack_liziyan103_register_cache_20261202',cache_limit_bytes=8*1024**3)
        (root/'status').write_text('PREPARED\n')
    manifest['payload_sha256'] = {p.name:sha(p) for p in ROOT.glob('*.py')}
    (ROOT/'manifest.json').write_text(json.dumps(manifest, indent=2))
    print('RECOVERY_PREPARED', flush=True)


if __name__ == '__main__':
    main()
