"""Create a fresh layer-six run from the completed layer-nine code snapshot."""
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil

import yaml


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    root = Path(__file__).resolve().parent
    source = root.parent/'20261123_register'
    code = root/'code'
    assert not code.exists() and not (root/'manifest.json').exists(), 'Already prepared'
    original = yaml.safe_load((source/'code/experiments/seatrack/rgbt_register.yaml').read_text())
    reg = original['MODEL']['REGISTER']
    assert reg == dict(ENABLED=True, NUM_TOKENS=4, INSERT_LAYER=9, GUIDANCE_SCALE=0.0)
    assert original['TRAIN']['PEFT'] and original['TRAIN']['EPOCH'] == 60
    assert original['TRAIN']['BATCH_SIZE'] == 4
    assert original['DATA']['TRAIN']['SAMPLE_PER_EPOCH'] == 60000
    assert original['DATA']['VAL']['SAMPLE_PER_EPOCH'] == 60000
    assert not original['MODEL']['SS']['ENABLED']
    assert not original['MODEL']['FREQUENCY']['ENABLED']
    assert original['TRAIN']['SS_WEIGHT'] == 0
    pretrain = Path(original['MODEL']['PRETRAIN_FILE'])
    assert pretrain.is_file() and 'OSTrack' in pretrain.name
    shutil.copytree(source/'code', code, symlinks=True,
                    ignore=shutil.ignore_patterns('__pycache__', '*.pyc', '.git'))
    admin = code/'lib/train/admin/local.py'
    admin.write_text(admin.read_text().replace(str(source), str(root)))

    config = deepcopy(original)
    config['MODEL']['REGISTER']['INSERT_LAYER'] = 6
    # Require the uploaded canonical configuration to match the old budget too.
    local = yaml.safe_load((root/'rgbt_register_l6.yaml').read_text())
    local['MODEL']['PRETRAIN_FILE'] = str(pretrain)
    local['TRAIN'].update(BATCH_SIZE=4, NUM_WORKER=2, PRINT_INTERVAL=80, SAVE_EPOCH_INTERVAL=5)
    assert local == config, 'Unexpected changes beyond insertion depth'
    for suffix, scale in [('', 0.0), ('_guidance', 1.0)]:
        variant = deepcopy(config)
        variant['MODEL']['REGISTER']['GUIDANCE_SCALE'] = scale
        (code/f'experiments/seatrack/rgbt_register_l6{suffix}.yaml').write_text(
            yaml.safe_dump(variant, sort_keys=False))
    smoke = deepcopy(config)
    smoke['TRAIN'].update(EPOCH=1, PRINT_INTERVAL=1, VAL_EPOCH_INTERVAL=1, SAVE_EPOCH_INTERVAL=1)
    smoke['DATA']['TRAIN']['SAMPLE_PER_EPOCH'] = 64
    smoke['DATA']['VAL']['SAMPLE_PER_EPOCH'] = 16
    (code/'experiments/seatrack/rgbt_register_l6_smoke.yaml').write_text(
        yaml.safe_dump(smoke, sort_keys=False))
    shutil.copy2(root/'test_register_insertion.py', code/'tests/test_register_insertion.py')
    # Capture unchanged model/optimizer/data/trainer provenance before any execution.
    inherited = {}
    for rel in ['lib/models/seatrack/vit_ci.py', 'lib/models/layers/attn_blocks.py',
                'lib/models/layers/attn.py', 'lib/train/base_functions.py',
                'lib/train/dataset/lasher.py', 'lib/train/trainers/accumulation.py',
                'lib/train/trainers/ltr_trainer.py']:
        assert sha(source/'code'/rel) == sha(code/rel)
        inherited[rel] = sha(code/rel)
    data = Path('/nas/liziyan103/seatrack/datasets/lasher/trainingset')
    for split in ['train', 'val']:
        names = (code/f'lib/train/data_specs/lasher_{split}.txt').read_text().splitlines()
        assert all((data/name/'visible.txt').is_file() for name in names)
    old_manifest = json.loads((source/'manifest.json').read_text())
    pretrain_hash = sha(pretrain)
    assert pretrain_hash == old_manifest['pretrain_sha256']
    manifest = dict(created_utc=datetime.now(timezone.utc).isoformat(), source=str(source),
                    purpose='INSERT_LAYER 9 to 6 only; original PEFT and training budget',
                    config='rgbt_register_l6', insert_layer=6, num_registers=4,
                    microbatch=4, accumulation_steps=8, effective_batch=32,
                    train_samples=60000, val_samples=60000, epochs=60, seed=0,
                    updates_per_epoch=1875, pretrain=str(pretrain),
                    pretrain_sha256=pretrain_hash, inherited_sha256=inherited,
                    config_sha256=sha(code/'experiments/seatrack/rgbt_register_l6.yaml'),
                    payload_sha256={p.name: sha(p) for p in root.iterdir() if p.is_file()})
    (root/'manifest.json').write_text(json.dumps(manifest, indent=2))
    (root/'status').write_text('PREPARED\n')
    print('PREPARED', root, flush=True)


if __name__ == '__main__':
    main()
