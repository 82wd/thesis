"""Fresh expanded-attention run; preserve the running layer-six PEFT experiment."""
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
    source = root.parent/'20261130_register_l6'
    code = root/'code'
    assert not code.exists() and not (root/'manifest.json').exists(), 'Already prepared'
    old = yaml.safe_load((source/'code/experiments/seatrack/rgbt_register_l6.yaml').read_text())
    assert old['MODEL']['REGISTER'] == dict(ENABLED=True, NUM_TOKENS=4,
                                          INSERT_LAYER=6, GUIDANCE_SCALE=0.0)
    assert old['TRAIN']['PEFT'] and old['TRAIN']['EPOCH'] == 60
    assert old['TRAIN']['BATCH_SIZE'] == 4
    assert old['TRAIN']['LR'] == 4e-4
    assert old['DATA']['TRAIN']['SAMPLE_PER_EPOCH'] == 60000
    assert old['DATA']['VAL']['SAMPLE_PER_EPOCH'] == 60000
    assert not old['MODEL']['SS']['ENABLED'] and not old['MODEL']['FREQUENCY']['ENABLED']
    pretrain = Path(old['MODEL']['PRETRAIN_FILE'])
    assert pretrain.is_file() and 'OSTrack' in pretrain.name
    shutil.copytree(source/'code', code, symlinks=True,
                    ignore=shutil.ignore_patterns('__pycache__', '*.pyc', '.git'))
    admin = code/'lib/train/admin/local.py'
    admin.write_text(admin.read_text().replace(str(source), str(root)))

    config = deepcopy(old)
    config['TRAIN']['ATTENTION_FINETUNE'] = dict(ENABLED=True, START_LAYER=6, LR_MULTIPLIER=0.1)
    local = yaml.safe_load((root/'rgbt_register_l6_attn.yaml').read_text())
    local['MODEL']['PRETRAIN_FILE'] = str(pretrain)
    local['TRAIN'].update(BATCH_SIZE=4, NUM_WORKER=2, PRINT_INTERVAL=80, SAVE_EPOCH_INTERVAL=5)
    assert local == config, 'Unexpected changes beyond training scope and its learning rate'
    changed = {}
    for name, relative in [('config.py', 'lib/config/seatrack/config.py'),
                           ('base_functions.py', 'lib/train/base_functions.py')]:
        changed[relative] = dict(before=sha(code/relative), after=sha(root/name))
        shutil.copy2(root/name, code/relative)
    for test in ['test_register_attention_finetune.py', 'test_register_insertion.py']:
        shutil.copy2(root/test, code/'tests'/test)
    for suffix, scale in [('', 0.0), ('_guidance', 1.0)]:
        variant = deepcopy(config)
        variant['MODEL']['REGISTER']['GUIDANCE_SCALE'] = scale
        (code/f'experiments/seatrack/rgbt_register_l6_attn{suffix}.yaml').write_text(
            yaml.safe_dump(variant, sort_keys=False))
    smoke = deepcopy(config)
    smoke['TRAIN'].update(EPOCH=1, PRINT_INTERVAL=1, VAL_EPOCH_INTERVAL=1, SAVE_EPOCH_INTERVAL=1)
    smoke['DATA']['TRAIN']['SAMPLE_PER_EPOCH'] = 64
    smoke['DATA']['VAL']['SAMPLE_PER_EPOCH'] = 16
    (code/'experiments/seatrack/rgbt_register_l6_attn_smoke.yaml').write_text(
        yaml.safe_dump(smoke, sort_keys=False))
    inherited = {}
    for relative in ['lib/models/seatrack/vit_ci.py', 'lib/models/layers/attn_blocks.py',
                     'lib/models/layers/attn.py', 'lib/train/dataset/lasher.py',
                     'lib/train/trainers/accumulation.py', 'lib/train/trainers/ltr_trainer.py',
                     'lib/train/trainers/base_trainer.py']:
        assert sha(source/'code'/relative) == sha(code/relative)
        inherited[relative] = sha(code/relative)
    source_manifest = json.loads((source/'manifest.json').read_text())
    assert sha(pretrain) == source_manifest['pretrain_sha256']
    data = Path('/nas/liziyan103/seatrack/datasets/lasher/trainingset')
    for split in ['train', 'val']:
        names = (code/f'lib/train/data_specs/lasher_{split}.txt').read_text().splitlines()
        assert all((data/name/'visible.txt').is_file() for name in names)
    manifest = dict(created_utc=datetime.now(timezone.utc).isoformat(), source=str(source),
        purpose='Register layer-six: additionally train blocks 6..11 qkv/proj/norm1 at 0.1x LR',
        config='rgbt_register_l6_attn', insert_layer=6, num_registers=4,
        attention_finetune=config['TRAIN']['ATTENTION_FINETUNE'],
        learning_rates=dict(peft=4e-4, pretrained_attention=4e-5),
        microbatch=4, accumulation_steps=8, effective_batch=32, train_samples=60000,
        val_samples=60000, epochs=60, seed=0, updates_per_epoch=1875,
        pretrain=str(pretrain), pretrain_sha256=source_manifest['pretrain_sha256'],
        changed_source_sha256=changed, inherited_sha256=inherited,
        config_sha256=sha(code/'experiments/seatrack/rgbt_register_l6_attn.yaml'),
        gpu_policy=dict(sharing_allowed=True, min_free_mib=10000,
                        per_process_memory_fraction=0.28),
        payload_sha256={p.name: sha(p) for p in root.iterdir() if p.is_file()})
    (root/'manifest.json').write_text(json.dumps(manifest, indent=2))
    (root/'status').write_text('PREPARED\n')
    print('PREPARED', root, flush=True)


if __name__ == '__main__':
    main()
