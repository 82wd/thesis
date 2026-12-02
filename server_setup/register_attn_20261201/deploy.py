"""Local entry: upload a fresh run, prepare/test it, then launch its GPU queue."""
from pathlib import Path
import subprocess
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[1]
REMOTE = '/nas/liziyan103/seatrack/training_runs/20261201_register_attn'
SSH = ['/Users/lzy/.local/bin/nwpu-ssh', '-o', 'BatchMode=yes']
PYTHON = '/nas/liziyan103/anaconda3/envs/seatrack/bin/python'


def main():
    files = {name: ROOT/name for name in ['prepare.py', 'train.py', 'run_queue.py', 'README.md']}
    files.update({
        'rgbt_register_l6_attn.yaml': PROJECT/'SEATrack-main/experiments/seatrack/rgbt_register_l6_attn.yaml',
        'config.py': PROJECT/'SEATrack-main/lib/config/seatrack/config.py',
        'base_functions.py': PROJECT/'SEATrack-main/lib/train/base_functions.py',
        'test_register_attention_finetune.py': PROJECT/'SEATrack-main/tests/test_register_attention_finetune.py',
        'test_register_insertion.py': PROJECT/'SEATrack-main/tests/test_register_insertion.py',
        'training_monitor.py': PROJECT/'server_setup/training_monitor.py',
    })
    with tempfile.TemporaryFile() as bundle:
        with tarfile.open(fileobj=bundle, mode='w') as archive:
            for name, path in files.items():
                archive.add(path, arcname=name)
        bundle.seek(0)
        # mkdir without -p intentionally refuses any existing experiment directory.
        subprocess.run(SSH+[f'mkdir {REMOTE} && tar -xf - -C {REMOTE}'],
                       stdin=bundle, check=True)
    subprocess.run(SSH+[f'{PYTHON} {REMOTE}/prepare.py'], check=True)
    subprocess.run(SSH+[f'CUDA_VISIBLE_DEVICES= {PYTHON} {REMOTE}/train.py --preflight'], check=True)
    test_command = (f'cd {REMOTE}/code && '
                    f'CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 '
                    f'{PYTHON} -m unittest discover -s tests -v '
                    f'> {REMOTE}/tests.log 2>&1')
    subprocess.run(SSH+[test_command], check=True)
    launch = (f'tmux new-session -d -s register_attn_20261201 '
              f'"{PYTHON} -u {REMOTE}/run_queue.py > {REMOTE}/queue.log 2>&1"')
    subprocess.run(SSH+[launch], check=True)
    subprocess.run(SSH+[f'cat {REMOTE}/status; tail -n 5 {REMOTE}/tests.log; '
                         'tmux list-windows -t register_attn_20261201'], check=True)


if __name__ == '__main__':
    main()
