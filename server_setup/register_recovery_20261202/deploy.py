"""Upload isolated recovery, run tests, and start two finite training workers."""
from pathlib import Path
import subprocess
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parent
REMOTE = '/nas/liziyan103/seatrack/training_runs/20261202_register_recovery'
PYTHON = '/nas/liziyan103/anaconda3/envs/seatrack/bin/python'
SSH = ['/Users/lzy/.local/bin/nwpu-ssh','-o','BatchMode=yes']


def main():
    with tempfile.TemporaryFile() as bundle:
        with tarfile.open(fileobj=bundle,mode='w') as archive:
            for file in list(ROOT.glob('*.py'))+[ROOT/'README.md']:
                if file.name != 'deploy.py':
                    archive.add(file,arcname=file.name)
            archive.add(ROOT.parent/'training_monitor.py',arcname='training_monitor.py')
        bundle.seek(0)
        subprocess.run(SSH+[f'mkdir {REMOTE} && tar -xf - -C {REMOTE}'],stdin=bundle,check=True)
    subprocess.run(SSH+[f'{PYTHON} {REMOTE}/prepare.py'],check=True)
    # Expanded snapshot includes all original register/SS/frequency tests too.
    subprocess.run(SSH+[f'cd {REMOTE}/attn/code && CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 '
        f'{PYTHON} -m unittest discover -s tests -v > {REMOTE}/tests.log 2>&1'],check=True)
    subprocess.run(SSH+[f'tmux new-session -d -s register_recovery_dispatch_20261202 '
        f'"{PYTHON} -u {REMOTE}/run_jobs.py > {REMOTE}/dispatch.log 2>&1"'],check=True)
    print('RECOVERY_DEPLOYED_AND_DISPATCHED',flush=True)


if __name__ == '__main__':
    main()
