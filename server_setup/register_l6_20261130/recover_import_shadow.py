"""Preserve failed startup evidence, fix the queue name, preflight, and requeue."""
from pathlib import Path
import shlex
import subprocess
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parent
REMOTE = '/nas/liziyan103/seatrack/training_runs/20261130_register_l6'
PYTHON = '/nas/liziyan103/anaconda3/envs/seatrack/bin/python'
SSH = ['/Users/lzy/.local/bin/nwpu-ssh', '-o', 'BatchMode=yes']


def remote(command):
    subprocess.run(SSH+[command], check=True)


def main():
    staging = REMOTE+'/recovery_payload_importfix'
    with tempfile.TemporaryFile() as bundle:
        with tarfile.open(fileobj=bundle, mode='w') as archive:
            for name in ['train.py', 'run_queue.py']:
                archive.add(ROOT/name, arcname=name)
        bundle.seek(0)
        subprocess.run(SSH+[f'mkdir {staging} && tar -xf - -C {staging}'],
                       stdin=bundle, check=True)
    repair = r'''
from pathlib import Path
from datetime import datetime, timezone
import fcntl, hashlib, json, shutil, subprocess
r = Path('/nas/liziyan103/seatrack/training_runs/20261130_register_l6')
with (r/'queue.lock').open('a') as lock:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    assert (r/'status').read_text().find('FAILED') >= 0
    assert not (r/'smoke').exists() and not (r/'full').exists()
    processes = subprocess.check_output(['ps','-u','liziyan103','-o','args='], text=True)
    assert not any(line.startswith('/nas/liziyan103/anaconda3/envs/seatrack/bin/python ')
                   and str(r/'train.py') in line for line in processes.splitlines())
    archive = r/'attempt1_import_shadow'
    archive.mkdir(exist_ok=False)
    for name in ['queue.py', 'queue.log', 'smoke.log', 'status', 'gpu.json', 'train.py']:
        p = r/name
        if p.exists(): p.rename(archive/name)
    shutil.copy2(r/'manifest.json', archive/'manifest.json')
    for name in ['train.py', 'run_queue.py']:
        shutil.copy2(r/'recovery_payload_importfix'/name, r/name)
    assert not (r/'queue.py').exists()
    manifest = json.loads((r/'manifest.json').read_text())
    manifest['startup_recovery'] = dict(at_utc=datetime.now(timezone.utc).isoformat(),
        reason='queue.py shadowed stdlib queue; torch import failed before CUDA/data/training',
        archive=str(archive), source_changed=False, config_changed=False,
        runners_sha256={name:hashlib.sha256((r/name).read_bytes()).hexdigest()
                        for name in ['train.py','run_queue.py']})
    (r/'manifest.json').write_text(json.dumps(manifest, indent=2))
    (r/'status').write_text('IMPORT_PREFLIGHT_PENDING\n')
print('FAILED_STARTUP_ARCHIVED_AND_RENAMED', flush=True)
'''
    remote(PYTHON+' -c '+shlex.quote(repair))
    remote(f'cd {REMOTE} && CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 '
           f'{PYTHON} {REMOTE}/train.py --preflight > {REMOTE}/recovery_preflight.log 2>&1')
    launch = r'''
from pathlib import Path
import subprocess
r=Path('/nas/liziyan103/seatrack/training_runs/20261130_register_l6')
assert 'REGISTER_IMPORT_PREFLIGHT_OK' in (r/'recovery_preflight.log').read_text()
session='register_l6_20261130'
windows=subprocess.check_output(['tmux','list-windows','-t',session,'-F','#{window_name}'],text=True).splitlines()
if 'progress' in windows:
    subprocess.run(['tmux','rename-window','-t',session+':progress','progress_attempt1'],check=True)
subprocess.run(['tmux','new-window','-d','-t',session,'-n','retry_launcher',
    f'/nas/liziyan103/anaconda3/envs/seatrack/bin/python -u {r}/run_queue.py > {r}/queue.log 2>&1'],check=True)
if 'progress' in windows:
    # This is only our failed attempt's read-only dashboard; no training is running there.
    subprocess.run(['tmux','kill-window','-t',session+':progress_attempt1'],check=True)
print('IMPORT_PREFLIGHT_PASSED_AND_REQUEUED', flush=True)
print((r/'recovery_preflight.log').read_text(), flush=True)
'''
    remote(PYTHON+' -c '+shlex.quote(launch))


if __name__ == '__main__':
    main()
