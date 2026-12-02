"""Wait for an idle GPU; avoid shadowing Python's standard-library queue module."""
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parent
PYTHON = '/nas/liziyan103/anaconda3/envs/seatrack/bin/python'
CONFIG = 'rgbt_register_l6_attn'


def status(message):
    line = datetime.now(timezone.utc).isoformat()+' '+message
    (ROOT/'status').write_text(line+'\n')
    print(line, flush=True)


def eligible_gpus():
    rows = subprocess.check_output([
        'nvidia-smi', '--query-gpu=index,uuid,memory.free,utilization.gpu',
        '--format=csv,noheader,nounits'], text=True).splitlines()
    # User permits sharing GPUs. Reserve headroom above our 28%-of-card allocator cap.
    candidates = [(int(free), -int(util), index) for row in rows
                  for index, uuid, free, util in [[v.strip() for v in row.split(',')]]
                  if int(free) >= 10000]
    return [index for _, _, index in sorted(candidates, reverse=True)]


def run_training(gpu, smoke):
    logfile = ROOT/('smoke.log' if smoke else 'train.log')
    stage = 'smoke' if smoke else 'full'
    assert not (ROOT/stage).exists(), 'Refuse to reuse an existing output directory'
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, LOCAL_RANK='-1',
               OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', PYTHONUNBUFFERED='1')
    command = [PYTHON, str(ROOT/'train.py')] + (['--smoke'] if smoke else [])
    with logfile.open('x') as output:
        subprocess.run(command, cwd=ROOT, env=env, stdout=output,
                       stderr=subprocess.STDOUT, check=True)
    log = logfile.read_text(errors='replace')
    marker = 'REGISTER_SMOKE_COMPLETE' if smoke else 'REGISTER_TRAIN_COMPLETE'
    epoch = 1 if smoke else 60
    checkpoints = list((ROOT/stage/'checkpoints').rglob(f'*ep{epoch:04d}.pth.tar'))
    assert marker in log and 'Finished training!' in log
    assert any(p.stat().st_size > 0 for p in checkpoints), 'Missing final checkpoint'
    if smoke:
        report = json.loads((ROOT/'smoke_result.json').read_text())
        assert report['register_max_update'] > 0 and report['insert_layer'] == 6
        assert all(value > 0 for value in report['pretrained_and_register_max_updates'].values())
        assert all(value == 0 for value in report['frozen_max_updates'].values())


def main():
    with (ROOT/'queue.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            status('WAITING_GPU; sharing allowed, >=10000MiB free, prefer most free memory')
            while True:
                available = eligible_gpus()
                if available:
                    gpu = available[0]
                    time.sleep(10)
                    if gpu in eligible_gpus():
                        break
                time.sleep(30)
            (ROOT/'gpu.json').write_text(json.dumps(dict(gpu=int(gpu),
                claimed_utc=datetime.now(timezone.utc).isoformat()), indent=2))
            # Dashboard starts only after the actual GPU has been selected.
            subprocess.run(['tmux', 'new-window', '-t', 'register_attn_20261201',
                            '-n', 'progress',
                            f'python3 {ROOT}/training_monitor.py --root {ROOT} '
                            f'--run-dir {ROOT} --log {ROOT}/train.log --config {CONFIG} '
                            f'--epochs 60 --session register_attn_20261201 --gpu {gpu} '
                            '--interval 10 --stale-seconds 300'], check=True)
            status(f'SMOKE GPU={gpu}')
            run_training(gpu, True)
            # Recheck headroom between smoke and full, including other users' allocations.
            while gpu not in eligible_gpus():
                status(f'WAITING_GPU_AFTER_SMOKE GPU={gpu}')
                time.sleep(30)
            status(f'TRAINING GPU={gpu}')
            run_training(gpu, False)
            status(f'TRAIN_COMPLETE GPU={gpu}; full benchmark pending')
        except Exception as exc:
            status('FAILED '+repr(exc))
            raise


if __name__ == '__main__':
    main()
