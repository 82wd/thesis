"""One finite smoke+full sequence per job, with cooperative GPU selection."""
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
PYTHON = '/nas/liziyan103/anaconda3/envs/seatrack/bin/python'


def status(job, message):
    line = datetime.now(timezone.utc).isoformat()+' '+message
    (ROOT/job/'status').write_text(line+'\n')
    print(job, line, flush=True)


def available():
    rows = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.free,utilization.gpu',
                                    '--format=csv,noheader,nounits'], text=True).splitlines()
    candidates = [(int(util), -int(free), index) for row in rows
                  for index, free, util in [[s.strip() for s in row.split(',')]] if int(free)>=10000]
    return [index for _,_,index in sorted(candidates)]


def worker(job, gpu):
    root = ROOT/job
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, LOCAL_RANK='-1', OMP_NUM_THREADS='2',
               MKL_NUM_THREADS='2', PYTHONUNBUFFERED='1')
    try:
        for smoke in [True, False]:
            status(job, ('SMOKE' if smoke else 'TRAINING')+' GPU='+gpu)
            command = [PYTHON, str(ROOT/'train.py'), '--job', job]+(['--smoke'] if smoke else [])
            with (root/('smoke.log' if smoke else 'train.log')).open('x') as output:
                subprocess.run(command, env=env, stdout=output, stderr=subprocess.STDOUT, check=True)
            if smoke:
                report = json.loads((root/'smoke_result.json').read_text())
                assert report['nonvalidation_checkpoint_restore'] and report['register_max_update']>0
        assert list((root/'full/checkpoints').rglob('*ep0060.pth.tar'))
        status(job, 'TRAIN_COMPLETE GPU='+gpu)
    except Exception as error:
        status(job, 'FAILED '+repr(error))
        raise


def main():
    if len(sys.argv)>1:
        worker(sys.argv[1], sys.argv[2])
        return
    with (ROOT/'launcher.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        assigned = set()
        for job in ['l6','attn']:
            status(job, 'WAITING_GPU sharing_allowed=True min_free_mib=10000')
            while True:
                cards = available()
                preferred = [card for card in cards if card not in assigned]
                if preferred or cards:
                    gpu = (preferred or cards)[0]
                    time.sleep(5)
                    if gpu in available():
                        break
                time.sleep(30)
            assigned.add(gpu)
            (ROOT/job/'gpu.json').write_text(json.dumps(dict(gpu=int(gpu))))
            session = 'register_recovery_'+job+'_20261202'
            subprocess.run(['tmux','new-session','-d','-s',session,'-n','train',
                f'{PYTHON} -u {ROOT}/run_jobs.py {job} {gpu} > {ROOT}/{job}/launcher.log 2>&1'],check=True)
            config = json.loads((ROOT/job/'control.json').read_text())['config']+'_recovery'
            subprocess.run(['tmux','new-window','-t',session,'-n','progress',
                f'python3 {ROOT}/training_monitor.py --root {ROOT/job} --run-dir {ROOT/job} '
                f'--log {ROOT/job}/train.log --config {config} --epochs 60 --session {session} '
                f'--gpu {gpu} --interval 10 --stale-seconds 600'],check=True)


if __name__ == '__main__':
    main()
