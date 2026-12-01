"""Switch only this experiment's waiting launcher to memory-based GPU sharing."""
from pathlib import Path
import shlex
import subprocess

ROOT = Path(__file__).resolve().parent
REMOTE = '/nas/liziyan103/seatrack/training_runs/20261130_register_l6'
SSH = ['/Users/lzy/.local/bin/nwpu-ssh', '-o', 'BatchMode=yes']
PYTHON = '/nas/liziyan103/anaconda3/envs/seatrack/bin/python'


def main():
    with (ROOT/'run_queue.py').open('rb') as payload:
        subprocess.run(SSH+[f'test ! -e {REMOTE}/run_queue.shared.py && cat > {REMOTE}/run_queue.shared.py'],
                       stdin=payload, check=True)
    update = r'''
from pathlib import Path
from datetime import datetime, timezone
import fcntl, hashlib, json, os, signal, subprocess, time
r=Path('/nas/liziyan103/seatrack/training_runs/20261130_register_l6')
assert 'REGISTER_IMPORT_PREFLIGHT_OK' in (r/'recovery_preflight.log').read_text()
processes=subprocess.check_output(['ps','-u','liziyan103','-o','pid=,args='],text=True).splitlines()
queues=[line.split(None,1) for line in processes
        if line.split(None,1)[1].startswith('/nas/liziyan103/anaconda3/envs/seatrack/bin/python ')
        and line.rstrip().endswith(str(r/'run_queue.py'))]
assert len(queues)==1, queues
pid=int(queues[0][0])
# Freeze our waiting launcher before checking that it has not spawned training.
os.kill(pid, signal.SIGSTOP)
try:
    assert 'WAITING_GPU' in (r/'status').read_text()
    processes=subprocess.check_output(['ps','-u','liziyan103','-o','args='],text=True).splitlines()
    assert not any(line.startswith('/nas/liziyan103/anaconda3/envs/seatrack/bin/python ')
                   and str(r/'train.py') in line for line in processes)
except BaseException:
    os.kill(pid,signal.SIGCONT)
    raise
os.kill(pid,signal.SIGTERM)
os.kill(pid,signal.SIGCONT)
with (r/'queue.lock').open('a') as lock:
    for attempt in range(50):
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            break
        except BlockingIOError:
            time.sleep(0.1)
    else:
        raise RuntimeError('Previous waiting launcher did not release its lock')
    archive=r/'policy_before_sharing'
    archive.mkdir(exist_ok=False)
    for name in ['run_queue.py','queue.log','status']:
        (r/name).rename(archive/name)
    (r/'run_queue.shared.py').rename(r/'run_queue.py')
    manifest=json.loads((r/'manifest.json').read_text())
    manifest['gpu_policy_update']=dict(at_utc=datetime.now(timezone.utc).isoformat(),
        user_authorized_sharing=True,min_free_mib=10000,prefer='most free memory, utilization tie break',
        per_process_memory_fraction=0.28,excluded_other_processes=False,
        runner_sha256=hashlib.sha256((r/'run_queue.py').read_bytes()).hexdigest())
    (r/'manifest.json').write_text(json.dumps(manifest,indent=2))
    (r/'status').write_text('SHARED_GPU_QUEUE_RESTARTING\n')
session='register_l6_20261130'
command=f'/nas/liziyan103/anaconda3/envs/seatrack/bin/python -u {r}/run_queue.py > {r}/queue.log 2>&1'
exists=subprocess.run(['tmux','has-session','-t',session],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL).returncode==0
launch=['tmux','new-window','-d','-t',session,'-n','shared_launcher',command] if exists else [
    'tmux','new-session','-d','-s',session,'-n','shared_launcher',command]
subprocess.run(launch,check=True)
print('SHARED_GPU_QUEUE_STARTED; min_free_mib=10000; allocator cap=28%',flush=True)
'''
    subprocess.run(SSH+[PYTHON+' -c '+shlex.quote(update)], check=True)


if __name__ == '__main__':
    main()
