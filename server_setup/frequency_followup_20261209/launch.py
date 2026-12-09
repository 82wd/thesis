"""One-shot launcher: choose shared GPU, smoke, then formal fixed-crop diagnosis."""
import json
import os
from pathlib import Path
import subprocess

ROOT = Path('/nas/liziyan103/seatrack')
HERE = ROOT/'evaluation_runs/frequency_followup_20261209'
PYTHON = ROOT.parent/'anaconda3/envs/seatrack/bin/python'
CODE = ROOT/'training_runs/20261202_register_recovery/l6/code'
MANIFEST = ROOT/'SEATrack/RGBT_workspace/self_rgbt_ep0060/checkpoint_used.json'
DATA = ROOT/'datasets/lasher/trainingset'


def main():
    # Never reuse an existing smoke/formal output or start duplicate launchers.
    with (HERE/'launch.lock').open('x') as f:
        f.write(str(os.getpid()))
    raw = subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.free,memory.total',
                                   '--format=csv,noheader,nounits'], text=True)
    cards = [list(map(int, line.split(','))) for line in raw.strip().splitlines()]
    available = [c for c in cards if c[1] >= 6500]
    if not available:
        (HERE/'launch_status.json').write_text(json.dumps({'state':'BLOCKED_NO_GPU','cards':cards}))
        raise RuntimeError('No GPU with >=6500 MiB free; no automatic retries')
    gpu = max(available,key=lambda c:c[1])[0]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS='2', MKL_NUM_THREADS='2')
    with (HERE/'tests.log').open('x') as log:
        subprocess.run([str(PYTHON),str(HERE/'test_followup.py')],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    for stage, extra in [('smoke',['--sequences','4','--frames','1','--smoke']),
                         ('formal',['--sequences','24','--frames','8'])]:
        (HERE/'launch_status.json').write_text(json.dumps({'state':stage.upper(),'gpu':gpu}))
        command = [str(PYTHON),'-u',str(HERE/'run.py'),'--code',str(CODE),
                   '--manifest',str(MANIFEST),'--data',str(DATA),'--output',str(HERE/stage)] + extra
        with (HERE/f'{stage}.log').open('x') as log:
            result = subprocess.run(command,env=env,stdout=log,stderr=subprocess.STDOUT)
        if result.returncode:
            (HERE/'launch_status.json').write_text(json.dumps({'state':'FAILED','stage':stage,'gpu':gpu}))
            raise RuntimeError(f'{stage} failed: exit {result.returncode}')
        summary = json.loads((HERE/stage/'summary.json').read_text())
        assert summary['max_identity_error'] == 0 and summary['samples'] > 0
    (HERE/'launch_status.json').write_text(json.dumps({'state':'COMPLETE','gpu':gpu}))


if __name__ == '__main__':
    main()
