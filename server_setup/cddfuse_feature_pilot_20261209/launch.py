"""Run tests, real smoke, then formal pilot once; halt on any failure."""
import json,os,subprocess,sys
from pathlib import Path
root=Path(__file__).resolve().parent
py=sys.executable
source='/nas/liziyan103/seatrack/evaluation_runs/frequency_diagnosis_20261209/formal'
code='/nas/liziyan103/seatrack/training_runs/20261202_register_recovery/l6/code'
env=dict(os.environ,CUDA_VISIBLE_DEVICES='5',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2')
def status(**kw):(root/'launch_status.json').write_text(json.dumps(kw,indent=2))
try:
    for name,cmd in [('tests',[py,'-m','unittest','test_module','-v']),('smoke',[py,str(root/'run.py'),'--source',source,'--code',code,'--output',str(root/'smoke'),'--smoke','--seeds','0','--warmup','1','--epochs','1']),('formal',[py,str(root/'run.py'),'--source',source,'--code',code,'--output',str(root/'formal')])]:
        status(state='RUNNING',stage=name)
        with (root/(name+'.log')).open('w') as f:
            process=subprocess.Popen(cmd,cwd=str(root),env=env,stdout=f,stderr=subprocess.STDOUT)
            status(state='RUNNING',stage=name,pid=process.pid)
            rc=process.wait()
        if rc:raise RuntimeError(f'{name} exited {rc}; inspect {name}.log')
    status(state='COMPLETE')
except Exception as e:
    status(state='FAILED',error=repr(e));raise
