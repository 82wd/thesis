"""Wait for this CPU test process, then launch once only after all tests pass."""
from datetime import datetime, timezone
import fcntl
import json
import re
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
PYTHON = '/nas/liziyan103/anaconda3/envs/seatrack/bin/python'


def record(state, **extra):
    report = dict(state=state, checked_utc=datetime.now(timezone.utc).isoformat(), **extra)
    (ROOT/'continuation_status.json').write_text(json.dumps(report, indent=2))
    print(report, flush=True)


def main():
    pid = int(sys.argv[1])
    process = Path('/proc')/str(pid)
    with (ROOT/'continuation.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        identity = (process/'stat').read_text().split()[21] if process.exists() else None
        record('WAITING_CPU_TESTS', pid=pid, deadline_seconds=1800)
        deadline = time.monotonic()+1800
        while process.exists() and identity == (process/'stat').read_text().split()[21]:
            if time.monotonic() >= deadline:
                record('BLOCKED_CPU_TEST_TIMEOUT', pid=pid)
                return
            time.sleep(10)
        content = (ROOT/'tests.log').read_text()
        lines = content.strip().splitlines()
        if not re.search(r'(?m)^Ran 29 tests in [^\n]+\n\s*\nOK(?:\n|$)', content) or re.search(r'(?m)^(FAILED|ERROR:|FAIL:)', content):
            record('BLOCKED_CPU_TEST_FAILURE', tail=lines[-12:])
            return
        assert not (ROOT/'dispatch.log').exists(), 'Dispatcher already attempted; inspect before retry'
        for session in ['register_recovery_l6_20261202', 'register_recovery_attn_20261202']:
            assert subprocess.run(['tmux', 'has-session', '-t', session],
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode != 0
        with (ROOT/'dispatch.log').open('x') as output:
            record('CPU_TESTS_PASSED_DISPATCHING', tests=29)
            subprocess.run([PYTHON, '-u', str(ROOT/'run_jobs.py')],
                           stdout=output, stderr=subprocess.STDOUT, check=True)
        record('WORKERS_DISPATCHED', tests=29)


if __name__ == '__main__':
    main()
