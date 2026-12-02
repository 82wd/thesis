"""Delete inventoried intermediate SEATrack epochs; keep latest and ep60 per directory."""
import json
import os
from pathlib import Path
import re
import stat
import sys
from datetime import datetime, timezone

ROOT=Path('/nas/liziyan103/seatrack')
PATTERN=re.compile(r'^SEATrack_ep(\d+)\.pth\.tar$')

def main():
    rows=[]
    for base in [ROOT/'training_runs', ROOT/'SEATrack/SEATrack-main/models', ROOT/'SEATrack/SEATrack-main/output']:
        if not base.is_dir():continue
        for folder,dirs,files in os.walk(base):
            dirs[:]=[d for d in dirs if d not in ['code','pretrained','.git','__pycache__'] and not os.path.islink(os.path.join(folder,d))]
            for name in files:
                if PATTERN.fullmatch(name) and 'checkpoints' in Path(folder).parts:
                    p=Path(folder)/name;s=p.stat()
                    rows.append(dict(path=str(p),size=s.st_size,mtime=s.st_mtime))
    report=dict(time_utc=datetime.now(timezone.utc).isoformat(),deleted=[],kept=[],skipped=[],errors=[])
    groups={}
    for row in rows:
        p=Path(row['path'])
        assert p.is_absolute() and ROOT in p.parents and 'checkpoints' in p.parts
        assert not any(x in p.parts for x in ['pretrained','anaconda3','datasets'])
        assert PATTERN.fullmatch(p.name)
        groups.setdefault(p.parent,[]).append(row)
    receipt=ROOT/'checkpoint_cleanup_20261202.json'
    assert not receipt.exists(), 'Cleanup receipt already exists; inspect before repeating'
    planned=[]
    for folder,values in groups.items():
        # Refresh directory for checkpoints written after the initial inventory.
        current=[(int(PATTERN.fullmatch(p.name)[1]),p) for p in folder.iterdir()
                 if PATTERN.fullmatch(p.name) and p.is_file() and p.stat().st_size>0]
        latest=max(epoch for epoch,p in current)
        for row in values:
            p=Path(row['path']);epoch=int(PATTERN.fullmatch(p.name)[1])
            resume=('20261130_register_l6/full/checkpoints/rgbt_register_l6/SEATrack_ep0015.pth.tar' in str(p))
            if epoch==latest or epoch==60 or resume:
                report['kept'].append(row);continue
            planned.append(row)
    report['planned']=planned
    receipt.write_text(json.dumps(report,indent=2))
    for row in planned:
        p=Path(row['path'])
        try:
            s=p.lstat()
            if not stat.S_ISREG(s.st_mode) or s.st_size!=row['size'] or s.st_mtime!=row['mtime']:
                report['skipped'].append(row);continue
            p.unlink();report['deleted'].append(row)
        except OSError as error:
            report['errors'].append(dict(path=str(p),error=str(error)))
    report['deleted_bytes']=sum(r['size'] for r in report['deleted'])
    report['remaining_deleted_paths']=[r['path'] for r in report['deleted'] if Path(r['path']).exists()]
    report['missing_preserved_paths']=[r['path'] for r in report['kept'] if not Path(r['path']).is_file()]
    receipt.write_text(json.dumps(report,indent=2))
    print(json.dumps(report))

if __name__=='__main__':main()
