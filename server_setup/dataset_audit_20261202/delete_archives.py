"""Delete only the 20 explicitly authorized archives, preserving extracted datasets."""
from pathlib import Path
from datetime import datetime, timezone
import json
import os
import stat

ROOT = Path('/nas/liziyan103/seatrack')

def main():
    receipt = ROOT/'archive_cleanup_20261202.json'
    if receipt.exists():
        print(receipt.read_text(), flush=True)
        return
    files = []
    for suffix in ['aa','ab','ac','ad','ae']:
        files.append((ROOT/'datasets/lasher'/('lasher.tar.gz.part.'+suffix),
                      9350475511 if suffix=='ae' else 53687091200))
    for split,parts,last_size in [('test',5,7397814159),('train',6,17267209937)]:
        for part in range(1,parts+1):
            files.append((ROOT/'datasets/visevent/VisEvent_dataset'/f'VisEvent_{split}.z{part:02d}',18874368000))
        files.append((ROOT/'datasets/visevent/VisEvent_dataset'/f'VisEvent_{split}.zip',last_size))
    files += [(ROOT/'downloads/rgbt234/rgbt234.tar.gz',7665568241),
              (ROOT/'downloads/depthtrack/train/train.zip',53860871434)]
    extracted = [ROOT/'datasets'/relative for relative in [
        'lasher/trainingset','lasher/testingset','visevent/train_subset',
        'visevent/test_subset','rgbt234','depthtrack/trainingset/train']]
    preserved=[]
    for path in extracted:
        s=path.stat()
        assert path.is_dir()
        with os.scandir(path) as entries:
            assert next(entries,None) is not None, 'Empty extracted directory: '+str(path)
        preserved.append(dict(path=str(path),device=s.st_dev,inode=s.st_ino))
    planned=[]
    for path,size in files:
        s=path.lstat()
        assert stat.S_ISREG(s.st_mode) and s.st_size==size, 'Changed archive: '+str(path)
        planned.append(dict(path=str(path),bytes=size,mtime_ns=s.st_mtime_ns))
    report=dict(started_utc=datetime.now(timezone.utc).isoformat(),state='DELETING',
                planned=planned,preserved=preserved,deleted=[],errors=[])
    def save():
        temporary=receipt.with_suffix('.tmp')
        temporary.write_text(json.dumps(report,indent=2))
        os.replace(temporary,receipt)
    save()
    for item in planned:
        path=Path(item['path'])
        try:
            s=path.lstat()
            assert stat.S_ISREG(s.st_mode) and s.st_size==item['bytes'] and s.st_mtime_ns==item['mtime_ns']
            path.unlink()
            report['deleted'].append(item)
        except Exception as error:
            report['errors'].append(dict(path=str(path),error=repr(error)))
        save()
    report['remaining_archives']=[item['path'] for item in planned if Path(item['path']).exists()]
    report['preserved_directory_checks']=[dict(path=item['path'],exists=Path(item['path']).is_dir(),
        same_inode=(Path(item['path']).stat().st_dev,Path(item['path']).stat().st_ino)==(item['device'],item['inode'])) for item in preserved]
    report['deleted_bytes']=sum(item['bytes'] for item in report['deleted'])
    report['state']='COMPLETE' if not report['remaining_archives'] and not report['errors'] else 'INCOMPLETE'
    report['finished_utc']=datetime.now(timezone.utc).isoformat()
    save()
    print(json.dumps(report),flush=True)

if __name__=='__main__':main()
