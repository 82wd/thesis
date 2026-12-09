"""Post-hoc head-output swaps on existing maps; not an independent confirmation."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
from PIL import Image


def decode(response, size, offset, meta, width, height):
    index=int(response.argmax()); y,x=divmod(index,16)
    side=meta['crop_side']; previous=np.asarray(meta['previous_gt'])
    xy=np.asarray([(x+offset[0,y,x])/16,(y+offset[1,y,x])/16],dtype=np.float32)
    wh=size[:,y,x].astype(np.float32)*side
    center=xy*side+previous[:2]+previous[2:]/2-side/2
    p=np.r_[center-wh/2,wh].tolist()
    x1,y1,w,h=p; x2=x1+w; y2=y1+h
    x1=min(max(0,x1),width-10); y1=min(max(0,y1),height-10)
    x2=min(max(10,x2),width); y2=min(max(10,y2),height)
    return [x1,y1,max(10,x2-x1),max(10,y2-y1)]


def main():
    parser=argparse.ArgumentParser()
    for k in ['source','data','output','common']:
        parser.add_argument('--'+k,required=True)
    a=parser.parse_args(); sys.path.insert(0,a.common)
    from run import iou,save_json
    source=Path(a.source); out=Path(a.output);out.mkdir(exist_ok=False)
    samples=json.loads((source/'samples.json').read_text())
    metrics=json.loads((source/'metrics.json').read_text())
    lookup={(r['sequence'],r['frame'],r['condition'],r['mode']):r for r in metrics}
    candidates=['mix_0.75_0.5/direct','attenuate_TL_0.75/direct','attenuate_TL_0.5/rms']
    save_json(out/'protocol.json',dict(source=str(source),candidates=candidates,
        design='retrospective swaps C=classification response, R=size+offset; each decodes at the chosen response peak',
        limits='all outputs are from frozen model; cross-swaps are diagnostic artificial combinations, not trained methods'))
    rows=[]; file_lists={}; errors=[]
    for meta in samples:
        seq=meta['sequence'];frame=meta['frame'];ident=f'{seq}_{frame:06d}'
        if seq not in file_lists:file_lists[seq]=sorted((Path(a.data)/seq/'visible').glob('*.jpg'))
        with Image.open(file_lists[seq][frame-1]) as im:width,height=im.size
        with np.load(source/'maps'/f'{ident}.npz') as arrays:
            labels=arrays['labels'].tolist(); target=arrays['target_mask'];bg=arrays['background_mask']
            b=labels.index('original/direct')
            baseline=lookup[(seq,frame,'original','direct')]
            box=decode(arrays['hann'][b],arrays['size'][b],arrays['offset'][b],meta,width,height)
            err=max(abs(x-y) for x,y in zip(box,baseline['box']));errors.append(err)
            assert err<2e-4,(ident,err)
            for candidate in candidates:
                c=labels.index(candidate);name,mode=candidate.split('/')
                modified=lookup[(seq,frame,name,mode)]
                own=decode(arrays['hann'][c],arrays['size'][c],arrays['offset'][c],meta,width,height)
                err=max(abs(x-y) for x,y in zip(own,modified['box']));errors.append(err)
                assert err<2e-4,(ident,candidate,err)
                row=dict(sequence=seq,frame=frame,split=meta['split'],candidate=candidate,
                         baseline_iou=baseline['iou'],full_iou=modified['iou'],
                         classification_only_iou=iou(decode(arrays['hann'][c],arrays['size'][b],arrays['offset'][b],meta,width,height),meta['gt']),
                         regression_only_iou=iou(decode(arrays['hann'][b],arrays['size'][c],arrays['offset'][c],meta,width,height),meta['gt']),
                         peak_changed=int(arrays['hann'][c].argmax())!=int(arrays['hann'][b].argmax()))
                for stage in ['raw','hann']:
                    before=arrays[stage][b];after=arrays[stage][c]
                    row[stage+'_target_delta']=float(after[target].max()-before[target].max())
                    row[stage+'_background_delta']=float(after[bg].max()-before[bg].max()) if bg.any() else None
                rows.append(row)
        if len(rows)%48==0:print('CACHE_SAMPLES',len(rows)//len(candidates),flush=True)
    summaries=[]
    for split in ['dev','validation']:
        for candidate in candidates:
            selected=[r for r in rows if r['split']==split and r['candidate']==candidate]
            seqs=sorted({r['sequence'] for r in selected});effects={}
            for field in ['full_iou','classification_only_iou','regression_only_iou']:
                values=np.asarray([np.mean([r[field]-r['baseline_iou'] for r in selected if r['sequence']==seq]) for seq in seqs])
                rng=np.random.default_rng(20261210)
                boot=rng.choice(values,size=(2000,len(values)),replace=True).mean(axis=1)
                effects[field]=dict(mean=float(values.mean()),ci95=np.quantile(boot,[.025,.975]).tolist(),
                                    improved=int((values>1e-6).sum()),degraded=int((values< -1e-6).sum()))
            others={field:float(np.mean([np.mean([r[field] for r in selected if r['sequence']==seq and r[field] is not None]) for seq in seqs]))
                    for field in ['peak_changed','raw_target_delta','raw_background_delta','hann_target_delta','hann_background_delta']}
            summaries.append(dict(split=split,candidate=candidate,sequences=len(seqs),effects=effects,**others))
    save_json(out/'rows.json',rows)
    save_json(out/'summary.json',dict(state='COMPLETE',samples=len(samples),max_box_reconstruction_error=max(errors),groups=summaries))
    print('CACHE_ANALYSIS_COMPLETE',flush=True)

if __name__=='__main__':main()
