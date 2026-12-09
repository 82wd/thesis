"""CPU-only retrospective FFT observation of archived frozen-baseline features."""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import cv2


def dump(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False))


def masks(box):
    y,x=np.mgrid[:16,:16]; x=(x+.5)/16; y=(y+.5)/16
    a,b,w,h=box
    t=(x>=a)&(x<a+w)&(y>=b)&(y<b+h)
    fallback=not t.any()
    if fallback:t.flat[np.argmin((x-a-w/2)**2+(y-b-h/2)**2)]=True
    bg=~((x>=a-1/16)&(x<a+w+1/16)&(y>=b-1/16)&(y<b+h+1/16))
    return t,bg&~t,fallback


def split(f):
    freq=np.fft.fftfreq(16)
    mask=freq[:,None]**2+np.fft.rfftfreq(16)[None,:]**2<=.25**2
    low=np.fft.irfft2(np.fft.rfft2(f,axes=(-2,-1))*mask,s=(16,16),axes=(-2,-1))
    return low,f-low


def cc(a,b):
    a=a.reshape(a.shape[0],-1); b=b.reshape(b.shape[0],-1)
    a=a-a.mean(1,keepdims=True); b=b-b.mean(1,keepdims=True)
    denom=np.sqrt((a*a).sum(1)*(b*b).sum(1)); valid=denom>1e-12
    return float(((a*b).sum(1)[valid]/denom[valid]).mean()) if valid.any() else None


def crop_image(path,origin,side):
    img=cv2.imread(str(path)); assert img is not None,str(path)
    side=int(round(side)); x,y=map(int,origin)
    # Same rounded square coordinates and zero padding as archived sample_target.
    left=max(0,-x); top=max(0,-y)
    right=max(x+side-img.shape[1]+1,0); bottom=max(y+side-img.shape[0]+1,0)
    clipped=img[y+top:y+side-bottom,x+left:x+side-right]
    out=cv2.copyMakeBorder(clipped,top,bottom,left,right,cv2.BORDER_CONSTANT)
    return cv2.cvtColor(cv2.resize(out,(256,256)),cv2.COLOR_BGR2RGB)


def main():
    p=argparse.ArgumentParser();p.add_argument('--source',required=True);p.add_argument('--output',required=True)
    a=p.parse_args();src=Path(a.source);out=Path(a.output);out.mkdir(parents=True,exist_ok=False)
    (out/'figures').mkdir(); samples=json.loads((src/'samples.json').read_text());protocol=json.loads((src/'protocol.json').read_text())
    seqs=sorted({r['sequence'] for r in samples})
    # Twelve sequences evenly spaced in alphabetical order; earliest sampled frame.
    shown={seqs[i] for i in np.linspace(0,len(seqs)-1,min(12,len(seqs)),dtype=int)}
    chosen={s:min(r['frame'] for r in samples if r['sequence']==s) for s in shown}
    dump(out/'protocol.json',dict(source=str(src),source_protocol=protocol,source_samples_sha256=hashlib.sha256((src/'samples.json').read_bytes()).hexdigest(),script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),cutoff=.25,selection=chosen,feature='Final LayerNorm search tokens before modality summation; branches already interacted',aggregation='channel RMS; shared linear 0..max scale across all six maps per sample, nearest rendering',correlation='spatial Pearson per corresponding channel, then channel mean; low correlation does not establish useful complementarity',statistics='equal-weight sequence means; descriptive retrospective training-split data, not independent confirmation',target='grid centers inside GT; nearest center fallback; background excludes one-grid dilation',warning='Hard frequency cutoff and periodic FFT may produce ringing/boundary artifacts; RMS heatmaps are not target probabilities'))
    rows=[]; errors=[]; figure_files=[]
    for n,s in enumerate(samples):
        ident=f'{s["sequence"]}_{s["frame"]:06d}'
        with np.load(src/'features'/f'{ident}.npz') as z:
            fs=[z[k][0].T.reshape(-1,16,16).astype(np.float64) for k in ['rgb','tir']]
        parts=[(f,*split(f)) for f in fs]
        for f,lo,hi in parts:
            errors.append(float(np.max(np.abs(f-lo-hi))))
            assert np.allclose(f,lo+hi,atol=1e-10)
            assert abs(float((lo*hi).sum()))/max(float((f*f).sum()),1e-12)<1e-10
        gt=np.asarray(s['gt']);origin=np.asarray(s['crop_origin']);side=s['crop_side']
        box=np.r_[(gt[:2]-origin)/side,gt[2:]/side];t,bg,fallback=masks(box)
        maps=[[np.sqrt(np.mean(f*f,axis=0)) for f in group] for group in parts]
        r=dict(sequence=s['sequence'],frame=s['frame'],split=s['split'],target_fallback=fallback)
        for j,band in enumerate(['full','low','high']):
            r[band+'_crossmodal_cc']=cc(parts[0][j],parts[1][j])
            for m,name in enumerate(['rgb','tir']):
                act=maps[m][j];tm=float(act[t].mean());bm=float(act[bg].mean()) if bg.any() else None
                r[name+'_'+band+'_target_bg_ratio']=tm/bm if bm is not None and bm>1e-12 else None
                r[name+'_'+band+'_energy_fraction']=float((parts[m][j]**2).sum()/(parts[m][0]**2).sum())
        rows.append(r)
        if s['sequence'] in chosen and s['frame']==chosen[s['sequence']]:
            fig,axes=plt.subplots(2,4,figsize=(14,7),constrained_layout=True)
            vmax=max(float(x.max()) for group in maps for x in group)
            for m,name in enumerate(['RGB','TIR']):
                folder=Path(protocol['arguments']['data'])/s['sequence']/('visible' if m==0 else 'infrared')
                files=sorted(folder.glob('*.jpg'));im=crop_image(files[s['frame']-1],origin,side)
                axes[m,0].imshow(im,extent=(0,1,1,0));axes[m,0].set_title(name+' search crop')
                for j,band in enumerate(['Full','Low','High']):
                    ax=axes[m,j+1];imhandle=ax.imshow(maps[m][j],cmap='magma',vmin=0,vmax=vmax,interpolation='nearest',extent=(0,1,1,0))
                    ax.set_title(f'{name} {band}\nT/B={r[name.lower()+"_"+band.lower()+"_target_bg_ratio"]:.3f}')
                for ax in axes[m]:
                    ax.add_patch(Rectangle(box[:2],box[2],box[3],fill=False,edgecolor='#00ff66',linewidth=1.6));ax.set_xticks([]);ax.set_yticks([])
            fig.colorbar(imhandle,ax=axes[:,1:],shrink=.7,label='Channel RMS (one scale for all six maps)')
            fig.suptitle(f'{ident} | green: GT | cutoff=0.25 cycles/grid\nSpatial CC full/low/high: '+ '/'.join(f'{r[b+"_crossmodal_cc"]:.3f}' for b in ['full','low','high']))
            name=ident+'.png';fig.savefig(out/'figures'/name,dpi=150);plt.close(fig);figure_files.append(name)
        dump(out/'status.json',dict(state='RUNNING',samples=n+1,total=len(samples)))
        if (n+1)%16==0:print('PROGRESS',n+1,flush=True)
    fields=[k for k in rows[0] if k not in ['sequence','frame','split','target_fallback']]
    seqrows=[]
    for seq in seqs:
        rr=[r for r in rows if r['sequence']==seq];record=dict(sequence=seq,frames=len(rr))
        for k in fields:
            v=[r[k] for r in rr if r[k] is not None];record[k]=float(np.mean(v)) if v else None
        seqrows.append(record)
    macro={k:float(np.mean([r[k] for r in seqrows if r[k] is not None])) for k in fields}
    changes=[r['high_crossmodal_cc']-r['low_crossmodal_cc'] for r in seqrows]
    summary=dict(samples=len(rows),sequences=len(seqs),figures=figure_files,max_reconstruction_error=max(errors),macro=macro,high_cc_less_than_low_sequences=sum(v<0 for v in changes),target_fallback_frames=sum(r['target_fallback'] for r in rows))
    dump(out/'metrics.json',rows);dump(out/'sequence_metrics.json',seqrows);dump(out/'summary.json',summary)
    # All preselected examples in one compact contact sheet.
    fig,axes=plt.subplots(6,2,figsize=(16,24),constrained_layout=True)
    for ax,name in zip(axes.flat,figure_files):ax.imshow(plt.imread(out/'figures'/name));ax.axis('off')
    fig.savefig(out/'overview.jpg',dpi=130);plt.close(fig)
    dump(out/'status.json',dict(state='COMPLETE',samples=len(rows),sequences=len(seqs)))
    print('COMPLETE',json.dumps(summary),flush=True)

if __name__=='__main__':main()
