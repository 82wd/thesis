"""Retrospective spatial pairing of FFT features and archived head interventions."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import argparse,hashlib,importlib.util,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


def dump(p,v):
    Path(p).write_text(json.dumps(v,indent=2,ensure_ascii=False,allow_nan=False))


def main():
    p=argparse.ArgumentParser()
    for k in ['source','observation','common','output']:p.add_argument('--'+k,required=True)
    a=p.parse_args();src=Path(a.source);out=Path(a.output);out.mkdir(parents=True,exist_ok=False);(out/'figures').mkdir()
    spec=importlib.util.spec_from_file_location('observation',a.observation);obs=importlib.util.module_from_spec(spec);spec.loader.exec_module(obs)
    spec=importlib.util.spec_from_file_location('cache_analysis',a.common);common=importlib.util.module_from_spec(spec);spec.loader.exec_module(common)
    samples=json.loads((src/'samples.json').read_text());metrics=json.loads((src/'metrics.json').read_text());source_protocol=json.loads((src/'protocol.json').read_text())
    lookup={(r['sequence'],r['frame'],r['condition'],r['mode']):r for r in metrics}
    rows=[]
    for r in metrics:
        if not r['condition'].startswith('attenuate_'):continue
        b=lookup[(r['sequence'],r['frame'],'original','direct')]
        d=dict(sequence=r['sequence'],frame=r['frame'],split=r['split'],condition=r['condition'],mode=r['mode'],baseline_iou=b['iou'],iou=r['iou'],delta_iou=r['iou']-b['iou'],peak_changed=r['hann_peak_index']!=b['hann_peak_index'])
        for stage in ['raw','hann']:
            for field in ['target_peak','background_peak','margin']:
                before=b[stage+'_'+field];after=r[stage+'_'+field]
                d[stage+'_'+field+'_delta']=after-before if before is not None and after is not None else None
        d['raw_joint_improvement']=d['delta_iou']>1e-6 and d['raw_margin_delta'] is not None and d['raw_margin_delta']>1e-6
        d['raw_suppression_chain']=d['raw_joint_improvement'] and d['raw_background_peak_delta'] < -1e-6 and d['raw_target_peak_delta']>=-1e-6
        rows.append(d)
    seqrows=[];groups=[]
    fields=['delta_iou','peak_changed','raw_target_peak_delta','raw_background_peak_delta','raw_margin_delta','hann_margin_delta','raw_joint_improvement','raw_suppression_chain']
    keys=sorted({(r['condition'],r['mode']) for r in rows})
    for split in ['dev','validation','all']:
        for condition,mode in keys:
            rr=[r for r in rows if r['condition']==condition and r['mode']==mode and (split=='all' or r['split']==split)]
            seqs=sorted({r['sequence'] for r in rr});sr=[]
            for seq in seqs:
                vv=[r for r in rr if r['sequence']==seq];record=dict(split=split,condition=condition,mode=mode,sequence=seq,frames=len(vv))
                for f in fields:
                    values=[r[f] for r in vv if r[f] is not None];record[f]=float(np.mean(values)) if values else None
                sr.append(record);seqrows.append(record)
            effect=np.asarray([r['delta_iou'] for r in sr]);rng=np.random.default_rng(20261209)
            ci=np.quantile(rng.choice(effect,size=(2000,len(effect)),replace=True).mean(1),[.025,.975]).tolist()
            g=dict(split=split,condition=condition,mode=mode,sequences=len(seqs),frames=len(rr),iou_delta_ci95=ci,improved_sequences=int((effect>1e-6).sum()),degraded_sequences=int((effect< -1e-6).sum()),joint_frames=sum(r['raw_joint_improvement'] for r in rr),chain_frames=sum(r['raw_suppression_chain'] for r in rr))
            for f in fields:g[f]=float(np.mean([r[f] for r in sr if r[f] is not None]))
            groups.append(g)
    primary='attenuate_TL_0.75';primaryrows=[r for r in rows if r['condition']==primary and r['mode']=='direct']
    seqs=sorted({s['sequence'] for s in samples});shown=[seqs[i] for i in np.linspace(0,len(seqs)-1,12,dtype=int)]
    selected={}
    def add(r,tag):selected.setdefault((r['sequence'],r['frame']),[]).append(tag)
    for seq in shown:add(min((s for s in samples if s['sequence']==seq),key=lambda s:s['frame']),'preselected')
    for r in sorted(primaryrows,key=lambda r:r['delta_iou'],reverse=True)[:3]:add(r,'posthoc_top_iou')
    for r in sorted(primaryrows,key=lambda r:r['delta_iou'])[:3]:add(r,'posthoc_bottom_iou')
    chains=[r for r in primaryrows if r['raw_suppression_chain']]
    for r in sorted(chains,key=lambda r:r['delta_iou'],reverse=True)[:3]:add(r,'posthoc_suppression_chain')
    dump(out/'protocol.json',dict(arguments=vars(a),script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),source_protocol=source_protocol,source_metrics_sha256=hashlib.sha256((src/'metrics.json').read_bytes()).hexdigest(),primary=primary,selection=[dict(sequence=k[0],frame=k[1],tags=v) for k,v in selected.items()],limits='Retrospective old training-split fixed-GT-crop cache. Primary was suggested by earlier results, not preregistered. Ranked examples are illustrative only. All 24 attenuation/mode groups reported; no new weight selection.',chain_definition='delta IoU>1e-6 AND raw margin increases>1e-6 AND raw background max drops>1e-6 AND raw target max does not decrease beyond 1e-6. Threshold descriptive, not calibrated.',color='six feature maps share scale; response maps all share 0..1; raw/Hann difference share symmetric scale. Heatmaps are not target probability.'))
    dump(out/'metrics.json',rows);dump(out/'sequence_metrics.json',seqrows)
    spatial=[];errors=[];image_files={};pictures=[]
    for n,(key,tags) in enumerate(selected.items()):
        seq,frame=key;s=next(s for s in samples if (s['sequence'],s['frame'])==key);ident=f'{seq}_{frame:06d}'
        b=lookup[(seq,frame,'original','direct')];d=lookup[(seq,frame,primary,'direct')];r=lookup[(seq,frame,primary,'rms')]
        with np.load(src/'features'/f'{ident}.npz') as z:fs=[z[k][0].T.reshape(-1,16,16).astype(np.float64) for k in ['rgb','tir']]
        parts=[(f,*obs.split(f)) for f in fs];acts=[[np.sqrt((f*f).mean(0)) for f in ff] for ff in parts]
        with np.load(src/'maps'/f'{ident}.npz') as z:
            labels=z['labels'].tolist();bi=labels.index('original/direct');di=labels.index(primary+'/direct');ri=labels.index(primary+'/rms')
            target=z['target_mask'];bg=z['background_mask'];assert bg.any()
            raw=[z['raw'][i].copy() for i in [bi,di,ri]];hann=[z['hann'][i].copy() for i in [bi,di,ri]]
            for idx,row in [(bi,b),(di,d),(ri,r)]:
                for stage in ['raw','hann']:
                    arr=z[stage][idx];errors.extend([abs(float(arr[target].max())-row[stage+'_target_peak']),abs(float(arr[bg].max())-row[stage+'_background_peak'])]);assert int(arr.argmax())==row[stage+'_peak_index']
            if seq not in image_files:image_files[seq]=[sorted((Path(source_protocol['arguments']['data'])/seq/sub).glob('*.jpg')) for sub in ['visible','infrared']]
            image_path=image_files[seq][0][frame-1];image=obs.cv2.imread(str(image_path));assert image is not None
            for idx,row in [(bi,b),(di,d),(ri,r)]:
                box=common.decode(z['hann'][idx],z['size'][idx],z['offset'][idx],s,image.shape[1],image.shape[0]);error=max(abs(x-y) for x,y in zip(box,row['box']));assert error<2e-4;errors.append(error)
        side=s['crop_side'];origin=np.asarray(s['crop_origin']);gt=np.asarray(s['gt']);box=np.r_[(gt[:2]-origin)/side,gt[2:]/side]
        tm,bgm,fallback=obs.masks(box);assert np.array_equal(tm,target) and np.array_equal(bgm,bg)
        bgindex=int(np.where(bg,raw[0],-np.inf).argmax());yy,xx=divmod(bgindex,16)
        delta=raw[1]-raw[0];bgfixed=float(delta[yy,xx]);tl=acts[1][1];tbr=float(tl[yy,xx]/tl[bg].mean())
        paired=next(v for v in primaryrows if (v['sequence'],v['frame'])==key)
        spatial.append(dict(sequence=seq,frame=frame,tags=tags,baseline_background_peak_index=bgindex,baseline_background_peak_is_global=int(raw[0].argmax())==bgindex,TL_at_background_peak_over_background_mean=tbr,raw_delta_at_fixed_baseline_background_peak=bgfixed,**{k:paired[k] for k in ['delta_iou','raw_margin_delta','raw_suppression_chain','peak_changed']}))
        fig,axes=plt.subplots(4,4,figsize=(16,15),constrained_layout=True)
        vmax=max(float(x.max()) for aa in acts for x in aa)
        for m,name in enumerate(['RGB','TIR']):
            crop=obs.crop_image(image_files[seq][m][frame-1],origin,side);axes[m,0].imshow(crop,extent=(0,1,1,0));axes[m,0].set_title(name+' crop: GT green / base cyan / intervention orange')
            for pred,color in [(b['box'],'cyan'),(d['box'],'orange')]:
                pred=np.asarray(pred);pb=np.r_[(pred[:2]-origin)/side,pred[2:]/side];axes[m,0].add_patch(Rectangle(pb[:2],pb[2],pb[3],fill=False,edgecolor=color,linewidth=1.3))
            for j,band in enumerate(['Full','Low','High']):
                axes[m,j+1].imshow(acts[m][j],vmin=0,vmax=vmax,cmap='magma',interpolation='nearest',extent=(0,1,1,0));axes[m,j+1].set_title(name+' '+band+' (shared RMS scale)')
                axes[m,j+1].plot((xx+.5)/16,(yy+.5)/16,'x',color='yellow',markersize=8)
        responses=[(axes[2,0],raw[0],'Baseline raw'),(axes[2,1],hann[0],'Baseline Hann'),(axes[2,2],raw[1],'TL x0.75 direct raw'),(axes[2,3],hann[1],'TL x0.75 direct Hann'),(axes[3,0],raw[2],'TL x0.75 RMS-matched raw'),(axes[3,1],hann[2],'TL x0.75 RMS-matched Hann')]
        for ax,arr,title in responses:
            ax.imshow(arr,vmin=0,vmax=1,cmap='viridis',interpolation='nearest',extent=(0,1,1,0));py,px=divmod(int(arr.argmax()),16);ax.plot((px+.5)/16,(py+.5)/16,'+',color='white',markersize=12);ax.plot((xx+.5)/16,(yy+.5)/16,'x',color='yellow',markersize=8)
            ax.set_title(f'{title}\nTmax={arr[target].max():.3f} Bmax={arr[bg].max():.3f} margin={arr[target].max()-arr[bg].max():+.3f}')
        differences=[raw[1]-raw[0],hann[1]-hann[0]];dv=max(max(float(np.abs(v).max()) for v in differences),1e-8)
        for ax,arr,title in zip(axes[3,2:],differences,['Direct minus baseline: raw','Direct minus baseline: Hann']):
            ax.imshow(arr,vmin=-dv,vmax=dv,cmap='RdBu_r',interpolation='nearest',extent=(0,1,1,0));ax.set_title(title+'\nred increases / blue decreases');ax.plot((xx+.5)/16,(yy+.5)/16,'x',color='yellow',markersize=8)
        for ax in axes.flat:ax.add_patch(Rectangle(box[:2],box[2],box[3],fill=False,edgecolor='#00ff66',linewidth=1.3));ax.set_xlim(0,1);ax.set_ylim(1,0);ax.set_xticks([]);ax.set_yticks([])
        fig.suptitle(f'{ident} | {", ".join(tags)} | fixed candidate TL x0.75\nIoU baseline/direct/RMS: {b["iou"]:.4f}/{d["iou"]:.4f}/{r["iou"]:.4f} | direct delta {d["iou"]-b["iou"]:+.4f}\nyellow x: SAME baseline raw background peak; white +: each response global peak | TL RMS at yellow/background mean={tbr:.3f} | response scale 0..1')
        name=ident+'.png';fig.savefig(out/'figures'/name,dpi=125);plt.close(fig);pictures.append(name)
        dump(out/'status.json',dict(state='RUNNING',figures=n+1,total=len(selected)));print('FIGURE',n+1,ident,flush=True)
    dump(out/'spatial_cases.json',spatial)
    summary=dict(state='COMPLETE',samples=len(samples),rows=len(rows),groups=groups,primary=primary,figures=pictures,max_cache_reconstruction_error=max(errors),primary_chain_frames=sum(r['raw_suppression_chain'] for r in primaryrows))
    dump(out/'summary.json',summary);dump(out/'status.json',dict(state='COMPLETE',samples=len(samples),figures=len(pictures)))
    print('COMPLETE',len(rows),len(pictures),'max_error',max(errors),flush=True)

if __name__=='__main__':main()
