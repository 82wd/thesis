"""Frozen-head cached-feature pilot. Final epoch only; no validation tuning."""
import os
os.environ['OMP_NUM_THREADS']='2';os.environ['OPENBLAS_NUM_THREADS']='2'
import argparse,hashlib,json,random,sys,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from module import Adapter,auxiliary


def dump(path,value):
    p=Path(path);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(value,indent=2,allow_nan=False));tmp.replace(p)


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def main():
    p=argparse.ArgumentParser()
    for k in ['source','code','output']:p.add_argument('--'+k,required=True)
    p.add_argument('--seeds',nargs='+',type=int,default=[0,1,2]);p.add_argument('--warmup',type=int,default=3);p.add_argument('--epochs',type=int,default=10);p.add_argument('--smoke',action='store_true')
    a=p.parse_args();out=Path(a.output).resolve();out.mkdir(parents=True,exist_ok=False);src=Path(a.source)
    def status(**kw):dump(out/'status.json',kw)
    status(state='IMPORTING',arguments=vars(a));sys.path.insert(0,a.code)
    from lib.config.seatrack.config import cfg,update_config_from_file
    from lib.models.layers.head import build_box_head
    from lib.utils.heapmap_utils import generate_heatmap
    from lib.utils.focal_loss import FocalLoss
    from lib.utils.box_ops import box_cxcywh_to_xyxy,box_xywh_to_xyxy,giou_loss,clip_box
    from PIL import Image
    torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.22)
    torch.backends.cuda.matmul.allow_tf32=False
    protocol=json.loads((src/'protocol.json').read_text());cp=protocol['checkpoint']
    assert sha(cp)==protocol['sha256'],'checkpoint SHA mismatch'
    update_config_from_file(str(Path(a.code)/'experiments/seatrack/rgbt.yaml'))
    head=build_box_head(cfg,768)
    state=torch.load(cp,map_location='cpu')['net'];hs={k[len('box_head.'):]:v for k,v in state.items() if k.startswith('box_head.')}
    head.load_state_dict(hs,strict=True);del state,hs
    head.cuda().eval().requires_grad_(False)
    head_hash=sha(cp)
    samples=json.loads((src/'samples.json').read_text());oldmetrics=json.loads((src/'metrics.json').read_text())
    lookup={(r['sequence'],r['frame']):r for r in oldmetrics if r['condition']=='original' and r['mode']=='direct'}
    if a.smoke:
        selected=[]
        for split in ['dev','validation']:
            ss=sorted({s['sequence'] for s in samples if s['split']==split})[:2]
            selected.extend(next(s for s in samples if s['sequence']==seq) for seq in ss)
        samples=selected
    train=[i for i,s in enumerate(samples) if s['split']=='dev'];validation=[i for i,s in enumerate(samples) if s['split']=='validation']
    # Define exclusions from GT geometry before any optimization or outcome inspection.
    excluded_training=[]
    for i in list(train):
        meta=samples[i];g=meta['gt'];origin=meta['crop_origin'];side=meta['crop_side']
        center=[round((g[k]+g[k+2]/2-origin[k])/side*16) for k in [0,1]]
        if not all(0<=v<16 for v in center):
            excluded_training.append(dict(sequence=meta['sequence'],frame=meta['frame'],center=center,reason='rounded GT center outside 16x16 Gaussian supervision grid'))
            train.remove(i)
    assert train and validation
    assert not ({samples[i]['sequence'] for i in train}&{samples[i]['sequence'] for i in validation})
    dump(out/'protocol.json',dict(arguments=vars(a),source_protocol=protocol,checkpoint_sha256=head_hash,code_sha256={n:sha(Path(a.code)/n) for n in ['lib/models/layers/head.py','lib/utils/heapmap_utils.py','lib/utils/focal_loss.py','lib/utils/box_ops.py']},script_sha256=sha(__file__),module_sha256=sha(Path(__file__).with_name('module.py')),sample_ids=[f'{s["sequence"]}_{s["frame"]:06d}' for s in samples],excluded_training=excluded_training,train_samples=len(train),validation_samples=len(validation),train_sequences=sorted({samples[i]['sequence'] for i in train}),validation_sequences=sorted({samples[i]['sequence'] for i in validation}),architecture='4 identical bottleneck blocks; shared per-modality encoders, residual .1 and half-feature decomposition; ordinary refiners see full mixed feature, split refiners see separate branch sums',objective='Phase I normalized feature reconstruction + .1 correlation loss for correlation arm only. Phase II 2GIoU+5L1+focal + .1 reconstruction + .1 correlation (correlation arm only). Adam; I lr1e-3, II lr1e-4; batch4; hidden32; clip1; FP32',selection='last fixed epoch only; validation NEVER used for optimizer, early stop, epoch or hyperparameter selection',limits='Exploratory adaptation of CDDFuse idea, no LT/INN reproduction or explicit frequency constraint. Training-split old fixed-GT-crop cached features; no closed-loop or independent confirmation. Backbone and head frozen.'))
    rs=[];ts=[];gts=[];heats=[];masks=[];dims=[];files={}
    for n,s in enumerate(samples):
        ident=f'{s["sequence"]}_{s["frame"]:06d}'
        with np.load(src/'features'/f'{ident}.npz') as z:
            rs.append(torch.from_numpy(z['rgb'][0].T.reshape(768,16,16).copy()))
            ts.append(torch.from_numpy(z['tir'][0].T.reshape(768,16,16).copy()))
        gt=np.asarray(s['gt']);origin=np.asarray(s['crop_origin']);side=s['crop_side'];box=np.r_[(gt[:2]-origin)/side,gt[2:]/side]
        gts.append(torch.tensor(box,dtype=torch.float32))
        with np.load(src/'maps'/f'{ident}.npz') as z:masks.append((z['target_mask'].copy(),z['background_mask'].copy()))
        if s['sequence'] not in files:files[s['sequence']]=sorted((Path(protocol['arguments']['data'])/s['sequence']/'visible').glob('*.jpg'))
        with Image.open(files[s['sequence']][s['frame']-1]) as image:dims.append(image.size)
        if (n+1)%32==0:print('CACHE_LOADED',n+1,flush=True);status(state='LOADING',samples=n+1)
    R=torch.stack(rs).cuda();T=torch.stack(ts).cuda();GT=torch.stack(gts).cuda();del rs,ts
    heat=generate_heatmap(GT.cpu().unsqueeze(0),256,16)[0].unsqueeze(1).cuda()
    valid_heat=heat.flatten(1).max(1).values==1
    assert bool(valid_heat[train].all()),'training GT centers outside grid; do not silently omit targets'
    from lib.test.utils.hann import hann2d
    window=hann2d(torch.tensor([16,16])).cuda();focal=FocalLoss();history=[];finals=[];baselines=[];checks=[];saved_maps={}

    def prediction(feat):
        score,box,size,offset=head(feat)
        return dict(score=score,box=box,size=size,offset=offset)

    def loss_for(pred,idx):
        vec=box_cxcywh_to_xyxy(pred['box']).reshape(-1,4);gt=box_xywh_to_xyxy(GT[idx]).clamp(0,1)
        gl,_=giou_loss(vec,gt)
        return 2*gl+5*F.l1_loss(vec,gt)+focal(pred['score'],heat[idx])

    def evaluate(adapter,label,seed,epoch,baseline=False):
        rows=[];auxstats=[]
        if adapter is not None:adapter.eval()
        with torch.no_grad():
            for start in range(0,len(samples),4):
                idx=list(range(start,min(start+4,len(samples))));r=R[idx];t=T[idx]
                if adapter is None:feat=r+t;parts=None
                else:feat,parts=adapter(r,t)
                pred=prediction(feat);raw=pred['score'];hann=raw*window
                bn=head.cal_bbox(hann,pred['size'],pred['offset']).reshape(-1,4).cpu().numpy()
                raw=raw[:,0].cpu().numpy();hann=hann[:,0].cpu().numpy()
                if parts:
                    rec,dec,cb,cd=auxiliary(parts,r,t)
                    energy=[float(v.square().mean()) for v in parts];variance=[float(v.flatten(2).var(-1).mean()) for v in parts]
                    auxstats.append(dict(rec=float(rec),decomp=float(dec),base_cc=float(cb),detail_cc=float(cd),energies=energy,spatial_variances=variance))
                for j,i in enumerate(idx):
                    s=samples[i];previous=np.asarray(s['previous_gt']);side=s['crop_side']
                    center=bn[j,:2]*side+previous[:2]+previous[2:]/2-side/2;wh=bn[j,2:]*side
                    box=clip_box(np.r_[center-wh/2,wh].tolist(),dims[i][1],dims[i][0],margin=10)
                    gt=s['gt'];x=max(box[0],gt[0]);y=max(box[1],gt[1]);right=min(box[0]+box[2],gt[0]+gt[2]);bottom=min(box[1]+box[3],gt[1]+gt[3]);inter=max(0,right-x)*max(0,bottom-y);iv=inter/max(1e-12,box[2]*box[3]+gt[2]*gt[3]-inter)
                    tm,bg=masks[i];record=dict(sequence=s['sequence'],frame=s['frame'],split=s['split'],arm=label,seed=seed,epoch=epoch,iou=iv,box=box,raw_margin=float(raw[j][tm].max()-raw[j][bg].max()),hann_margin=float(hann[j][tm].max()-hann[j][bg].max()),peak=int(hann[j].argmax()))
                    if baseline:
                        old=lookup[(s['sequence'],s['frame'])];err=max(abs(x-y) for x,y in zip(box,old['box']));assert err<.002,(i,err);checks.append(err)
                        with np.load(src/'maps'/f'{s["sequence"]}_{s["frame"]:06d}.npz') as z:
                            bi=z['labels'].tolist().index('original/direct');err=float(np.max(np.abs(raw[j]-z['raw'][bi])));assert err<2e-5,(i,err);checks.append(err)
                    rows.append(record)
                    if epoch==a.epochs and i==validation[0]:
                        saved_maps[f'{label}_{seed}']=dict(raw=raw[j].copy(),hann=hann[j].copy())
        seq={}
        for split in ['dev','validation']:
            names=sorted({r['sequence'] for r in rows if r['split']==split})
            seq[split]=float(np.mean([np.mean([r['iou'] for r in rows if r['sequence']==name]) for name in names]))
        aux={k:float(np.mean([r[k] for r in auxstats])) for k in ['rec','decomp','base_cc','detail_cc']} if auxstats else {}
        if auxstats:aux['min_branch_spatial_variance']=min(min(r['spatial_variances']) for r in auxstats)
        return rows,dict(arm=label,seed=seed,epoch=epoch,dev_iou=seq['dev'],validation_iou=seq['validation'],**aux)

    baselines,binfo=evaluate(None,'baseline',-1,0,True);dump(out/'baseline.json',dict(metrics=baselines,summary=binfo,max_identity_error=max(checks)));print('BASELINE_VERIFIED',binfo,'max error',max(checks),flush=True)
    parameter_counts={}
    for seed in a.seeds:
        seed_states={}
        for kind in ['ordinary','split','correlation']:
            torch.manual_seed(seed);random.seed(seed);np.random.seed(seed)
            adapter=Adapter(kind).cuda();parameter_counts[kind]=sum(p.numel() for p in adapter.parameters());assert len(set(parameter_counts.values()))==1
            # All arms share the exact same initial parameter tensors for each seed.
            if kind=='ordinary':seed_states={k:v.detach().clone() for k,v in adapter.state_dict().items()}
            else:assert all(torch.equal(v,seed_states[k]) for k,v in adapter.state_dict().items())
            optimizer=torch.optim.Adam(adapter.parameters(),lr=1e-3)
            for stage,count in [('reconstruction',a.warmup),('tracking',a.epochs)]:
                if stage=='tracking':optimizer=torch.optim.Adam(adapter.parameters(),lr=1e-4)
                for epoch in range(1,count+1):
                    adapter.train();rng=np.random.default_rng(seed*10000+(0 if stage=='reconstruction' else 1000)+epoch);order=rng.permutation(train).tolist();losses=[];gradients=[]
                    for start in range(0,len(order),4):
                        idx=order[start:start+4];optimizer.zero_grad(set_to_none=True)
                        feat,parts=adapter(R[idx],T[idx]);rec,dec,cb,cd=auxiliary(parts,R[idx],T[idx])
                        objective=rec if stage=='reconstruction' else loss_for(prediction(feat),idx)+.1*rec
                        if kind=='correlation':objective=objective+.1*dec
                        assert torch.isfinite(objective),'non-finite objective'
                        objective.backward();gn=nn.utils.clip_grad_norm_(adapter.parameters(),1.);assert torch.isfinite(gn),'non-finite gradient'
                        assert all(p.grad is None for p in head.parameters()),'frozen head got gradients'
                        optimizer.step();losses.append(float(objective));gradients.append(float(gn))
                    row=dict(arm=kind,seed=seed,stage=stage,epoch=epoch,loss=float(np.mean(losses)),gradient_norm=float(np.mean(gradients)))
                    if stage=='tracking':
                        values,info=evaluate(adapter,kind,seed,epoch);row.update(info)
                        if epoch==a.epochs:finals.extend(values)
                    history.append(row);dump(out/'history.json',history);status(state='TRAINING',arm=kind,seed=seed,stage=stage,epoch=epoch,final_epoch=a.epochs)
                    print('EPOCH',json.dumps(row),flush=True)
            torch.save(dict(adapter=adapter.state_dict(),kind=kind,seed=seed,epochs=a.epochs,checkpoint_sha256=head_hash),out/f'{kind}_seed{seed}_final.pt')
            dump(out/'final_metrics.json',finals)
            del adapter,optimizer;torch.cuda.empty_cache()
    dump(out/'parameters.json',parameter_counts)
    np.savez_compressed(out/'example_maps.npz',**{f'{k}_{m}':v[m] for k,v in saved_maps.items() for m in ['raw','hann']})
    # Sequence-paired effects, seeds averaged within each sequence before bootstrap.
    base={(r['sequence'],r['frame']):r for r in baselines};seqmetrics=[]
    for kind in ['ordinary','split','correlation']:
        for split in ['dev','validation']:
            names=sorted({r['sequence'] for r in finals if r['split']==split})
            for name in names:
                rr=[r for r in finals if r['arm']==kind and r['sequence']==name]
                seqmetrics.append(dict(arm=kind,split=split,sequence=name,iou=float(np.mean([r['iou'] for r in rr])),baseline_iou=float(np.mean([base[(r['sequence'],r['frame'])]['iou'] for r in rr]))))
    groups=[]
    for kind in ['ordinary','split','correlation']:
        rr=[r for r in seqmetrics if r['arm']==kind and r['split']=='validation'];d=np.array([r['iou']-r['baseline_iou'] for r in rr]);rng=np.random.default_rng(20261209)
        groups.append(dict(arm=kind,iou=float(np.mean([r['iou'] for r in rr])),delta_vs_baseline=float(d.mean()),ci95=np.quantile(rng.choice(d,size=(2000,len(d)),replace=True).mean(1),[.025,.975]).tolist(),improved=int((d>1e-6).sum()),degraded=int((d< -1e-6).sum())))
    contrasts=[]
    for other in ['ordinary','split']:
        names=sorted({r['sequence'] for r in seqmetrics if r['split']=='validation'});get={(r['arm'],r['sequence']):r['iou'] for r in seqmetrics if r['split']=='validation'};d=np.array([get[('correlation',n)]-get[(other,n)] for n in names]);rng=np.random.default_rng(20261209)
        contrasts.append(dict(comparison='correlation_minus_'+other,mean=float(d.mean()),ci95=np.quantile(rng.choice(d,size=(2000,len(d)),replace=True).mean(1),[.025,.975]).tolist()))
    dump(out/'sequence_metrics.json',seqmetrics);summary=dict(state='COMPLETE',samples=len(samples),train_samples=len(train),validation_samples=len(validation),seeds=a.seeds,parameters=parameter_counts,baseline=binfo,groups=groups,contrasts=contrasts,max_identity_error=max(checks),limits='pilot only; fixed training-split GT crops; no independent confirmation, no Fourier band guarantee or full CDDFuse reproduction')
    dump(out/'summary.json',summary)
    if not a.smoke:
        import subprocess
        status(state='PLOTTING')
        subprocess.run([sys.executable,str(Path(__file__).with_name('plot.py')),'--output',str(out),'--source',str(src)],check=True)
    status(state='COMPLETE',summary='summary.json')
    print('PILOT_COMPLETE',json.dumps(summary),flush=True)

if __name__=='__main__':
    try:main()
    except Exception as e:
        if '--output' in sys.argv:
            out=Path(sys.argv[sys.argv.index('--output')+1]);
            if out.exists():dump(out/'status.json',dict(state='FAILED',error=repr(e)))
        raise
