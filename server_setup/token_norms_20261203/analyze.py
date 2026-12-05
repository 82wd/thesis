"""Read-only baseline token-norm diagnosis; no optimization or checkpoint writes.

Use a trusted checkpoint. Sampling uses first valid template and previous GT search
centers, not closed-loop predictions. Norms are raw residual-stream L2 norms.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--code', required=True)
    p.add_argument('--manifest', required=True)
    p.add_argument('--data', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--sequences', type=int, default=24)
    p.add_argument('--frames', type=int, default=8)
    p.add_argument('--seed', type=int, default=20261203)
    a = p.parse_args()
    if min(a.sequences, a.frames) < 1:
        p.error('sequences and frames must be positive')
    out = Path(a.output).resolve()
    out.mkdir(parents=True, exist_ok=False)
    sys.path.insert(0, str(Path(a.code).resolve()))
    os.chdir(a.code)
    import numpy as np
    import torch
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from lib.config.seatrack.config import cfg, update_config_from_file
    from lib.models.seatrack import build_seatrack
    from lib.models.layers.attn import MergedLinear
    from lib.train.data.processing_utils import sample_target
    from lib.train.dataset.depth_utils import get_x_frame
    from lib.test.tracker.data_utils import PreprocessorMM

    torch.set_num_threads(2)
    torch.manual_seed(a.seed)
    torch.cuda.set_per_process_memory_fraction(.16)
    rng = np.random.default_rng(a.seed)
    manifest = json.loads(Path(a.manifest).read_text())
    cp = Path(manifest['checkpoint'])
    sha = hashlib.sha256()
    with cp.open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024), b''):
            sha.update(chunk)
    assert sha.hexdigest() == manifest['sha256'], 'Baseline checkpoint identity mismatch'
    print('BASELINE_SHA_VERIFIED', sha.hexdigest(), flush=True)
    update_config_from_file(str(Path(a.code)/'experiments/seatrack/rgbt.yaml'))
    cfg.MODEL.SS.ENABLED = False
    cfg.MODEL.FREQUENCY.ENABLED = False
    cfg.MODEL.REGISTER.ENABLED = False
    assert cfg.MODEL.BACKBONE.CAT_MODE == 'direct'
    assert not cfg.MODEL.BACKBONE.ADD_CLS_TOKEN
    assert not cfg.MODEL.BACKBONE.SEP_SEG
    assert all(x == 1 for x in cfg.MODEL.BACKBONE.CE_KEEP_RATIO)
    model = build_seatrack(cfg, training=False)
    checkpoint = torch.load(cp, map_location='cpu')
    model.load_state_dict(checkpoint['net'], strict=True)
    # Historical RGB-T ep60 saved after validation: weights already include LoRA.
    # Mark them merged before eval to avoid adding LoRA delta a second time.
    for module in model.modules():
        if isinstance(module, MergedLinear):
            module.merged = True
    model.cuda().eval()
    preprocess = PreprocessorMM()
    backbone = model.backbone
    nz, nx = backbone.num_patches_template, backbone.num_patches_search
    assert (nz, nx) == (64, 256)
    current = {}
    handles = []
    def block_hook(i):
        def hook(module, inputs, output):
            streams = output[0]
            assert len(streams) == 2
            assert all(tuple(x.shape) == (1, nz+nx, 768) for x in streams)
            current[i] = np.stack([x.detach().float().norm(dim=-1)[0].cpu().numpy() for x in streams])
        return hook
    for i, block in enumerate(backbone.blocks):
        handles.append(block.register_forward_hook(block_hook(i)))
    post = []
    def norm_hook(module, inputs, output):
        post.append(output.detach().float().norm(dim=-1)[0].cpu().numpy())
    handles.append(backbone.norm.register_forward_hook(norm_hook))
    folders = sorted(x for x in Path(a.data).iterdir() if x.is_dir() and (x/'visible.txt').is_file())
    selection = sorted(rng.choice(len(folders), min(a.sequences,len(folders)), replace=False).tolist())
    all_norms, post_norms, samples, skipped, crops = [], [], [], [], []
    for index in selection:
        folder = folders[index]
        rgb = sorted((folder/'visible').glob('*.jpg'))
        ir = sorted((folder/'infrared').glob('*.jpg'))
        gt = np.loadtxt(folder/'visible.txt', delimiter=',', ndmin=2)
        assert len(rgb) == len(ir) == len(gt), f'Frame alignment: {folder}'
        valid = np.isfinite(gt).all(axis=1) & (gt[:,2:] > 0).all(axis=1)
        candidates = np.flatnonzero(valid[1:] & valid[:-1])+1
        if not valid[0] or len(candidates)==0:
            skipped.append({'sequence':folder.name,'reason':'invalid first GT or no valid adjacent pair'})
            continue
        def image(j):
            return get_x_frame(str(rgb[j]),str(ir[j]),dtype='rgbrgb')
        z = sample_target(image(0),gt[0].tolist(),cfg.TEST.TEMPLATE_FACTOR,output_sz=cfg.TEST.TEMPLATE_SIZE)[0]
        z_tensor = preprocess.process(z)
        chosen = sorted(rng.choice(candidates,min(a.frames,len(candidates)),replace=False).tolist())
        for j in chosen:
            x = sample_target(image(j),gt[j-1].tolist(),cfg.TEST.SEARCH_FACTOR,output_sz=cfg.TEST.SEARCH_SIZE)[0]
            current.clear(); post.clear()
            with torch.inference_mode():
                backbone(z=z_tensor,x=preprocess.process(x))
            assert len(current)==12 and len(post)==2
            all_norms.append(np.stack([current[k] for k in range(12)]))
            post_norms.append(np.stack(post))
            samples.append({'sequence':folder.name,'frame_1based':j+1,'previous_gt':gt[j-1].tolist()})
            crops.append(x.copy())
        print('SAMPLED',folder.name,'total',len(samples),flush=True)
    for h in handles:h.remove()
    assert samples, 'No valid samples'
    norms = np.stack(all_norms)  # sample, layer, modality, token
    normalized = np.stack(post_norms)
    np.savez_compressed(out/'token_norms.npz',pre_ln=norms,post_ln=normalized)
    summary = {'checkpoint':str(cp),'sha256':sha.hexdigest(),'code':a.code,'seed':a.seed,
               'protocol':'First-frame template, previous-GT-centered search, no jitter; not closed-loop tracking',
               'sample_count':len(samples),'sequence_count':len(set(s['sequence'] for s in samples)),
               'shape_pre_ln':list(norms.shape),'lora':'Historical checkpoint already merged; mark merged before eval',
               'skipped':skipped,'groups':{}}
    quantiles = [0,.5,.9,.95,.99,.999,1]
    for stage, values in [('pre_ln',norms[:,-1]),('post_ln',normalized)]:
        for m,name in enumerate(['RGB','TIR']):
            for region,sl in [('template',slice(0,nz)),('search',slice(nz,None))]:
                v=values[:,m,sl]; ratio=v/np.maximum(np.median(v,axis=1,keepdims=True),1e-12)
                summary['groups'][f'{stage}/{name}/{region}']={
                    'quantiles':dict(zip(map(str,quantiles),map(float,np.quantile(v,quantiles)))),
                    'max_over_median_quantiles':dict(zip(map(str,quantiles),map(float,np.quantile(ratio.max(axis=1),quantiles)))),
                    'token_fraction_over_ratio':{str(k):float((ratio>k).mean()) for k in [2,3,5,10]},
                    'sample_fraction_any_over_ratio':{str(k):float((ratio>k).any(axis=1).mean()) for k in [2,3,5,10]}}
    (out/'summary.json').write_text(json.dumps(summary,indent=2))
    (out/'samples.json').write_text(json.dumps(samples,indent=2))
    fig,axes=plt.subplots(2,2,figsize=(12,8))
    for row,(stage,values) in enumerate([('Before final LayerNorm',norms[:,-1]),('After final LayerNorm',normalized)]):
        for m,name in enumerate(['RGB','TIR']):
            ax=axes[row,m]
            for region,sl in [('template',slice(0,nz)),('search',slice(nz,None))]:
                ax.hist(values[:,m,sl].ravel(),bins=100,histtype='step',density=True,label=region)
            ax.set(title=f'{name}: {stage}',xlabel='Token L2 norm',ylabel='Density (log scale)',yscale='log')
            ax.legend()
    fig.suptitle(f'Baseline: {len(samples)} GT-centered samples / {summary["sequence_count"]} sequences')
    fig.tight_layout();fig.savefig(out/'norm_distribution.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    for m,name in enumerate(['RGB','TIR']):
        for region,sl in [('template',slice(0,nz)),('search',slice(nz,None))]:
            v=norms[:,:,m,sl];ratios=v.max(axis=-1)/np.maximum(np.median(v,axis=-1),1e-12)
            axes[0].plot(range(1,13),np.median(v,axis=(0,2)),label=f'{name} {region}')
            axes[1].plot(range(1,13),np.median(ratios,axis=0),label=f'{name} {region}')
    axes[0].set(ylabel='Median raw L2 norm',xlabel='Block output (1-based)')
    axes[1].set(ylabel='Median per-sample max / median',xlabel='Block output (1-based)')
    for ax in axes:ax.legend();ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(out/'norm_by_layer.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(4,4,figsize=(12,11))
    for m in range(2):
        v=norms[:,-1,m,nz:];ratio=v.max(axis=1)/np.median(v,axis=1)
        worst=np.argsort(ratio)[-2:][::-1]
        for k,s in enumerate(worst):
            row=m*2+k
            axes[row,0].imshow(crops[s][:,:,3*m:3*m+3]);axes[row,0].set_title(f'{["RGB","TIR"][m]} {samples[s]["sequence"]}\nframe {samples[s]["frame_1based"]}',fontsize=9)
            for col,layer in enumerate([3,7,11],1):
                im=axes[row,col].imshow(norms[s,layer,m,nz:].reshape(16,16),cmap='magma')
                axes[row,col].set_title(f'Block {layer+1}, raw norm');fig.colorbar(im,ax=axes[row,col],shrink=.7)
            for ax in axes[row]:ax.set_xticks([]);ax.set_yticks([])
    fig.suptitle('Largest final search max/median examples (selected extremes, not random examples)')
    fig.tight_layout();fig.savefig(out/'extreme_search_maps.png',dpi=160);plt.close(fig)
    print('TOKEN_NORM_ANALYSIS_COMPLETE',json.dumps(summary),flush=True)

if __name__ == '__main__':
    main()
