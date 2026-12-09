"""Fixed hypotheses on fresh sequences with controlled horizontal crop shifts."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys


def save_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False))
    tmp.replace(path)


def conditions():
    return [('original',(1.,1.,1.,1.),'baseline'),
            ('mix_0.75_0.5',(1.5,1.,.5,1.),'separate'),
            ('mix_0.75_0.75',(1.5,1.5,.5,.5),'uniform'),
            ('attenuate_TL_0.75',(1.,1.,.75,1.),'attenuation'),
            ('attenuate_TL_0.5',(1.,1.,.5,1.),'attenuation')]


def iou(a, b):
    left = max(a[0], b[0]); top = max(a[1], b[1])
    right = min(a[0]+a[2], b[0]+b[2]); bottom = min(a[1]+a[3], b[1]+b[3])
    area = max(0., right-left) * max(0., bottom-top)
    return area / max(1e-12, a[2]*a[3]+b[2]*b[3]-area)


def masks(gt_crop, grid=16):
    import numpy as np
    yy, xx = np.meshgrid((np.arange(grid)+.5)/grid,
                         (np.arange(grid)+.5)/grid, indexing='ij')
    x, y, w, h = gt_crop
    target = (xx >= x) & (xx < x+w) & (yy >= y) & (yy < y+h)
    fallback = not target.any()
    if fallback:
        target.flat[np.argmin((xx-x-w/2)**2+(yy-y-h/2)**2)] = True
    bg = ~((xx >= x-1/grid) & (xx < x+w+1/grid) &
           (yy >= y-1/grid) & (yy < y+h+1/grid))
    bg &= ~target
    return target, bg, fallback


def decompose(rgb, tir, grid=16, cutoff=.25):
    import torch
    low = (torch.fft.fftfreq(grid, device=rgb.device)[:, None].square() +
           torch.fft.rfftfreq(grid, device=rgb.device)[None, :].square()) <= cutoff**2
    parts = []
    for feat in [rgb, tir]:
        spec = torch.fft.rfft2(feat.float().transpose(1, 2).reshape(1, -1, grid, grid))
        lf = torch.fft.irfft2(spec*low, s=(grid, grid)).flatten(2).transpose(1, 2)
        # Use a complementary residual to preserve exact reconstruction.
        parts.extend([lf, feat.float()-lf])
    return parts


def aggregate(rows):
    import numpy as np
    # Require all three crop states for each frame before a paired comparison.
    observed={}
    for r in rows:observed.setdefault((r['sequence'],r['frame']),set()).add(r['shift'])
    paired_frames={key for key,value in observed.items() if value=={-.15,0.,.15}}
    data=[r for r in rows if (r['sequence'],r['frame']) in paired_frames]
    seqs=sorted({r['sequence'] for r in data})
    assert seqs, 'No complete crop triplets'
    seq_rows=[]
    for seq in seqs:
        for mode in ['direct','rms']:
            for name,weights,family in conditions():
                for shift in [-.15,0.,.15]:
                    values=[r for r in data if r['sequence']==seq and r['mode']==mode and r['condition']==name and r['shift']==shift]
                    record=dict(sequence=seq,mode=mode,condition=name,shift=shift,frames=len(values))
                    for field in ['iou','raw_margin','hann_margin']:
                        v=[r[field] for r in values if r[field] is not None]
                        record[field]=float(np.mean(v)) if v else None
                    seq_rows.append(record)
    lookup={(r['sequence'],r['mode'],r['condition'],r['shift']):r for r in seq_rows}
    groups=[]
    def effect(values):
        v=np.asarray(values);rng=np.random.default_rng(20261210)
        boot=rng.choice(v,size=(2000,len(v)),replace=True).mean(axis=1)
        return dict(mean=float(v.mean()),ci95=np.quantile(boot,[.025,.975]).tolist(),improved=int((v>1e-6).sum()),degraded=int((v< -1e-6).sum()))
    for mode in ['direct','rms']:
        for name,weights,family in conditions():
            for shift in [-.15,0.,.15]:
                values=[lookup[(seq,mode,name,shift)]['iou'] for seq in seqs]
                delta=[lookup[(seq,mode,name,shift)]['iou']-lookup[(seq,mode,'original',shift)]['iou'] for seq in seqs]
                groups.append(dict(mode=mode,condition=name,shift=shift,mean_iou=float(np.mean(values)),difference_vs_baseline=effect(delta)))
    interaction=[]
    for mode in ['direct','rms']:
        for name,weights,family in conditions()[1:]:
            values=[]
            for seq in seqs:
                def delta(shift):return lookup[(seq,mode,name,shift)]['iou']-lookup[(seq,mode,'original',shift)]['iou']
                values.append((delta(-.15)+delta(.15))/2-delta(0.))
            interaction.append(dict(mode=mode,condition=name,shift_minus_center_effect=effect(values)))
    return dict(sequence_metrics=seq_rows,groups=groups,interaction=interaction,
                complete_triplet_frames=len(paired_frames),complete_triplet_sequences=len(seqs),
                primary='direct mix_0.75_0.5 versus original; average left/right effect minus centered effect',
                selection='NONE: all candidates and crop shifts fixed before new data inference')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ['code', 'manifest', 'data', 'output']:
        p.add_argument('--'+key, required=True)
    p.add_argument('--sequences', type=int, default=24)
    p.add_argument('--frames', type=int, default=8)
    p.add_argument('--seed', type=int, default=20261210)
    p.add_argument('--smoke', action='store_true')
    a = p.parse_args()
    if a.sequences < 4 or a.sequences % 2 or a.frames < 1:
        p.error('sequences must be even and >=4; frames must be positive')
    out = Path(a.output).resolve(); out.mkdir(parents=True, exist_ok=False)
    save_json(out/'status.json', {'state':'IMPORTING', 'arguments':vars(a)})
    sys.path.insert(0, str(Path(a.code).resolve())); os.chdir(a.code)
    import numpy as np
    import torch
    from lib.config.seatrack.config import cfg, update_config_from_file
    from lib.models.seatrack import build_seatrack
    from lib.models.layers.attn import MergedLinear
    from lib.train.data.processing_utils import sample_target
    from lib.train.dataset.depth_utils import get_x_frame
    from lib.test.tracker.data_utils import PreprocessorMM
    from lib.test.utils.hann import hann2d
    from lib.utils.box_ops import clip_box
    torch.set_num_threads(2); torch.manual_seed(a.seed)
    torch.cuda.set_per_process_memory_fraction(.20)
    manifest = json.loads(Path(a.manifest).read_text())
    cp = Path(manifest['checkpoint']); sha = hashlib.sha256()
    with cp.open('rb') as stream:
        for chunk in iter(lambda:stream.read(8*1024*1024), b''): sha.update(chunk)
    assert sha.hexdigest() == manifest['sha256'], 'checkpoint SHA mismatch'
    update_config_from_file(str(Path(a.code)/'experiments/seatrack/rgbt.yaml'))
    cfg.MODEL.SS.ENABLED = False; cfg.MODEL.FREQUENCY.ENABLED = False
    cfg.MODEL.REGISTER.ENABLED = False
    assert cfg.MODEL.BACKBONE.CAT_MODE == 'direct' and not cfg.MODEL.BACKBONE.ADD_CLS_TOKEN
    assert not cfg.MODEL.BACKBONE.SEP_SEG and all(x == 1 for x in cfg.MODEL.BACKBONE.CE_KEEP_RATIO)
    model = build_seatrack(cfg, training=False)
    model.load_state_dict(torch.load(cp, map_location='cpu')['net'], strict=True)
    for module in model.modules():
        if isinstance(module, MergedLinear): module.merged = True
    model.cuda().eval(); model.requires_grad_(False)
    assert model.head_type == 'CENTER' and model.feat_sz_s == 16
    assert (model.backbone.num_patches_template, model.backbone.num_patches_search) == (64, 256)
    capture = []
    handle = model.backbone.norm.register_forward_hook(
        lambda module, inputs, output:capture.append(output[:, -256:].detach()))
    pre = PreprocessorMM(); window = hann2d(torch.tensor([16,16])).cuda()
    rng = np.random.default_rng(a.seed)
    old_root=Path('/nas/liziyan103/seatrack/evaluation_runs/frequency_diagnosis_20261209')
    excluded=set()
    for stage in ['smoke','formal']:
        excluded.update(r['sequence'] for r in json.loads((old_root/stage/'protocol.json').read_text())['sampling'])
    folders = sorted(x for x in Path(a.data).iterdir()
                     if x.is_dir() and (x/'visible.txt').is_file()
                     and x.name not in excluded | {'whitesuvturn', '1blackteacher'})
    assert len(folders) >= a.sequences
    chosen = rng.choice(len(folders), a.sequences, replace=False).tolist()
    plan = []; skipped = []
    for n, idx in enumerate(chosen):
        folder = folders[idx]; gt = np.loadtxt(folder/'visible.txt', delimiter=',', ndmin=2)
        valid = np.isfinite(gt).all(axis=1) & (gt[:, 2:] > 0).all(axis=1)
        candidates = np.flatnonzero(valid[1:] & valid[:-1])+1
        if not valid[0] or not len(candidates):
            skipped.append(dict(sequence=folder.name, reason='invalid initial GT or no adjacent GT')); continue
        frames = sorted(rng.choice(candidates, min(a.frames, len(candidates)), replace=False).tolist())
        plan.append(dict(sequence=folder.name, split='confirmation',
                         frames_1based=[j+1 for j in frames]))
    protocol = dict(arguments=vars(a), checkpoint=str(cp), sha256=sha.hexdigest(),
                    script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    source_sha256={name:hashlib.sha256((Path(a.code)/name).read_bytes()).hexdigest()
                                   for name in ['experiments/seatrack/rgbt.yaml',
                                                'lib/models/seatrack/vit_ci.py',
                                                'lib/models/seatrack/seatrack.py',
                                                'lib/models/layers/head.py',
                                                'lib/train/data/processing_utils.py']},
                    torch_version=torch.__version__, numpy_version=np.__version__,
                    cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
                    lora='historical already merged; marked merged before eval',
                    crop='first-frame template, previous-GT search; single-step, NOT closed loop',
                    split='Fresh LasHeR training sequences excluded previous smoke/formal; all confirmation, no parameter selection; baseline may have seen them',
                    cutoff=.25, condition_count=5, crop_shifts=[-.15,0.,.15], excluded_previous_sequences=sorted(excluded), amplitude_modes=['direct','rms'],
                    conditions=conditions(), sampling=plan, skipped_sequences=skipped,
                    mask_coordinates='actual rounded crop origin; grid centers (index+.5)/16',
                    decode_coordinates='original tracker nominal previous-center mapping, margin=10',
                    smoke=a.smoke)
    assert {r['split'] for r in plan} == {'confirmation'}
    save_json(out/'protocol.json', protocol)  # Frozen before inference and selection.
    (out/'features').mkdir(); (out/'maps').mkdir()
    records = []; sample_records = []; checks = []
    with torch.inference_mode():
        # Synthetic spectral checks before touching real samples.
        axis = torch.arange(16, device='cuda')
        checker = ((axis[:,None]+axis[None,:])%2*2-1).float().reshape(1,256,1)
        parts = decompose(torch.ones_like(checker), checker)
        assert parts[1].abs().max() < 1e-5 and parts[2].abs().max() < 1e-5
        assert torch.allclose(parts[0], torch.ones_like(checker))
        assert torch.allclose(parts[3], checker)
        for item in plan:
            folder = Path(a.data)/item['sequence']
            rgb_files = sorted((folder/'visible').glob('*.jpg'))
            tir_files = sorted((folder/'infrared').glob('*.jpg'))
            gt = np.loadtxt(folder/'visible.txt', delimiter=',', ndmin=2)
            assert len(rgb_files) == len(tir_files) == len(gt)
            def read(j): return get_x_frame(str(rgb_files[j]), str(tir_files[j]), dtype='rgbrgb')
            template = pre.process(sample_target(read(0), gt[0].tolist(), cfg.TEST.TEMPLATE_FACTOR,
                                                 output_sz=cfg.TEST.TEMPLATE_SIZE)[0])
            for frame in item['frames_1based']:
                for shift in [-.15,0.,.15]:
                    j = frame-1; previous = gt[j-1].copy(); image = read(j)
                    reference_side=math.ceil(math.sqrt(previous[2]*previous[3])*cfg.TEST.SEARCH_FACTOR)
                    previous[0] += shift*reference_side
                    crop, resize, _ = sample_target(image, previous.tolist(), cfg.TEST.SEARCH_FACTOR,
                                                    output_sz=cfg.TEST.SEARCH_SIZE)
                    side = cfg.TEST.SEARCH_SIZE/resize
                    origin = np.array([round(previous[0]+previous[2]/2-side/2),
                                       round(previous[1]+previous[3]/2-side/2)])
                    projected = np.r_[(gt[j,:2]-origin)/side, gt[j,2:]/side]
                    if (projected[:2]+projected[2:] <= 0).any() or (projected[:2] >= 1).any():
                        skipped.append(dict(sequence=item['sequence'], frame=frame, shift=shift, reason='GT outside search crop'))
                        continue
                    target, bg, fallback = masks(projected)
                    capture.clear(); original = model.backbone(z=template, x=pre.process(crop))[0]
                    assert len(capture) == 2
                    rgb, tir = capture
                    assert torch.equal(rgb+tir, original), 'capture does not reproduce baseline'
                    components = decompose(rgb, tir)
                    assert torch.allclose(sum(components), original, rtol=1e-5, atol=2e-6)
                    ident = f'{item["sequence"]}_{frame:06d}_{shift:+.2f}'
                    np.savez_compressed(out/'features'/f'{ident}.npz',
                                        rgb=rgb.cpu().numpy(), tir=tir.cpu().numpy())
                    smeta = dict(sequence=item['sequence'], split=item['split'], frame=frame,
                                 previous_gt=previous.tolist(), unshifted_previous_gt=gt[j-1].tolist(), shift=shift, gt=gt[j].tolist(), crop_origin=origin.tolist(),
                                 crop_side=side, target_fallback=fallback, background_available=bool(bg.any()))
                    sample_records.append(smeta)
                    baseline_head = model.forward_head(original)
                    base_rms = original.square().mean().sqrt()
                    anchor = int((baseline_head['score_map']*window).argmax())
                    raw_maps=[]; hann_maps=[]; sizes=[]; offsets=[]; labels=[]
                    for name, weights, family in conditions():
                        # Equal controls preserve original arithmetic exactly.
                        feat = original if weights == (1.,1.,1.,1.) else sum(w*c for w,c in zip(weights,components))
                        rms = feat.square().mean().sqrt()
                        assert torch.isfinite(rms) and rms > 1e-12
                        for mode in ['direct','rms']:
                            gain = 1. if mode == 'direct' else float(base_rms/rms)
                            head = model.forward_head(feat*gain)
                            raw = head['score_map']; response = raw*window
                            if name in ['original', 'mix_0.5_0.5']:
                                delta = max(float((head[k]-baseline_head[k]).abs().max())
                                            for k in ['score_map','size_map','offset_map'])
                                assert delta == 0., (name, mode, delta)
                                checks.append(delta)
                            box_norm = model.box_head.cal_bbox(response, head['size_map'], head['offset_map']).reshape(-1,4)[0]
                            center = box_norm[:2].cpu().numpy()*side + previous[:2]+previous[2:]/2-side/2
                            wh = box_norm[2:].cpu().numpy()*side
                            box = clip_box(np.r_[center-wh/2, wh].tolist(), image.shape[0], image.shape[1], margin=10)
                            raw_np=raw[0,0].cpu().numpy(); hann_np=response[0,0].cpu().numpy()
                            size_np=head['size_map'][0].cpu().numpy(); offset_np=head['offset_map'][0].cpu().numpy()
                            assert all(np.isfinite(v).all() for v in [raw_np,hann_np,size_np,offset_np,box])
                            row = dict(sequence=item['sequence'], split=item['split'], frame=frame,
                                       condition=name, family=family, mode=mode, gain=gain, shift=shift,
                                       feature_rms=float(rms), iou=iou(box,gt[j]), box=box,
                                       hann_peak_index=int(response.argmax()), raw_peak_index=int(raw.argmax()),
                                       size_at_baseline_peak=size_np.reshape(2,-1)[:,anchor].tolist(),
                                       offset_at_baseline_peak=offset_np.reshape(2,-1)[:,anchor].tolist())
                            for prefix, arr in [('raw',raw_np),('hann',hann_np)]:
                                tp=float(arr[target].max()); bp=float(arr[bg].max()) if bg.any() else None
                                row.update({prefix+'_target_peak':tp, prefix+'_background_peak':bp,
                                            prefix+'_margin':tp-bp if bp is not None else None})
                            records.append(row); labels.append(f'{name}/{mode}')
                            raw_maps.append(raw_np); hann_maps.append(hann_np); sizes.append(size_np); offsets.append(offset_np)
                    np.savez_compressed(out/'maps'/f'{ident}.npz', raw=np.stack(raw_maps), hann=np.stack(hann_maps),
                                        size=np.stack(sizes), offset=np.stack(offsets), labels=np.asarray(labels),
                                        target_mask=target, background_mask=bg)
                    save_json(out/'status.json', dict(state='RUNNING', samples=len(sample_records),
                                                     predictions=len(records), last_sample=ident))
                    print('SAMPLE_COMPLETE', ident, len(records), flush=True)
            save_json(out/'samples.json', sample_records)
            save_json(out/'metrics.json', records)
    handle.remove()
    summary = aggregate(records)
    summary.update(samples=len(sample_records), predictions=len(records), skipped=skipped,
                   identity_checks=len(checks), max_identity_error=max(checks),
                   evidence_limit='Controlled GT-state shifts on fresh training sequences; no parameter selection; not natural drift or closed-loop benchmark performance')
    save_json(out/'summary.json', summary)
    save_json(out/'status.json', dict(state='COMPLETE', samples=len(sample_records), predictions=len(records)))
    print('FREQUENCY_FOLLOWUP_COMPLETE', json.dumps(summary['interaction']), flush=True)


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        if '--output' in sys.argv:
            folder = Path(sys.argv[sys.argv.index('--output')+1]).resolve()
            if folder.exists() and not (folder/'summary.json').exists():
                save_json(folder/'status.json', dict(state='FAILED', error=repr(error)))
        raise
