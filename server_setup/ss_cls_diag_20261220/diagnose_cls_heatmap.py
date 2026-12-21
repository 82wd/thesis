"""Read-only diagnostic: Patch-to-CLS cosine heatmaps & Point-in-Box (LAST-ViT metric)
comparing SS_WEIGHT=0.1 vs SS_WEIGHT=5.0 ep60 checkpoints on LasHeR test sequences.
"""
import hashlib
import json
import os
from pathlib import Path
import random
import sys

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import torch
import torch.nn.functional as F

BASE = Path('/nas/liziyan103/seatrack')
CODE = BASE / 'training_runs/20261214_ss_cls/code'
DATA = BASE / 'datasets/lasher/testingset'
OUT = Path(__file__).resolve().parent / 'results'
OUT.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(CODE))
from lib.config.seatrack.config import cfg, update_config_from_file
from lib.models.seatrack import build_seatrack
from lib.test.tracker.data_utils import PreprocessorMM
from lib.train.dataset.depth_utils import get_x_frame
from lib.train.data.processing_utils import sample_target

CKPTS = {
    'w0.1': {
        'path': BASE / 'training_runs/20261214_ss_cls/full/checkpoints/rgbt_ss_cls_train/SEATrack_ep0060.pth.tar',
        'sha256': '258ceacd3bcb4c47297bbd5e09a6ac7033fa3645564ee2956c509c14f2dad309',
    },
    'w5.0': {
        'path': BASE / 'training_runs/20261217_ss_cls_w5/full/checkpoints/rgbt_ss_cls_w5_train/SEATrack_ep0060.pth.tar',
        'sha256': '6b959bea7a6099509f115cb547b25ed17d0a3b5fbf21db305b25525b5e6cddac',
    },
}
LAYERS = [3, 5, 7, 9, 11]


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def load_model(ckpt_info, device):
    digest = sha256_file(ckpt_info['path'])
    assert digest == ckpt_info['sha256'], f"SHA mismatch: {digest}"
    from copy import deepcopy
    c = deepcopy(cfg)
    update_config_from_file(str(CODE / 'experiments/seatrack/rgbt_ss_cls.yaml'), c)
    net = build_seatrack(c, training=False)
    state = torch.load(str(ckpt_info['path']), map_location='cpu')['net']
    net.load_state_dict(state, strict=True)
    net.to(device).eval()
    return net, c


def extract_layer_cls_sims(net, z_tensor, x_tensor):
    """Run backbone forward and capture search patch-to-CLS cosine maps at LAYERS."""
    bb = net.backbone
    captured = {}
    handles = []

    def make_hook(layer_idx):
        def pre_hook(module, inputs):
            streams = inputs[0]
            lens_z = bb.pos_embed_z.shape[1]
            rgb_s = streams[0][:, lens_z:-1]
            rgb_c = streams[0][:, -1:]
            tir_s = streams[1][:, lens_z:-1]
            tir_c = streams[1][:, -1:]
            rgb_sim = (F.normalize(rgb_s.float(), dim=-1) * F.normalize(rgb_c.float(), dim=-1)).sum(dim=-1)
            tir_sim = (F.normalize(tir_s.float(), dim=-1) * F.normalize(tir_c.float(), dim=-1)).sum(dim=-1)
            captured[layer_idx] = (
                rgb_sim[0].detach().cpu().numpy().reshape(16, 16),
                tir_sim[0].detach().cpu().numpy().reshape(16, 16),
            )
        return pre_hook

    for l in LAYERS:
        handles.append(bb.blocks[l].register_forward_pre_hook(make_hook(l)))
    try:
        with torch.no_grad():
            net.backbone(z=z_tensor, x=x_tensor, compute_ss=False)
    finally:
        for h in handles:
            h.remove()
    return captured


def gt_box_in_crop(gt_xywh, prev_xywh, resize_factor, output_sz):
    """Project current GT xywh into cropped 256x256 search image coordinates -> [x1,y1,x2,y2] in [0,16]."""
    px, py, pw, ph = prev_xywh
    cx_prev, cy_prev = px + pw / 2.0, py + ph / 2.0
    gx, gy, gw, gh = gt_xywh
    # sample_target uses: x_crop = (x - cx_prev) * resize_factor + output_sz / 2
    x1 = ((gx - cx_prev) * resize_factor + output_sz / 2.0) / 16.0
    y1 = ((gy - cy_prev) * resize_factor + output_sz / 2.0) / 16.0
    x2 = ((gx + gw - cx_prev) * resize_factor + output_sz / 2.0) / 16.0
    y2 = ((gy + gh - cy_prev) * resize_factor + output_sz / 2.0) / 16.0
    return np.clip([x1, y1, x2, y2], 0.0, 16.0)


def make_fg_mask(box16):
    x1, y1, x2, y2 = box16
    mask = np.zeros((16, 16), dtype=bool)
    ix1, iy1 = int(np.floor(x1)), int(np.floor(y1))
    ix2, iy2 = int(np.ceil(x2)), int(np.ceil(y2))
    ix1, iy1 = max(0, min(15, ix1)), max(0, min(15, iy1))
    ix2, iy2 = max(ix1 + 1, min(16, ix2)), max(iy1 + 1, min(16, iy2))
    mask[iy1:iy2, ix1:ix2] = True
    return mask


def main():
    torch.set_num_threads(2)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    rng = random.Random(20261220)
    seqs = sorted(p.name for p in DATA.iterdir() if p.is_dir())
    chosen = rng.sample(seqs, 24)
    preprocessor = PreprocessorMM()

    models = {}
    for tag, info in CKPTS.items():
        models[tag], c = load_model(info, device)

    stats = {
        tag: {
            l: {'pib_rgb': [], 'pib_tir': [], 'fg_rgb': [], 'bg_rgb': [], 'fg_tir': [], 'bg_tir': [],
                'mse_fg': [], 'mse_bg': [], 'std_rgb': [], 'std_tir': []}
            for l in LAYERS
        }
        for tag in CKPTS
    }
    vis_samples = []

    for s_idx, seq in enumerate(chosen):
        seq_dir = DATA / seq
        rgb_list = sorted((seq_dir / 'visible').glob('*.jpg'))
        tir_list = sorted((seq_dir / 'infrared').glob('*.jpg'))
        gt = np.loadtxt(seq_dir / 'visible.txt', delimiter=',')
        n = min(len(rgb_list), len(tir_list), len(gt))
        if n < 15:
            continue
        # Template from frame 0
        img0 = get_x_frame(str(rgb_list[0]), str(tir_list[0]), dtype='rgbrgb')
        z_crop, _, z_mask = sample_target(img0, gt[0].tolist(), 2.0, output_sz=128)
        z_tensor = preprocessor.process(z_crop)

        frame_ids = sorted(set(int(round(f)) for f in np.linspace(10, min(n - 1, 160), 4)))
        for fid in frame_ids:
            if gt[fid][2] <= 1 or gt[fid][3] <= 1 or gt[fid - 1][2] <= 1 or gt[fid - 1][3] <= 1:
                continue
            img = get_x_frame(str(rgb_list[fid]), str(tir_list[fid]), dtype='rgbrgb')
            x_crop, resize_factor, _ = sample_target(img, gt[fid - 1].tolist(), 4.0, output_sz=256)
            x_tensor = preprocessor.process(x_crop)
            box16 = gt_box_in_crop(gt[fid], gt[fid - 1], resize_factor, 256)
            fg_mask = make_fg_mask(box16)
            bg_mask = ~fg_mask
            if not bg_mask.any():
                continue

            per_tag_l11 = {}
            for tag, net in models.items():
                caps = extract_layer_cls_sims(net, z_tensor, x_tensor)
                for l in LAYERS:
                    rmap, tmap = caps[l]
                    r_max = np.unravel_index(np.argmax(rmap), (16, 16))
                    t_max = np.unravel_index(np.argmax(tmap), (16, 16))
                    st = stats[tag][l]
                    st['pib_rgb'].append(float(fg_mask[r_max]))
                    st['pib_tir'].append(float(fg_mask[t_max]))
                    st['fg_rgb'].append(float(rmap[fg_mask].mean()))
                    st['bg_rgb'].append(float(rmap[bg_mask].mean()))
                    st['fg_tir'].append(float(tmap[fg_mask].mean()))
                    st['bg_tir'].append(float(tmap[bg_mask].mean()))
                    diff2 = (rmap - tmap) ** 2
                    st['mse_fg'].append(float(diff2[fg_mask].mean()))
                    st['mse_bg'].append(float(diff2[bg_mask].mean()))
                    st['std_rgb'].append(float(rmap.std()))
                    st['std_tir'].append(float(tmap.std()))
                per_tag_l11[tag] = caps[11]

            if len(vis_samples) < 4 and fid == frame_ids[1]:
                vis_samples.append({
                    'seq': seq, 'fid': fid,
                    'rgb': x_crop[:, :, :3].copy(),
                    'tir': x_crop[:, :, 3:].copy(),
                    'box16': box16,
                    'w0.1': per_tag_l11['w0.1'],
                    'w5.0': per_tag_l11['w5.0'],
                })

    summary = {'sequences': len(chosen), 'layers': LAYERS, 'metrics': {}}
    for tag in CKPTS:
        summary['metrics'][tag] = {}
        for l in LAYERS:
            st = stats[tag][l]
            summary['metrics'][tag][str(l)] = {
                'n_frames': len(st['pib_rgb']),
                'PiB_RGB_pct': round(100.0 * float(np.mean(st['pib_rgb'])), 2),
                'PiB_TIR_pct': round(100.0 * float(np.mean(st['pib_tir'])), 2),
                'fg_minus_bg_RGB': round(float(np.mean(st['fg_rgb']) - np.mean(st['bg_rgb'])), 5),
                'fg_minus_bg_TIR': round(float(np.mean(st['fg_tir']) - np.mean(st['bg_tir'])), 5),
                'mean_RGB': round(float(np.mean(st['bg_rgb'])), 4),
                'std_RGB': round(float(np.mean(st['std_rgb'])), 5),
                'std_TIR': round(float(np.mean(st['std_tir'])), 5),
                'mse_fg': round(float(np.mean(st['mse_fg'])), 6),
                'mse_bg': round(float(np.mean(st['mse_bg'])), 6),
            }

    (OUT / 'summary.json').write_text(json.dumps(summary, indent=2))
    print('SUMMARY_JSON:', json.dumps(summary, indent=2), flush=True)

    # Plot 4 representative samples (block 11 input)
    if vis_samples:
        fig, axes = plt.subplots(len(vis_samples), 6, figsize=(15.5, 2.7 * len(vis_samples)), dpi=200)
        if len(vis_samples) == 1:
            axes = axes[None, :]
        titles = ['RGB Search + GT', 'TIR Search + GT', 'w=0.1 RGB->CLS (L11)', 'w=0.1 TIR->CLS (L11)',
                  'w=5.0 RGB->CLS (L11)', 'w=5.0 TIR->CLS (L11)']
        for r, item in enumerate(vis_samples):
            x1, y1, x2, y2 = item['box16'] * 16.0
            bx1, by1, bx2, by2 = item['box16']
            for c_idx, img in enumerate([item['rgb'], item['tir']]):
                ax = axes[r, c_idx]
                ax.imshow(img)
                ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor='lime', lw=1.8))
                if r == 0:
                    ax.set_title(titles[c_idx], fontsize=9.5, fontweight='bold')
                if c_idx == 0:
                    ax.set_ylabel(f"{item['seq']}\nframe {item['fid']}", fontsize=8.5)
                ax.set_xticks([]); ax.set_yticks([])

            maps = [item['w0.1'][0], item['w0.1'][1], item['w5.0'][0], item['w5.0'][1]]
            for m_idx, hm in enumerate(maps):
                ax = axes[r, 2 + m_idx]
                im = ax.imshow(hm, cmap='RdBu_r', vmin=-0.5, vmax=0.5)
                ax.add_patch(Rectangle((bx1 - 0.5, by1 - 0.5), bx2 - bx1, by2 - by1,
                                       fill=False, edgecolor='lime', lw=1.6))
                mx = np.unravel_index(np.argmax(hm), (16, 16))
                ax.plot(mx[1], mx[0], marker='*', color='yellow', markersize=7, markeredgecolor='black', mew=0.5)
                if r == 0:
                    ax.set_title(titles[2 + m_idx], fontsize=9.5, fontweight='bold')
                ax.set_xticks([]); ax.set_yticks([])
        plt.tight_layout()
        fig.savefig(OUT / 'cls_heatmaps_L11.png', dpi=200, bbox_inches='tight', facecolor='white')
        plt.close(fig)
        print('HEATMAP_SAVED', OUT / 'cls_heatmaps_L11.png', flush=True)
    print('DIAG_COMPLETE', flush=True)


if __name__ == '__main__':
    main()
