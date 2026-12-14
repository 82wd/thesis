#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Read-only progress dashboard for 20261213_dynamic_frequency (stdlib only)."""
import argparse
from datetime import datetime, timedelta, timezone
import math
from pathlib import Path
import re
import subprocess
import sys
import time

DEFAULT_ROOT = Path('/nas/liziyan103/seatrack/training_runs/20261213_dynamic_frequency')
RUNS = ('learned_s0', 'control_s0', 'learned_s1', 'control_s1')
TOTAL_EPOCHS = 20
STATS_RE = re.compile(r'^\[(train|val):\s*(\d+),\s*(\d+)\s*/\s*(\d+)\](.*)$', re.M)
VALUE_RE = r'([-+]?\d+(?:\.\d*)?(?:[eE][-+]?\d+)?|nan|inf|-inf)'
EPOCH_TIME_RE = re.compile(r'^Epoch Time:\s*(\d+):(\d+):(\d+(?:\.\d+)?)', re.M)
BJ_TZ = timezone(timedelta(hours=8))


def read_tail(path, limit=524288):
    try:
        with path.open('rb') as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - limit))
            return f.read().decode('utf-8', errors='replace')
    except FileNotFoundError:
        return ''


def extract_metric(text, key):
    m = re.search(r'(?<![\w/])' + re.escape(key) + r':\s*' + VALUE_RE, text)
    return float(m.group(1)) if m else None


def fmt_val(v, digits=4):
    if v is None or not math.isfinite(v):
        return '—'
    return f'{v:.{digits}f}'


def fmt_duration(seconds):
    if seconds is None or not math.isfinite(seconds) or seconds < 0:
        return '暂无'
    secs = int(seconds)
    h, rem = divmod(secs, 3600)
    m, s = divmod(rem, 60)
    if h >= 24:
        d, h = divmod(h, 24)
        return f'{d}天{h}小时{m}分'
    if h > 0:
        return f'{h}小时{m}分'
    return f'{m}分{s}秒'


def progress_bar(frac, width=22):
    frac = max(0.0, min(1.0, frac))
    filled = int(round(frac * width))
    return '[' + '#' * filled + '-' * (width - filled) + f'] {frac * 100:5.1f}%'


def query_gpu(gpu_id):
    try:
        out = subprocess.check_output(
            ['nvidia-smi', '-i', str(gpu_id),
             '--query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu',
             '--format=csv,noheader,nounits'],
            stderr=subprocess.DEVNULL, timeout=5
        ).decode('utf-8', errors='replace').strip()
        parts = [p.strip() for p in out.split(',')]
        if len(parts) == 5:
            return f'GPU {gpu_id} ({parts[0]}) | 显存 {parts[1]}/{parts[2]} MiB | 利用率 {parts[3]}% | 温度 {parts[4]}°C'
    except Exception:
        pass
    return f'GPU {gpu_id}: 无法读取 nvidia-smi'


def query_procs():
    try:
        out = subprocess.check_output(['ps', '-eo', 'pid,pcpu,pmem,etime,args'],
                                      stderr=subprocess.DEVNULL, timeout=5).decode('utf-8', errors='replace')
        active = {}
        for line in out.splitlines():
            if 'train_dynfreq.py' in line and 'grep' not in line:
                m_mode = re.search(r'--mode\s+(learned|control)', line)
                m_seed = re.search(r'--seed\s+(\d+)', line)
                if m_mode and m_seed:
                    tag = f'{m_mode.group(1)}_s{m_seed.group(1)}'
                    parts = line.split(None, 4)
                    active[tag] = {'pid': parts[0], 'cpu': parts[1], 'etime': parts[3]}
        return active
    except Exception:
        return {}


def parse_run(root, tag, active_procs):
    run_dir = root / tag
    status_file = run_dir / 'status'
    log_file = run_dir / 'train.log'
    status = status_file.read_text(encoding='utf-8', errors='replace').strip() if status_file.exists() else 'PENDING'
    text = read_tail(log_file)
    mtime_age = None
    if log_file.exists():
        mtime_age = max(0.0, time.time() - log_file.stat().st_mtime)

    last_train = None
    last_val = None
    last_any = None
    keys = ('Loss/total', 'IoU', 'FPS', 'TotalTime',
            'DynFreq/rgb_low', 'DynFreq/rgb_high', 'DynFreq/low_std', 'DynFreq/high_std')
    for m in STATS_RE.finditer(text):
        phase, ep, b, bs, vals = m.groups()
        row = {
            'phase': phase,
            'epoch': int(ep),
            'batch': int(b),
            'batches': int(bs),
            'metrics': {k: extract_metric(vals, k) for k in keys},
        }
        if phase == 'train':
            last_train = row
        else:
            last_val = row
        last_any = row

    # Estimate ETA from recent Epoch Time or current TotalTime
    eta_sec = None
    frac = 0.0
    if status == 'TRAIN_COMPLETE' or 'Finished training!' in text:
        frac = 1.0
        eta_sec = 0.0
    elif last_any is not None:
        ep = last_any['epoch']
        b_frac = last_any['batch'] / max(1, last_any['batches'])
        if last_any['phase'] == 'train':
            frac = ((ep - 1) + b_frac) / TOTAL_EPOCHS
        else:
            frac = ep / TOTAL_EPOCHS
        ep_times = [int(h) * 3600 + int(m) * 60 + float(s) for h, m, s in EPOCH_TIME_RE.findall(text)]
        if ep_times:
            avg_ep = sum(ep_times[-3:]) / len(ep_times[-3:])
            eta_sec = max(0.0, (1.0 - frac) * TOTAL_EPOCHS * avg_ep)
        else:
            tt = last_any['metrics'].get('TotalTime')
            if tt and tt > 0:
                rem_batches = (TOTAL_EPOCHS - ep) * last_any['batches'] + (last_any['batches'] - last_any['batch'])
                eta_sec = rem_batches * tt

    ckpts = sorted((run_dir / 'full' / 'checkpoints').rglob('*.pth.tar')) if (run_dir / 'full' / 'checkpoints').exists() else []
    ckpt_names = [c.name for c in ckpts]

    stale = (status == 'TRAINING' and mtime_age is not None and mtime_age > 300)
    has_err = any(tok in text for tok in ('Traceback (most recent call last):', 'CUDA out of memory', 'Training crashed'))
    return {
        'tag': tag,
        'status': status,
        'proc': active_procs.get(tag),
        'mtime_age': mtime_age,
        'stale': stale,
        'has_err': has_err,
        'frac': frac,
        'eta_sec': eta_sec,
        'train': last_train,
        'val': last_val,
        'last': last_any,
        'ckpts': ckpt_names,
    }


def render(root, gpu_id):
    now = datetime.now(BJ_TZ).strftime('%Y-%m-%d %H:%M:%S CST')
    active_procs = query_procs()
    infos = [parse_run(root, tag, active_procs) for tag in RUNS]
    total_frac = sum(i['frac'] for i in infos) / len(infos)

    lines = []
    lines.append('=' * 86)
    lines.append(f'  DynamicFrequencyFusion 训练进度看板   |   {now}')
    lines.append(f'  目录: {root}')
    lines.append(f'  {query_gpu(gpu_id)}')
    lines.append(f'  总进度 (4组×20轮): {progress_bar(total_frac, 30)}')
    lines.append('=' * 86)

    for info in infos:
        tag = info['tag']
        st = info['status']
        if info['has_err']:
            st += ' [ERROR]'
        elif info['stale']:
            st += f' [停更 {fmt_duration(info["mtime_age"])}]'
        proc_str = f'PID {info["proc"]["pid"]} (运行 {info["proc"]["etime"]})' if info['proc'] else '未运行'
        lines.append(f'▶ {tag:<12} | 状态: {st:<16} | 进程: {proc_str}')

        if info['last'] is not None:
            last = info['last']
            ep_str = f'{last["phase"]} ep {last["epoch"]:>2}/{TOTAL_EPOCHS} ({last["batch"]:>4}/{last["batches"]})'
            fps = fmt_val(last['metrics'].get('FPS'), 1)
            eta = fmt_duration(info['eta_sec'])
            lines.append(f'  进度: {progress_bar(info["frac"])}  {ep_str}  | FPS: {fps} | 预计剩余: {eta}')
        else:
            lines.append(f'  进度: {progress_bar(info["frac"])}  尚未产出批次日志')

        if info['train'] is not None:
            tm = info['train']['metrics']
            t_line = f'  训练(ep{info["train"]["epoch"]:>2}): Loss={fmt_val(tm["Loss/total"], 4)}  IoU={fmt_val(tm["IoU"], 4)}'
            if tag.startswith('learned'):
                t_line += (f'  | α_L={fmt_val(tm["DynFreq/rgb_low"], 4)} (±{fmt_val(tm["DynFreq/low_std"], 4)})'
                           f'  α_H={fmt_val(tm["DynFreq/rgb_high"], 4)} (±{fmt_val(tm["DynFreq/high_std"], 4)})')
            lines.append(t_line)

        if info['val'] is not None:
            vm = info['val']['metrics']
            v_line = f'  验证(ep{info["val"]["epoch"]:>2}): Loss={fmt_val(vm["Loss/total"], 4)}  IoU={fmt_val(vm["IoU"], 4)}'
            if tag.startswith('learned'):
                v_line += (f'  | α_L={fmt_val(vm["DynFreq/rgb_low"], 4)} (±{fmt_val(vm["DynFreq/low_std"], 4)})'
                           f'  α_H={fmt_val(vm["DynFreq/rgb_high"], 4)} (±{fmt_val(vm["DynFreq/high_std"], 4)})')
            lines.append(v_line)

        if info['ckpts']:
            lines.append(f'  权重: {", ".join(info["ckpts"])}')
        lines.append('-' * 86)

    lines.append('提示: 按 Ctrl+C 退出看板（不影响后台训练）；tmux 内按 Ctrl+B 再按 0/1 切换训练/看板窗口。')
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description='DynamicFrequencyFusion training progress monitor')
    parser.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--interval', type=float, default=10.0)
    parser.add_argument('--once', action='store_true')
    args = parser.parse_args()

    try:
        while True:
            out = render(args.root, args.gpu)
            if not args.once:
                sys.stdout.write('\033[2J\033[H')
            sys.stdout.write(out + '\n')
            sys.stdout.flush()
            if args.once:
                break
            time.sleep(args.interval)
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()
