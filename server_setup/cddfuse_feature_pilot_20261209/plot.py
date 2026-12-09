"""CPU figures from completed fixed-epoch pilot; no further optimization."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import argparse,json
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from module import Adapter
p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--source',required=True);a=p.parse_args();root=Path(a.output);pics=root/'figures';pics.mkdir(exist_ok=True)
summary=json.loads((root/'summary.json').read_text());assert summary['state']=='COMPLETE'
h=json.loads((root/'history.json').read_text());colors={'ordinary':'#5577aa','split':'#d99632','correlation':'#41a17d'}
fig,axes=plt.subplots(1,3,figsize=(15,4),constrained_layout=True)
for kind,color in colors.items():
 for ax,key,title in zip(axes,['validation_iou','base_cc','detail_cc'],['Diagnostic validation IoU','Base cross-modal CC','Detail cross-modal CC']):
  epochs=sorted({r['epoch'] for r in h if r['stage']=='tracking' and r['arm']==kind});values=np.array([[r[key] for r in h if r['stage']=='tracking' and r['arm']==kind and r['epoch']==e] for e in epochs]);mean=values.mean(1);std=values.std(1);ax.plot(epochs,mean,color=color,label=kind);ax.fill_between(epochs,mean-std,mean+std,color=color,alpha=.15);ax.set_title(title);ax.set_xlabel('Fixed task epoch');ax.legend(fontsize=8)
axes[0].axhline(summary['baseline']['validation_iou'],color='black',linestyle='--',label='baseline');axes[0].legend(fontsize=8)
fig.suptitle('Exploratory fixed-crop pilot; mean +/- seed SD; NOT closed-loop benchmark')
fig.savefig(pics/'training_curves.png',dpi=160,bbox_inches='tight');plt.close(fig)
protocol=json.loads((root/'protocol.json').read_text());seq=protocol['validation_sequences'][0];samples=json.loads((Path(a.source)/'samples.json').read_text());meta=min((s for s in samples if s['sequence']==seq),key=lambda s:s['frame']);ident=f'{seq}_{meta["frame"]:06d}'
with np.load(Path(a.source)/'features'/f'{ident}.npz') as z:r=torch.from_numpy(z['rgb'][0].T.reshape(1,768,16,16).copy());t=torch.from_numpy(z['tir'][0].T.reshape(1,768,16,16).copy())
allmaps=[]
with torch.no_grad():
 for kind in colors:
  state=torch.load(root/f'{kind}_seed{summary["seeds"][0]}_final.pt',map_location='cpu');model=Adapter(kind);model.load_state_dict(state['adapter']);model.eval();f,parts=model(r,t);br,dr,bt,dt=parts
  allmaps.append([v.square().mean(1)[0].sqrt().numpy() for v in [r,br,dr,t,bt,dt]])
vmax=max(float(v.max()) for group in allmaps for v in group);gt=np.asarray(meta['gt']);origin=np.asarray(meta['crop_origin']);side=meta['crop_side'];box=np.r_[(gt[:2]-origin)/side,gt[2:]/side]
fig,axes=plt.subplots(3,6,figsize=(17,9),constrained_layout=True)
for i,kind in enumerate(colors):
 for j,title in enumerate(['RGB original','RGB B','RGB D','TIR original','TIR B','TIR D']):
  ax=axes[i,j];im=ax.imshow(allmaps[i][j],vmin=0,vmax=vmax,cmap='magma',interpolation='nearest',extent=(0,1,1,0));ax.set_title(kind+'\n'+title,fontsize=10);ax.add_patch(Rectangle(box[:2],box[2],box[3],fill=False,edgecolor='#00ff66'));ax.set_xticks([]);ax.set_yticks([])
fig.colorbar(im,ax=axes,shrink=.7,label='Channel RMS, shared scale')
fig.suptitle(f'{ident} | alphabetically first validation sequence, earliest sampled frame | seed {summary["seeds"][0]}\nB/D are learned branches, NOT guaranteed low/high Fourier bands; green GT')
fig.savefig(pics/'learned_branches.png',dpi=150,bbox_inches='tight');plt.close(fig)
print('FIGURES_COMPLETE',flush=True)
