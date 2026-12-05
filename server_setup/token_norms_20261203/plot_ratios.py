"""Plot per-sample-normalized distributions from analyze.py raw measurements."""
import argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('results',type=Path)
a=p.parse_args()
v=np.load(a.results/'token_norms.npz')['pre_ln'][:,-1]
fig,axes=plt.subplots(1,2,figsize=(11,4))
for m,name in enumerate(['RGB','TIR']):
    for region,sl in [('template',slice(0,64)),('search',slice(64,None))]:
        values=v[:,m,sl]
        assert np.isfinite(values).all() and (values>0).all()
        ratios=values/np.median(values,axis=1,keepdims=True)
        axes[m].hist(ratios.ravel(),bins=100,density=True,histtype='step',label=region)
    axes[m].set(title=f'{name}: final block before LayerNorm',xlabel='Norm / same-sample region median',ylabel='Density (log scale)',yscale='log')
    axes[m].legend()
fig.suptitle('Relative norms: accounts for differences in scale between images')
fig.tight_layout()
fig.savefig(a.results/'relative_norm_distribution.png',dpi=180)
