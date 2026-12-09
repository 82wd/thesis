"""Attach existing output-swap diagnostics to spatial examples; no new inference."""
import argparse,json
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--source',required=True);p.add_argument('--output',required=True);p.add_argument('--swaps',required=True);a=p.parse_args()
src=Path(a.source);out=Path(a.output)
metrics=json.loads((src/'metrics.json').read_text());lookup={(r['sequence'],r['frame'],r['condition'],r['mode']):r for r in metrics}
base=[r for r in metrics if r['condition']=='original' and r['mode']=='direct']
swaps=json.loads(Path(a.swaps).read_text());swaps={(r['sequence'],r['frame']):r for r in swaps if r['candidate']=='attenuate_TL_0.75/direct'}
cases=json.loads((out/'spatial_cases.json').read_text());rows=[]
for c in cases:
 seq=c['sequence'];frame=c['frame'];b=lookup[(seq,frame,'original','direct')];d=lookup[(seq,frame,'attenuate_TL_0.75','direct')];r=lookup[(seq,frame,'attenuate_TL_0.75','rms')];sw=swaps[(seq,frame)]
 assert abs(sw['full_iou']-d['iou'])<1e-10
 rows.append(dict(**c,baseline=b,direct=d,rms=r,classification_only_iou=sw['classification_only_iou'],regression_only_iou=sw['regression_only_iou']))
summary=dict(samples=len(base),raw_background_exceeds_target_frames=sum(r['raw_margin']<0 for r in base),hann_background_exceeds_target_frames=sum(r['hann_margin']<0 for r in base),baseline_iou_below_half_frames=sum(r['iou']<.5 for r in base),case_details=rows,limits='Classification/regression swaps are prior artificial diagnostic combinations; effects not additive. Background excludes GT dilation; a response peak can be in the ignored band.')
(out/'case_details.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
print({k:v for k,v in summary.items() if k!='case_details'})
for r in rows:
 if r['sequence']=='2boysup' or 'posthoc_top_iou' in r['tags']:print(r['sequence'],r['frame'],'IoU base/direct/rms/C/R',*[r[k]['iou'] for k in ['baseline','direct','rms']],r['classification_only_iou'],r['regression_only_iou'],'raw margins',r['baseline']['raw_margin'],r['direct']['raw_margin'])
