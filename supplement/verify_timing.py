"""Check all external aggregate results against the saved, estimated camera curves."""
from pathlib import Path
from statistics import mean, median
from itertools import combinations
import math, json, bisect
root=Path(__file__).resolve().parent
res=json.loads((root/'synthetic_summary.json').read_text())
def delta(row,c,t):
    if c not in row['curves']:return 0.
    xs,ys=row['centres'],row['curves'][c]
    k=bisect.bisect_left(xs,t)
    if k==0:return ys[0]
    if k==len(xs):return ys[-1]
    return ys[k-1]+(ys[k]-ys[k-1])*(t-xs[k-1])/(xs[k]-xs[k-1])
def read(town,mode):
    return json.loads((root/'timing'/f'{town}_{mode}.json').read_text())['timing']
def check_verification(town,condition,run):
    # Rebuild the available camera triangles from signed window estimates.
    stored = json.loads((root/'timing'/f'{town}_{condition}.json').read_text())['verification']
    samples = {cam: [] for cam in run['curves']}
    support = {cam: 0 for cam in samples}
    for j,window in enumerate(run['windows']):
        edges = {}
        active = set()
        for edge,d in window.items():
            a,b = edge.split('-')
            active.update((a,b))
            edges[a,b],edges[b,a] = d,-d
        closed = set()
        for a,b,c in combinations(sorted(active),3):
            if all(k in edges for k in ((a,b),(b,c),(a,c))):
                if abs(edges[a,b]+edges[b,c]-edges[a,c]) <= 1:
                    closed.update((a,b,c))
        for a in active:
            samples[a].append(run['curves'][a][j])
            support[a] += int(a in closed)
    accepted = 0
    for cam,vals in samples.items():
        jumps = [abs(b-a) for a,b in zip(vals,vals[1:])]
        step = median(jumps) if jumps else 0
        share = support[cam]/len(vals)
        keep = (share >= 0.5 and step <= 1)
        assert math.isclose(share,stored[cam]['share'])
        assert math.isclose(step,stored[cam]['median_step'],abs_tol=1e-9)
        assert keep == stored[cam]['keep']
        accepted += int(keep)
    return accepted

for town,z in res['towns'].items():
    clean=read(town,'nominal')
    all_pairs=set(tuple(sorted(k.split('-'))) for k in clean['pairs'])
    assert len(all_pairs)==z['clean_candidates']
    for condition in ('nominal','constant','step'):
        run=read(town,condition)
        assert len(run['curves'])==z[condition]['cameras_with_estimates']
        assert check_verification(town,condition,run) == z[condition]['cameras_verified']
        errors=[]
        for n,m in combinations(range(1,z['cameras']+1),2):
            a,b=f'C{n:02d}',f'C{m:02d}'
            if (n-m)%2==0 or (a,b) not in all_pairs:continue
            for t in (30,45,60,75,105,120,135,150):
                e=5 if (condition=='constant' or (condition=='step' and t>=90)) else 0
                first,second=t+e*(n%2),t+e*(m%2)
                diff=first+delta(run,a,first)-second-delta(run,b,second)
                errors.append(abs(diff))
        assert len(errors)==z[condition]['n']
        if errors:assert math.isclose(mean(errors),z[condition]['mae_s'],abs_tol=1e-9)
print('All mean errors and camera checks match the saved curves and pair estimates.')
