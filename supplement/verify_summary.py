"""Check the published summaries without using any private data."""
from pathlib import Path
import json,hashlib,math
root=Path(__file__).resolve().parent
def read(name):return json.loads((root/name).read_text(encoding='utf-8-sig'))
def same(a,b):
    if not math.isclose(a,b,rel_tol=1e-8,abs_tol=1e-7):raise ValueError((a,b))
syn=read('synthetic_summary.json')
assert hashlib.sha256((root/'synthetic_protocol.txt').read_bytes()).hexdigest()==syn['protocol_sha256']
towns=syn['towns']
assert len(towns)==5 and sum(x['cameras'] for x in towns.values())==25
assert sum(x['input']['rows'] for x in towns.values())==463855
for m,target in [('nominal',0),('constant',5),('step',2.5)]:
    y=[]
    for t,r in towns.items():
        v=r[m]
        assert v['n']==8*r['fixed_cross_group_pairs']
        if v['n']:
            same(v['raw_mae_s'],target);y.append(v['mae_s'])
        assert 0<=v['cameras_verified']<=v['cameras_with_estimates']<=r['cameras']
    same(sum(y)/len(y),syn['mean_by_town'][m]['mae_s'])
    print(m,'uncorrected',target,'corrected',round(sum(y)/len(y),4),'s')
z=read('sensitivity.json')
b=read('blocks.json')
old=read('reference.json')
assert z['table4b_reproduced']
sums={}
for scene,row in z['metrics'].items():
    assert len(row)==12
    for key,r in row.items():
        tp,fp,fn=[r[k] for k in ('idtp','idfp','idfn')]
        val=200*tp/(2*tp+fp+fn)
        same(val,100*r['idf1']);same(tp/(tp+fp),r['idp']);same(tp/(tp+fn),r['idr'])
        sums[key]=sums.get(key,0)+val/2
        if key in ('Base0','Full0','Base4','Full4'):
            ref=old['scenes'][scene]['ON' if key[-1]=='4' else 'OFF']['before' if key.startswith('Base') else 'ours']
            for k in ('idf1','idp','idr'):same(ref[k],100*r[k])
for key,x in sums.items():same(x,z['mean_IDF1_percent'][key])
contr=z['contrasts_pp']
for i in range(5):
    v=contr[f'gap{i}']['mean']
    same(v['point'],sums['Full'+str(i)]-sums['Base'+str(i)])
    print('stage',i,round(v['point'],4),'pp')
for key in ('Heading','Nearest'):
    same(contr[key+'-Full']['mean']['point'],sums[key+'4']-sums['Full4'])
d=contr['gap4']['mean']['point']-contr['gap0']['mean']['point']
same(d,contr['interaction']['mean']['point'])
same(d,b['all_four']['contrasts']['interaction']['pooled']['point'])
same(contr['gap4']['mean']['point'],b['on_only']['contrasts']['on']['pooled']['point'])
print('Input coverage, macro means, counts and contrasts verified.')
