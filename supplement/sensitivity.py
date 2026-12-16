from maps import *
from semantic_vehicle.tools import bootstrap_ci as bc
import csv
arms=[f'{m}{i}' for m in ('Base','Full') for i in range(5)]+['Heading4','Nearest4']
scenes=['S02','S05']
tables,measures={},{}
for scene in scenes:
    tables[scene]={}
    measures[scene]={}
    for arm in arms:
        obj=read(priv/f'{scene}_{arm}.json')
        u={int(k):v for k,v in obj['units'].items()}
        tables[scene][arm]=(u,obj['false_tracks'])
        measures[scene][arm]=obj['metrics']
        assert len(u)=={'S02':145,'S05':337}[scene]
        assert abs(bc.units_idf1(u,obj['false_tracks'])-obj['metrics']['idf1'])<1e-9
samples=bc.paired_bootstrap(tables,scenes,arms,1000,20261023)
point={m:np.asarray([bc.units_idf1(*tables[s][m]) for s in scenes]) for m in arms}
def compare(coefs):
    v=100*sum(point[m]*n for m,n in coefs.items())
    z=100*sum(samples[m]*n for m,n in coefs.items())
    vals=np.column_stack((z,z.mean(axis=1)))
    return {s:{'point':float(p),**bc.interval(vals[:,j])} for j,(s,p) in enumerate(zip(scenes+['mean'],[*v,v.mean()]))}
effects={f'gap{i}':compare({f'Full{i}':1,f'Base{i}':-1}) for i in range(5)}
for m in ('Heading','Nearest'):
    effects[m+'-Full']=compare({m+'4':1,'Full4':-1})
effects['interaction']=compare({'Full4':1,'Base4':-1,'Full0':-1,'Base0':1})
for i in range(1,5):
    effects[f'increment{i}']=compare({f'Full{i}':1,f'Base{i}':-1,f'Full{i-1}':-1,f'Base{i-1}':1})
reference=next(csv.DictReader((code/'results/table4b_paired.csv').open()))
for s in scenes+['mean']:
    back=effects['gap4'][s]
    exp=[float(reference[f'{s}_{k}_pp']) for k in ('delta','low','high')]
    assert np.allclose([back['point'],*back['ci95']],exp,atol=1e-6,rtol=0),[s,back,exp]
res={'description':'Post hoc, fixed matching, 1000 paired draws within scene, seed 20261023. Official metric fractions. Point values and 95% percentile intervals in IDF1 points. No multiplicity adjustment.','table4b_reproduced':True,'metrics':measures,'mean_IDF1_percent':{k:float(100*v.mean()) for k,v in point.items()},'contrasts_pp':effects}
(work/'sensitivity.json').write_text(json.dumps(res,allow_nan=False,indent=2)+'\n')
print(res['mean_IDF1_percent'])
for k,obj in effects.items():
    print(k,' | '.join(f'{s} {row["point"]:.3f} [{row["ci95"][0]:.3f},{row["ci95"][1]:.3f}]' for s,row in obj.items()))
