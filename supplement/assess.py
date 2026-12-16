"""Evaluate each arm with the released filters, assignment and identity decomposition."""
import tempfile,hashlib, time
from maps import *
from semantic_vehicle.tools import bootstrap_ci as bc
import inspect
def decompose():
    # Use raw output boxes wherever no p4 is active just as in output_policy.evaluate().
    # Instrument the original decomposition to retain positive matches for the grouped sensitivity.
    src=inspect.getsource(bc.decomposed)
    assert src.count('    sel = np.flatnonzero(mask)')==1
    src=src.replace('    sel = np.flatnonzero(mask)','    if boxes is None: boxes = data["box"]\n    sel = np.flatnonzero(mask)')
    src=src.replace('    return {k: float(official[k]) for k in ("idf1", "idtp", "idfp", "idfn")}, units, false_tracks','''    pairs = mm.metrics.extract_counts_from_df_map(mm.metrics.events_to_df_map(acc.events))[2]
    return {k: float(official[k]) for k in ("idf1","idp","idr","idtp","idfp","idfn")}, units, false_tracks, [[int(g),int(h)] for (g,h),v in pairs.items() if v>0]''')
    assert 'pairs = mm.metrics' in src
    env=vars(bc).copy()
    exec(compile(src,'bootstrap_diagnostic','exec'),env)
    return env['decomposed']
def run(scene,arm):
    method=arm[:-1]
    layers=int(arm[-1])
    begin=time.monotonic()
    mapping=read(priv/(scene+'_'+method+'.map'))
    pol=read(code/'configs/output_policy.json')
    steps={f'p{idx}':pol[f'p{idx}'] for idx in range(1,layers+1)}
    with tempfile.TemporaryDirectory(prefix='jei_posthoc_') as temp:
        op.SCENE_DATA[scene]=op.load_scene(scene,op.official(),paths(scene)[0],Path(temp))
        print('loaded',scene,arm,round(time.monotonic()-begin,2),flush=True)
        met,u,f,links=decompose()(scene,mapping,steps)
        total=np.array(list(u.values())).sum(0)+np.asarray([0.,0.,f])
        assert np.allclose(total,[met[k] for k in ('idtp','idfn','idfp')],rtol=0,atol=1e-9)
        assert abs(bc.units_idf1(u,f)-met['idf1']) < 1e-9
        if method in ('Base','Full') and layers in (0,4):
            ref=read(work/'reference.json')['scenes'][scene]['ON' if layers else 'OFF']['before' if method=='Base' else 'ours']
            for k in ('idf1','idp','idr'):
                assert abs(100*met[k]-ref[k]) < 1e-6,(scene,arm,k,met[k],ref[k])
        result={'metrics':met,'units':{str(int(k)):v for k,v in u.items()},'false_tracks':float(f),'links':links}
        p=priv/(scene+'_'+arm+'.json')
        p.with_suffix('.stage').write_text(json.dumps(result,allow_nan=False))
        p.with_suffix('.stage').replace(p)
        print('done',scene,arm,met,len(u),len(links),round(time.monotonic()-begin,2),flush=True)
if __name__=='__main__':run(*sys.argv[1:])
