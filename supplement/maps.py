"""Cache only per-method identity maps in private/ for the post hoc checks."""
import sys,os,time,json,gc
from pathlib import Path
import numpy as np
work=Path(__file__).resolve().parent
root=Path(os.environ['P'])
code=work/'code'
sys.path.insert(0,str(code))
import run as r
from semantic_vehicle.tools import pseudo_positive_gate as pg, kinematic_transit as kt, geometry_linking as gl, output_policy as op
op.CITYFLOW=pg.CITYFLOW=root/'dataset/CityFlow'
op.EVALUATOR=op.CITYFLOW/'eval/eval.py'
priv=work/'private'
priv.mkdir(exist_ok=True,mode=0o700)
read=lambda p: json.loads(p.read_text())
def paths(scene):
    tracks=root/'yolo+sort/runs'/('cityflow_validation_'+scene.lower())
    features=root/'runs/clip_fusion_20261017/features_frozen/clipreid_veri'
    return tracks,features
def nearest(curves):
    def adjust(cam,t):
        if cam not in curves:return t
        x,y=curves[cam]
        ix=np.searchsorted((x[:-1]+x[1:])/2,t,side="left")
        return t+y[ix]
    return adjust
def load(scene):
    tracks,keys=r.load_tracks(scene,*paths(scene))
    assert len(tracks)=={'S02':656,'S05':2779}[scene]
    q=read(root/'runs/kinematic_transit_20261020/summary.json')['stage1'][scene]
    return {k:(np.asarray(q['centres']),np.asarray(v)) for k,v in q['curves'].items()}
def create(scene,name):
    t=time.monotonic()
    curves=load(scene)
    if name=='Nearest':kt.make_time_func=nearest
    if name=='Heading':terms='heading'
    else:terms='both'
    print('loaded',scene,name,len(curves),flush=True)
    must,kin=kt.scene_inputs(scene,'dataset' if name=='Base' else 'drift',terms=terms,curves=curves)
    print('inputs',scene,name,len(must),len(kin),round(time.monotonic()-t,2),flush=True)
    s=gl.SCENES[scene]['s']
    linked=s if name=='Base' else kt.link_similarity(s,kin,0.2,0.1)
    del kin
    gc.collect()
    mapping=kt.mappings(scene,must,linked,[.50])[.50]
    dest=priv/(scene+'_'+name+'.map')
    tmp=dest.with_suffix('.tmp')
    tmp.write_text(json.dumps({k:int(v) for k,v in mapping.items()}))
    tmp.replace(dest)
    print('done',scene,name,len(mapping),round(time.monotonic()-t,2),flush=True)
if __name__=='__main__':create(*sys.argv[1:])
