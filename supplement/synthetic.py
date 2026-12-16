"""Synthehicle timing-only study. See synthetic_protocol.txt. No cross-camera ID lookups."""
from pathlib import Path
from types import SimpleNamespace
import json,sys,time,hashlib,configparser
import numpy as np
from collections import defaultdict
home=Path(__file__).resolve().parent
sys.path.insert(0,str(home/'code'))
from semantic_vehicle.tools import kinematic_transit as kt
data=home/'synthetic_inputs'
out=home/'timing'
towns={f'Town{i:02d}':n for i,n in enumerate([4,3,8,4,6],1)}
modes=['nominal','constant','step']
def shift(cam,seconds,mode):
    if int(cam[1:])%2==0 or mode=='nominal': return np.zeros_like(seconds,dtype=float)
    return 5.0*np.ones_like(seconds,dtype=float) if mode=='constant' else np.where(seconds>=90.,5.,0.)
def read_tracks(town,mode):
    name=town+'-O-day'
    meta,metric,tracks={}, {}, []
    for i in range(1,towns[town]+1):
        cam=f'C{i:02d}'
        seq=configparser.ConfigParser()
        seq.read(data/'seqinfos'/name/(name+'-'+cam)/'seqinfo.ini',encoding='utf-8-sig')
        assert seq['Sequence'].getint('framerate')==10 and seq['Sequence'].getint('seqlength')==1800
        m=json.loads((data/'calibration/overlapping'/town/'camera_info'/f'camera_{i}.txt').read_text(encoding='utf-8-sig'))
        K,E=map(np.asarray,[m['intrinsic_matrix'],m['extrinsic_matrix']])
        Q=np.asarray([[0,1,0],[0,0,-1],[1,0,0]])
        H=K@Q@E[:3,[0,1,3]]
        gt=data/'train'/name/cam/'gt/gt.txt'
        frame,local_id,x,y,w,h=np.loadtxt(gt,usecols=range(6),delimiter=',',unpack=True)
        uv=np.c_[x+w/2,y+h,np.ones_like(h)]
        raw=uv@np.linalg.inv(H).T
        with np.errstate(divide='ignore',invalid='ignore'):
            xy=raw[:,:2]/raw[:,2:]
        finite=np.isfinite(xy).all(axis=1)
        check=np.c_[xy[finite],np.ones(finite.sum())]@H.T
        assert np.allclose(check[:,:2]/check[:,2:],uv[finite,:2],atol=1e-5)
        # Per-camera ID is a local grouping key only. The actual clock solver receives
        # distinct integer handles assigned in order of appearance, never global labels.
        local=defaultdict(list)
        for ix in np.flatnonzero(finite):local[local_id[ix]].append(ix)
        duplicate=0
        for rows in local.values():
            stamps,first=np.unique(frame[rows],return_index=True)
            duplicate+=len(rows)-len(stamps)
            times=(stamps-1.)/10.
            metric[len(tracks)]=(times+shift(cam,times,mode),xy[np.asarray(rows)[first]])
            tracks.append(SimpleNamespace(camera=cam))
        meta[cam]={'rows':len(x),'invalid_projection':int((~finite).sum()),'duplicate_local_frame':int(duplicate),'local_tracks':len(local)}
    return meta,metric,tracks
def run(town,mode):
    t=time.monotonic()
    meta,metric,tracks=read_tracks(town,mode)
    print('input',town,mode,len(tracks),flush=True)
    # Bypass only CityFlow lat/lon ingestion. The original released estimator
    # receives metric coordinates directly. Its scanner, solver and interpolation
    # code, parameters and thresholds are unchanged.
    prev=kt.pg.ground_tracks,kt.tp.metric_tracks
    kt.pg.ground_tracks=lambda *a:metric
    kt.tp.metric_tracks=lambda m:m
    try:info,curves=kt.estimate_drift(town,tracks,list(metric))
    finally:kt.pg.ground_tracks,kt.tp.metric_tracks=prev
    out.mkdir(exist_ok=True)
    row={'town':town,'mode':mode,'input':meta,'timing':info,'verification':kt.verified_cameras(info)}
    (out/f'{town}_{mode}.json').write_text(json.dumps(row,allow_nan=False))
    print('finished',town,mode,len(info['pairs']),len(curves),round(time.monotonic()-t,1),flush=True)
def summary():
    times=np.array([30,45,60,75,105,120,135,150],dtype=float)
    res={}
    for town,n in towns.items():
        record={mode:json.loads((out/f'{town}_{mode}.json').read_text()) for mode in modes}
        meta=record['nominal']['input']
        assert all(r['input']==meta for r in record.values())
        pairs=[]
        for edge in record['nominal']['timing']['pairs']:
            a,b=edge.split('-')
            if (int(a[1:])+int(b[1:]))%2:
                pairs.append((a,b) if int(a[1:])%2 else (b,a))
        row={'cameras':n,'clean_candidates':len(record['nominal']['timing']['pairs']),'fixed_cross_group_pairs':len(pairs),'times_per_pair':len(times),'input':{k:sum(v[k] for v in meta.values()) for k in next(iter(meta.values()))}}
        for mode in modes:
            q=record[mode]['timing']
            curves={k:(np.array(q['centres']),np.array(v)) for k,v in q['curves'].items()}
            adjust=kt.make_time_func(curves)
            errors,control=[],[]
            supported=set(k for w in q['windows'] for k in w)
            for odd,even in pairs:
                e=shift(odd,times,mode)
                control.extend(abs(e))
                errors.extend(abs(adjust(odd,times+e)-adjust(even,times)))
            row[mode]={'cameras_with_estimates':len(curves),'accepted_edges':len(supported),'accepted_pair_windows':sum(len(w) for w in q['windows']),'cameras_verified':sum(v['keep'] for v in record[mode]['verification'].values()),'n':len(errors),'raw_mae_s':float(np.mean(control)) if control else None,'mae_s':float(np.mean(errors)) if errors else None}
        res[town]=row
    summary={'protocol_sha256':hashlib.sha256((home/'synthetic_protocol.txt').read_bytes()).hexdigest(),'towns':res,'mean_by_town':{}}
    for mode in modes:
        rr=[v[mode] for v in res.values() if v[mode]['n']]
        assert rr and all(v['raw_mae_s']=={'nominal':0.,'constant':5.,'step':2.5}[mode] for v in rr)
        summary['mean_by_town'][mode]={k:float(np.mean([v[k] for v in rr])) for k in ('raw_mae_s','mae_s')}
    (home/'synthetic_summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    print('town cameras eligible total, then nominal, constant and step as (estimates,verified,MAE)')
    for town,row in res.items():
        print(town,row['cameras'],row['fixed_cross_group_pairs'],row['clean_candidates'],[(row[m]['cameras_with_estimates'],row[m]['cameras_verified'],row[m]['mae_s']) for m in modes],row['input'])
    print(summary['mean_by_town'])
if __name__=='__main__':
    if len(sys.argv)==1:summary()
    else:run(*sys.argv[1:])
