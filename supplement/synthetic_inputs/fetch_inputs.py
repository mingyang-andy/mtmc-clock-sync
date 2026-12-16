"""Get the published MOT labels and metadata for all Synthehicle training towns
with overlapping, daylight cameras. Only the three types of text files below are
downloaded. No image, simulator, clock fit or tracking evaluation is involved.
Run with Python 3.10+ and requests. A rerun validates any cached file against the
previous output manifest, then fetches the missing files at the pinned revision.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import configparser
import csv
import hashlib
import io
import json
import math
import re
import threading
import time

import requests

ROOT = Path(__file__).resolve().parent
REPO = 'https://huggingface.co/datasets/fubel/synthehicle'
REV = 'e686f5854a10b139b3127b4206199f32b69bb673'
LICENSE = 'https://creativecommons.org/licenses/by-nc-sa/4.0/'
TOWNS = {'Town01':4,'Town02':3,'Town03':8,'Town04':4,'Town05':6}
API = 'https://huggingface.co/api/datasets/fubel/synthehicle/tree/' + REV + '/'
BASE = REPO + '/resolve/' + REV + '/'
local = threading.local()
sha = lambda data: hashlib.sha256(data).hexdigest()

def get(url):
    if not hasattr(local,'client'):
        local.client = requests.Session()
        local.client.headers.update({'User-Agent':'Synthehicle-annotation-audit/1.0'})
    for attempt in range(5):
        try:
            r = local.client.get(url,timeout=(12,45))
            r.raise_for_status()
            return r.content
        except requests.RequestException:
            if attempt==4:
                raise
            time.sleep(2**attempt)

def unpack(raw):
    # Some metadata contain a Git-LFS pointer, conflict separators, then the
    # text payload itself. Recover only if byte count and SHA-256 both agree.
    if not raw.startswith(b'<<<<<<<'):
        return raw, 'verbatim'
    head,payload=raw.split(b'=======\n',1)
    body=payload.split(b'>>>>>>>',1)[0]
    oid=re.search(rb'oid sha256:([a-f0-9]{64})',head).group(1).decode()
    length=int(re.search(rb'size (\d+)',head).group(1))
    if len(body)<length or body[length:].strip() or sha(body[:length])!=oid:
        raise ValueError('LFS payload hash or byte count mismatch')
    return body[:length], 'embedded payload verified against Git LFS oid and size'

def inspect(path,data):
    s=data.decode('utf-8-sig')
    if path.endswith('gt.txt'):
        count,first,last=0,1801,0
        metadata=set()
        duplicates=0
        keys=set()
        zero_area=0
        for row in csv.reader(io.StringIO(s)):
            if not row: continue
            assert len(row)==10,row
            frame,oid,x,y,w,h,flag,cat,field9,field10=map(int,row)
            assert 1<=frame<=1800 and frame>=last
            assert oid>=0
            zero_area += int(w<=0 or h<=0)
            count+=1
            first=min(frame,first)
            last=frame
            if (frame,oid) in keys: duplicates+=1
            keys.add((frame,oid))
            metadata.add((flag,cat,field9,field10))
        assert count>0
        return dict(rows=count,first_frame=first,last_frame=last,duplicate_frame_id_rows=duplicates,nonpositive_size=zero_area,columns_7_10=sorted(metadata))
    if path.endswith('.ini'):
        cfg=configparser.ConfigParser()
        cfg.read_string(s)
        sec=cfg['Sequence']
        assert [sec.getint(k) for k in ('framerate','seqlength','imwidth','imheight')]==[10,1800,1920,1080]
        assert sec['name']==path.split('/')[-2], (path,sec['name'])
        return dict(fps=10,frames=1800,width=1920,height=1080)
    c=json.loads(s)
    k,e=c['intrinsic_matrix'],c['extrinsic_matrix']
    assert len(k)==3 and len(e)==4
    assert all(len(a)==3 for a in k) and all(len(a)==4 for a in e)
    assert all(math.isfinite(v) for row in k+e for v in row)
    assert e[3]==[0,0,0,1] and k[2]==[0,0,1]
    p=[c['x'],c['y'],c['z'],1.]
    residual = max(abs(sum(a*b for a,b in zip(r,p))) for r in e[:3])
    assert residual<1e-3,residual
    return dict(fields=sorted(c),matrix_origin_residual_m=residual)

def paths():
    for town,n in TOWNS.items():
        name=town+'-O-day'
        for k in range(1,n+1):
            camera='C%02d'%k
            yield f'calibration/overlapping/{town}/camera_info/camera_{k}.txt'
            yield f'seqinfos/{name}/{name}-{camera}/seqinfo.ini'
            yield f'train/{name}/{camera}/gt/gt.txt'

def retrieve(path):
    target=ROOT/path
    if target.is_file() and path in cache:
        data=target.read_bytes()
        meta=cache[path]
        assert sha(data)==meta['sha256'], path
        return {**meta,'validation':inspect(path,data)}
    raw=get(BASE+path)
    data,how=unpack(raw)
    validation=inspect(path,data)
    target.parent.mkdir(parents=True,exist_ok=True)
    target.write_bytes(data)
    return dict(path=path,source_sha256=sha(raw),source_bytes=len(raw),extraction=how,
                sha256=sha(data),bytes=len(data),validation=validation)

def safe_fetch(path):
    try:
        x=retrieve(path)
        print('OK',path,flush=True)
        return x
    except Exception as exc:
        print('CHECK',path,type(exc).__name__,str(exc)[:150],flush=True)
        return None

if __name__=='__main__':
    manifest=ROOT/'manifest.json'
    cache={x['path']:x for x in json.loads(manifest.read_text(encoding='utf-8'))['files']} if manifest.exists() else {}
    with ThreadPoolExecutor(max_workers=5) as pool:
        files=[x for x in pool.map(safe_fetch,paths()) if x]
    complete=len(files)==sum(TOWNS.values())*3
    meta=dict(dataset="Synthehicle",authors="Fabian Herzog et al.",source=REPO,revision=REV,
              license="CC BY-NC-SA 4.0",license_url=LICENSE,
              evaluation_instructions="https://github.com/fubel/synthehicle/wiki/Evaluation",
              selection="All overlapping day scenes with author-released train MOT ground truth",
              cameras=TOWNS,complete=complete,url_prefix=BASE,files=files)
    manifest.write_text(json.dumps(meta,indent=2)+'\n',encoding='utf-8')
    print(len(files),'validated files',sum(x['bytes'] for x in files),'bytes')
    if not complete: raise SystemExit(1)
