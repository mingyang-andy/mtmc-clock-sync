"""Identity assignments for evaluation diagnostics."""
from __future__ import annotations

from collections import Counter
import numpy as np
from scipy.optimize import linear_sum_assignment


def lenient_truth(data):
    """{key: dominant GT id} for tracklets with purity >= 0.9 and >= 3 matched frames (evaluation only)."""
    out = {}
    for t, key in enumerate(data["track_keys"]):
        hits = data["matched"][data["track"] == t]
        hits = hits[hits >= 0]
        if len(hits) >= 3:
            gid, count = Counter(hits.tolist()).most_common(1)[0]
            if count / len(hits) >= 0.9:
                out[str(key)] = int(gid)
    return out


def match_boxes(prediction, truth, threshold=0.5):
    p=np.asarray(prediction,dtype=float).reshape(-1,4)
    g=np.asarray(truth,dtype=float).reshape(-1,4)
    if not len(p) or not len(g):
        return []
    upper=np.maximum(p[:,None,:2],g[None,:,:2])
    lower=np.minimum(p[:,None,2:],g[None,:,2:])
    intersection=np.maximum(lower-upper,0).prod(axis=2)
    pa=np.maximum(p[:,2:]-p[:,:2],0).prod(axis=1)
    ga=np.maximum(g[:,2:]-g[:,:2],0).prod(axis=1)
    iou=intersection/np.maximum(pa[:,None]+ga[None,:]-intersection,1e-12)
    valid=iou>=threshold
    reward=valid*(min(len(p),len(g))+1+iou)
    a,b=linear_sum_assignment(-reward)
    return [(int(x),int(y)) for x,y in zip(a,b) if valid[x,y]]
