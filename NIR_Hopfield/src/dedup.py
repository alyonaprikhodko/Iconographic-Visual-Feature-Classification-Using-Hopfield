"""Conservative image duplicate candidate audit; never auto-delete or relabel.
Input manifest: image_id, image_path, icon_id; optional institution, inventory_number, culture_normalized.
"""
from pathlib import Path
from itertools import combinations
import hashlib
import cv2
import numpy as np
import pandas as pd


def _hash(gray):
    z = cv2.dct(cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32))[:8, :8].ravel()[1:]
    return z > np.median(z)


def audit_duplicates(manifest, out, phash_distance=10, exhaustive_geometry=True):
    """Distances and geometry cutoffs are retrieval heuristics, not identity decisions.
    All pairs get pHash comparison; optionally all pairs get SIFT/RANSAC verification.
    Preserve all records and manually confirm proposed work/group relations.
    """
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    m = manifest.copy().reset_index(drop=True)
    if not m.image_id.is_unique: raise ValueError('image_id must be unique')
    sift = cv2.SIFT_create(nfeatures=650)
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    cache = {}; errors = []
    for i, r in m.iterrows():
        try:
            raw = Path(r.image_path).read_bytes()
            g = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE)
            if g is None: raise ValueError('Cannot decode image')
            h,w = g.shape; scale = min(1., 900/max(h,w))
            g = cv2.resize(g,(max(1,round(w*scale)),max(1,round(h*scale))),interpolation=cv2.INTER_AREA)
            kp, desc = sift.detectAndCompute(g,None)
            points = np.float32([p.pt for p in kp]).reshape(-1,2)
            variants = [g, cv2.flip(g,1)]
            hh,ww = g.shape
            if min(hh,ww)>=10: variants.append(g[hh//10:hh-hh//10,ww//10:ww-ww//10])
            cache[i] = (hashlib.sha256(raw).hexdigest(),[_hash(v) for v in variants],points,desc)
        except Exception as e: errors.append(dict(image_id=r.image_id,error=str(e)))
    records=[]
    for i,j in combinations(cache,2):
        a,b=m.iloc[i],m.iloc[j]; ha,pa,ka,da=cache[i]; hb,pb,kb,db=cache[j]
        reasons=[]; d=min(int(np.count_nonzero(x!=y)) for x in pa for y in pb)
        if ha==hb: reasons.append('same_bytes')
        if a.icon_id==b.icon_id: reasons.append('same_object_id')
        def norm(v): return ''.join(str(v).lower().split()) if pd.notna(v) else ''
        ia,ib=norm(a.get('institution')),norm(b.get('institution'))
        na,nb=norm(a.get('inventory_number')),norm(b.get('inventory_number'))
        if ia and ia==ib and na and na==nb: reasons.append('same_accession')
        if d<=phash_distance: reasons.append('near_phash')
        inliers=0; ratio=0.
        if ha!=hb and da is not None and db is not None and len(da)>=2 and len(db)>=2 and (exhaustive_geometry or reasons):
            # Match both directions to reduce accidental correspondences.
            ab={x.queryIdx:x.trainIdx for pair in matcher.knnMatch(da,db,k=2) if len(pair)==2 for x,y in [pair] if x.distance<.75*y.distance}
            ba={x.queryIdx:x.trainIdx for pair in matcher.knnMatch(db,da,k=2) if len(pair)==2 for x,y in [pair] if x.distance<.75*y.distance}
            good=[(u,v) for u,v in ab.items() if ba.get(v)==u]
            if len(good)>=8:
                src=np.float32([ka[u] for u,v in good]); dst=np.float32([kb[v] for u,v in good]); _,mask=cv2.findHomography(src,dst,cv2.RANSAC,4.)
                if mask is not None:
                    inliers=int(mask.sum()); ratio=inliers/len(good)
                    if inliers>=12 and ratio>=.5: reasons.append('geometric_match')
        if reasons:
            records.append(dict(image_a=a.image_id,image_b=b.image_id,icon_a=a.icon_id,icon_b=b.icon_id,reason='|'.join(reasons),phash_distance=d,sift_inliers=inliers,sift_inlier_ratio=ratio,decision='pending'))
    columns=['image_a','image_b','icon_a','icon_b','reason','phash_distance','sift_inliers','sift_inlier_ratio','decision']
    result=pd.DataFrame(records,columns=columns)
    result.to_csv(out/'duplicate_candidates.csv',index=False)
    pd.DataFrame(errors,columns=['image_id','error']).to_csv(out/'duplicate_read_errors.csv',index=False)
    pd.DataFrame([dict(images=len(m),readable=len(cache),pairs_checked=len(cache)*(len(cache)-1)//2,geometry_all_pairs=exhaustive_geometry,phash_distance=phash_distance)]).to_csv(out/'duplicate_audit_config.csv',index=False)
    return result
