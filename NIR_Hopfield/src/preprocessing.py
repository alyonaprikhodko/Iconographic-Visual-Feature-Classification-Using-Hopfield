import numpy as np
import pandas as pd
import cv2
from skimage.feature import hog

def related_groups(catalog, ids):
    parent = {}
    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    def union(a, b):
        a, b = find(a), find(b)
        if a != b:
            parent[max(a,b)] = min(a,b)
    for r in catalog[['ObjectID','RelatedObjects']].itertuples(index=False):
        if pd.isna(r.ObjectID):
            continue
        a = 'walters_' + str(r.ObjectID).strip()
        find(a)
        if pd.notna(r.RelatedObjects):
            for b in str(r.RelatedObjects).split('|'):
                if b.strip(): union(a, 'walters_' + b.strip())
    return [find(str(i)) for i in ids]


# Fixed representation, not selected on evaluation results.
# Preserve aspect ratio; pad grayscale with median intensity, binarize using only real pixels.
def encode_eye(row, width=32, height=16, with_hog=False):
    gray = cv2.imread(row.image_path, cv2.IMREAD_GRAYSCALE)
    if gray is None: raise FileNotFoundError(row.image_path)
    if row.feature_type == 'right_eye': gray = cv2.flip(gray,1)
    h,w=gray.shape
    scale=min(width/w,height/h)
    nw,nh=max(1,round(w*scale)),max(1,round(h*scale))
    resized=cv2.resize(gray,(nw,nh),interpolation=cv2.INTER_AREA if scale<1 else cv2.INTER_LINEAR)
    threshold,_=cv2.threshold(resized,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)
    canvas=np.full((height,width),np.median(resized),dtype=np.uint8)
    y,x=(height-nh)//2,(width-nw)//2
    canvas[y:y+nh,x:x+nw]=resized
    binary=np.where(canvas>threshold,1,-1).astype(np.int8).ravel()
    if not with_hog: return binary
    descriptor=hog(canvas,orientations=9,pixels_per_cell=(4,4),cells_per_block=(2,2),feature_vector=True)
    return binary,descriptor


def select_pairs(features, catalog, classes, review=None):
    """One complete eye pair per related group; preserve a review audit."""
    f = features.copy()
    if not f.feature_id.is_unique: raise ValueError('Duplicate feature_id')
    if review is not None:
        if not review.feature_id.is_unique: raise ValueError('Duplicate review ID')
        # External review overrides existing status; unreviewed are retained for development.
        override = f.feature_id.map(review.set_index('feature_id').quality_status)
        f['quality_status'] = override.combine_first(f.get('quality_status', pd.Series(index=f.index, dtype=object)))
    f['group_id'] = related_groups(catalog, f.icon_id)
    f = f[f.feature_type.isin(['left_eye','right_eye'])].copy()
    if 'quality_status' in f:
        f = f[~f.quality_status.fillna('').str.lower().isin(['invalid','rejected','wrong_feature'])]
    # Quarantine mixed-label groups as a whole; never silently relabel or split them.
    mixed = f.groupby('group_id').culture.nunique()
    mixed_ids = mixed[mixed > 1].index
    conflicts = f.loc[f.group_id.isin(mixed_ids)].copy()
    if len(conflicts):
        import warnings
        warnings.warn(f'Excluded {len(mixed_ids)} mixed-label groups ({len(conflicts)} eye fragments); inspect label audit.', stacklevel=2)
    f = f.loc[~f.group_id.isin(mixed_ids)].copy()
    f['area'] = pd.to_numeric(f.width)*pd.to_numeric(f.height)
    pairs = []
    for (group, icon, image, face), g in f.groupby(['group_id','icon_id','image_id','face_id']):
        if len(g)==2 and set(g.feature_type)=={'left_eye','right_eye'}:
            pairs.append((float(g.area.min()),str(image),str(face),str(icon),str(group),g))
    chosen = {}
    for _,_,_,_,group,g in sorted(pairs,key=lambda t:(-t[0],*t[1:5])):
        chosen.setdefault(group,g)
    if not chosen: raise ValueError('No complete eye pairs')
    selected = pd.concat(chosen.values()).sort_values(['group_id','feature_type']).reset_index(drop=True)
    meta = selected[selected.culture.isin(classes)].reset_index(drop=True)
    assert meta.groupby('group_id').size().eq(2).all()
    selected.attrs['mixed_label_records'] = conflicts[['group_id','icon_id','culture','feature_id']].to_dict('records')
    return selected, meta
