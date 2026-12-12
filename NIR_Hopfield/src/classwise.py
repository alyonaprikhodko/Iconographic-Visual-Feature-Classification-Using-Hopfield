"""Exploratory classwise Hopfield classification with group-aware controls.
All methods within each regime use the same outer group splits and references.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from .preprocessing import related_groups, encode_eye
from .hopfield import HopfieldMemory
from .evaluation import metrics


class GroupWeightedHopfieldMemory(HopfieldMemory):
    """Each independent group contributes one average Hebbian outer product."""
    def fit(self, X, groups):
        X = np.asarray(X, dtype=float)
        groups = np.asarray(groups)
        if len(X) != len(groups):
            raise ValueError('X and groups must have the same length')
        super().fit(X)
        self.W = np.zeros_like(self.W)
        for g in np.unique(groups):
            A = X[groups == g]
            self.W += (A.T @ A) / len(A) / self.n_features
        np.fill_diagonal(self.W, 0)
        return self


def hamming_matrix(A, B):
    A, B = np.asarray(A, dtype=float), np.asarray(B, dtype=float)
    return (A.shape[1] - A @ B.T) / (2 * A.shape[1])


def choose(scores, classes):
    scores = np.asarray(scores, dtype=float)
    if not np.isfinite(scores).all():
        return 'Unknown'
    winners = np.flatnonzero(np.isclose(scores, scores.min(), rtol=0, atol=1e-12))
    return str(classes[winners[0]]) if len(winners) == 1 else 'Unknown'


def _components(ids, edges):
    parent = {str(i):str(i) for i in ids}
    def find(i):
        parent.setdefault(i, i)
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for a,b in edges:
        a,b = find(str(a)),find(str(b))
        if a != b:
            parent[max(a,b)] = min(a,b)
    return {i:find(i) for i in parent}


def prepare_samples(features, catalog, classes, links, audit, review=None):
    """Keep every complete eye pair and a matched one-pair control.
    Exact source-image duplicates are dropped from the experimental view only.
    All known related IDs and confirmed leakage links are transitive.
    Unreviewed eyes remain development-only; explicitly rejected eyes are excluded.
    """
    f = features.copy()
    if not f.feature_id.is_unique:
        raise ValueError('Duplicate feature_id')
    if not set(links.decision).issubset({'exact_duplicate','group_for_leakage_prevention'}):
        raise ValueError('Unexpected duplicate-link decision')
    ids = sorted(set(f.icon_id.astype(str)) | set(links.icon_a.astype(str)) | set(links.icon_b.astype(str)))
    base = related_groups(catalog, ids)
    edges = list(zip(ids, base)) + list(zip(links.icon_a, links.icon_b))
    group_map = _components(ids, edges)
    f['group_id'] = f.icon_id.astype(str).map(group_map)
    # Audit conflicts before rejecting individual crops or collapsing duplicate photos.
    mixed = f.groupby('group_id').culture.nunique()
    conflicts = f[f.group_id.isin(mixed[mixed > 1].index)][['group_id','icon_id','culture','feature_id']].copy()
    f = f[~f.group_id.isin(mixed[mixed > 1].index)].copy()
    f = f[f.culture.isin(classes) & f.feature_type.isin(['left_eye','right_eye'])].copy()
    if review is not None:
        if not review.feature_id.is_unique:
            raise ValueError('Duplicate review ID')
        override = f.feature_id.map(review.set_index('feature_id').quality_status)
        f['quality_status'] = override.combine_first(f.get('quality_status',pd.Series(index=f.index,dtype=object)))
    if 'quality_status' in f:
        f = f[~f.quality_status.fillna('').str.lower().isin(['invalid','rejected','wrong_feature'])].copy()
    f['area'] = pd.to_numeric(f.width)*pd.to_numeric(f.height)
    valid = []
    for key,g in f.groupby(['group_id','icon_id','image_id','face_id'],sort=True):
        if len(g)==2 and set(g.feature_type)=={'left_eye','right_eye'}:
            valid.append(g)
    if not valid:
        raise ValueError('No complete eye pairs')
    f = pd.concat(valid,ignore_index=True)
    exact = audit[audit.reason.fillna('').str.contains('same_bytes',regex=False)]
    imap = _components(f.image_id.astype(str), zip(exact.image_a, exact.image_b))
    f['photo_component'] = f.image_id.astype(str).map(imap)
    # Pick a representative among photos with at least one usable complete pair.
    # Do not combine disconnected groups via photo IDs silently.
    if (f.groupby('photo_component').group_id.nunique()>1).any():
        raise ValueError('Exact photo matches span groups; add confirmed links first')
    keep = f.groupby('photo_component').image_id.transform('min').eq(f.image_id)
    dropped = f.loc[~keep,['feature_id','image_id','icon_id','group_id','photo_component']].copy()
    f = f[keep].copy()
    f = f.sort_values(['group_id','image_id','face_id','feature_type']).reset_index(drop=True)
    # One-pair control: largest minimum eye area, with deterministic tie breaking.
    pairs = f.groupby(['group_id','icon_id','image_id','face_id'],as_index=False).area.min()
    pairs = pairs.sort_values(['group_id','area','image_id','face_id','icon_id'],ascending=[True,False,True,True,True])
    chosen = pairs.drop_duplicates('group_id').drop(columns='area')
    one = f.merge(chosen,on=['group_id','icon_id','image_id','face_id'],how='inner').sort_values(['group_id','feature_type']).reset_index(drop=True)
    assert one.groupby('group_id').size().eq(2).all()
    assert set(one.group_id)==set(f.group_id)
    return one,f,conflicts,dropped


def run_classwise(one, all_eyes, classes=('Russian','Ethiopian'), seed=42, width=32, height=16):
    """Parameter-free path score, classical and group-weighted Hebbian controls.
    Both regimes use identical validation eyes; only train selection changes.
    Group prediction uses the minimum mean class score over validation eyes.
    Nonconvergent recall -> Unknown.
    """
    classes = np.array(sorted(classes))
    gt = one[['group_id','culture']].drop_duplicates().sort_values('group_id').reset_index(drop=True)
    counts = gt.culture.value_counts().reindex(classes,fill_value=0)
    if counts.min()<3:
        raise ValueError(f'Three-fold CV needs >=3 groups per class, got {counts.to_dict()}')
    cv = list(StratifiedKFold(3,shuffle=True,random_state=seed).split(gt,gt.culture))
    score_rows=[]; pred_rows=[]; diag=[]; split_rows=[]
    for fold,(a,b) in enumerate(cv):
        tr_ids=gt.iloc[a].group_id.to_numpy(); te_ids=gt.iloc[b].group_id.to_numpy()
        assert not set(tr_ids)&set(te_ids)
        split_rows.extend(dict(fold=fold,group_id=g,role=role) for role,gs in [('train',tr_ids),('validation',te_ids)] for g in gs)
    meta=all_eyes.reset_index(drop=True)
    X=np.stack([encode_eye(r,width,height) for r in meta.itertuples()])
    y=meta.culture.to_numpy(); groups=meta.group_id.to_numpy()
    for regime in ['one_pair','all_pairs']:
        eligible=meta.feature_id.isin(one.feature_id).to_numpy() if regime=='one_pair' else np.ones(len(meta),dtype=bool)
        for fold,(a,b) in enumerate(cv):
            tr=np.flatnonzero(eligible & np.isin(groups,gt.iloc[a].group_id)); te=np.flatnonzero(np.isin(groups,gt.iloc[b].group_id))
            Xt=X[tr]; Xv=X[te]; yt=y[tr]; gtr=groups[tr]
            raw=np.stack([hamming_matrix(Xv,Xt[yt==c]).min(axis=1) for c in classes],axis=1)
            method_scores={'Direct 1-NN':raw}
            # Identity/null memory must exactly recover direct scores.
            null=HopfieldMemory(seed=seed).fit(Xt); null.W.fill(0)
            R0=np.stack([null.recall(x)[0] for x in Xv]); assert np.array_equal(R0,Xv)
            null_scores=(R0!=Xv).mean(axis=1)[:,None]+np.stack([hamming_matrix(R0,Xt[yt==c]).min(axis=1) for c in classes],axis=1)
            assert np.allclose(null_scores,raw)
            for weighted in ([False,True] if regime=='all_pairs' else [False]):
                tag='group-weighted' if weighted else 'Hebbian'
                def fit(A,G):
                    return GroupWeightedHopfieldMemory(seed=seed).fit(A,G) if weighted else HopfieldMemory(seed=seed).fit(A)
                shared=fit(Xt,gtr)
                rr=[shared.recall(x) for x in Xv]
                R=np.stack([v[0] for v in rr]); ok=np.array([v[1] for v in rr])
                shared_scores=np.stack([hamming_matrix(R,Xt[yt==c]).min(axis=1) for c in classes],axis=1)
                shared_scores[~ok,:]=np.nan
                method_scores[f'Shared recall + 1-NN ({tag})']=shared_scores
                moves=[]; post=[]; path=[]; oks=[]
                for j,c in enumerate(classes):
                    bank=Xt[yt==c]; bank_groups=gtr[yt==c]
                    memory=fit(bank,bank_groups)
                    rec=[memory.recall(x) for x in Xv]
                    R=np.stack([v[0] for v in rec]); ok=np.array([v[1] for v in rec])
                    movement=(R!=Xv).mean(axis=1)
                    after=hamming_matrix(R,bank).min(axis=1)
                    cost=movement+after
                    assert (cost+1e-12>=raw[:,j]).all(), 'Hamming triangle inequality failed'
                    moves.append(movement); post.append(after); path.append(cost); oks.append(ok)
                    diag.append(dict(regime=regime,fold=fold,learning=tag,bank=c,train_groups=len(np.unique(bank_groups)),train_patterns=len(bank),N=X.shape[1],alpha=len(bank)/X.shape[1],convergence=ok.mean(),mean_displacement=movement.mean(),mean_excess=(cost-raw[:,j]).mean(),unique_final_states=len(np.unique(R[ok],axis=0))))
                    score_rows.extend(dict(regime=regime,fold=fold,learning=tag,feature_id=meta.iloc[i].feature_id,group_id=groups[i],culture=y[i],bank=c,raw_distance=raw[t,j],displacement=movement[t],post_distance=after[t],path_cost=cost[t],excess=cost[t]-raw[t,j],converged=bool(ok[t])) for t,i in enumerate(te))
                all_ok=np.stack(oks,axis=1).all(axis=1)
                for label,values in [('Legacy minimum change',moves),('Classwise recall distance',post),('Classwise path',path)]:
                    scores=np.stack(values,axis=1); scores[~all_ok,:]=np.nan
                    method_scores[f'{label} ({tag})']=scores
            for method,scores in method_scores.items():
                for t,i in enumerate(te):
                    pred_rows.append(dict(regime=regime,fold=fold,method=method,level='eye',group_id=groups[i],feature_id=meta.iloc[i].feature_id,culture=y[i],prediction=choose(scores[t],classes)))
                for g in np.unique(groups[te]):
                    mask=groups[te]==g
                    pred_rows.append(dict(regime=regime,fold=fold,method=method,level='group',group_id=g,feature_id='',culture=y[te][mask][0],prediction=choose(scores[mask].mean(axis=0),classes)))
    pred=pd.DataFrame(pred_rows)
    rows=[]
    for (regime,method,level),d in pred.groupby(['regime','method','level']):
        rows.append(dict(regime=regime,method=method,level=level,**metrics(d.culture,d.prediction)))
    return pd.DataFrame(rows),pred,pd.DataFrame(score_rows),pd.DataFrame(diag),pd.DataFrame(split_rows)
