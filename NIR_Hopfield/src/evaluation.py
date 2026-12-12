import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

def metrics(true,pred):
    true=np.asarray(true,dtype=str); pred=np.asarray(pred,dtype=str)
    labels=np.unique(true)
    keep=pred!='Unknown'
    recalls=[np.mean(pred[true==label]==label) for label in labels]
    return dict(n=len(true),accuracy=float(np.mean(true==pred)),
                balanced_accuracy=float(np.mean(recalls)),
                macro_f1=f1_score(true,pred,labels=labels,average='macro',zero_division=0),
                coverage=float(keep.mean()),
                selective_accuracy=float(np.mean(true[keep]==pred[keep])) if keep.any() else np.nan)


def group_predictions(pred, keys):
    return pred.groupby(keys+['group_id','culture'],as_index=False).prediction.agg(lambda x: x.iloc[0] if x.nunique()==1 else 'Unknown')


def summarize(pred, keys, n_splits):
    gp=group_predictions(pred,keys+['fold'])
    rows=[]
    for level,df in [('eye',pred),('group',gp)]:
        for key,g in df.groupby(keys,dropna=False):
            if not isinstance(key,tuple): key=(key,)
            if g.fold.nunique()!=n_splits: continue
            rows.append(dict(zip(keys,key),level=level,**metrics(g.culture,g.prediction)))
    return pd.DataFrame(rows),gp


def paired_metrics(pred, keys):
    rows=[]
    for key,g in pred.groupby(keys+['fold','k'],dropna=False):
        base='Direct 1-NN' if key[-1]==0 else 'Explicit prototypes'
        control=g[g.method==base].set_index('feature_id')
        for method,h in g[g.method!=base].groupby('method'):
            if control.empty: continue
            h=h.set_index('feature_id')
            assert h.index.is_unique and control.index.is_unique and set(h.index)==set(control.index)
            h=h.loc[control.index]
            assert h.culture.equals(control.culture)
            a=control.prediction.eq(control.culture); b=h.prediction.eq(h.culture)
            base_scores=metrics(control.culture,control.prediction)
            method_scores=metrics(h.culture,h.prediction)
            rows.append(dict(zip(keys+['fold','k'],key),method=method,n=len(h),
                             corrected=int((~a & b).sum()),broken=int((a & ~b).sum()),
                             **{f'control_{k}':v for k,v in base_scores.items() if k!='n'},
                             **{f'method_{k}':v for k,v in method_scores.items() if k!='n'},
                             delta_accuracy=float(b.mean()-a.mean()),
                             delta_macro_f1=method_scores['macro_f1']-base_scores['macro_f1']))
    return pd.DataFrame(rows)


def fold_metrics(pred, keys):
    """Metrics for each available fold, including incomplete prototype configurations."""
    rows=[]
    gp=group_predictions(pred,keys)
    for level,df in [('eye',pred),('group',gp)]:
        for key,g in df.groupby(keys,dropna=False):
            if not isinstance(key,tuple): key=(key,)
            rows.append(dict(zip(keys,key),level=level,**metrics(g.culture,g.prediction)))
    return pd.DataFrame(rows)
