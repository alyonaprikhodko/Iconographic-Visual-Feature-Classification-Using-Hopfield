import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.neighbors import NearestCentroid
from sklearn.svm import SVC
from sklearn.cluster import KMeans
from .hopfield import HopfieldMemory, CenteredHopfieldMemory
from .prototypes import discover_attractors, associative_prototypes, explicit_prototypes, predict_nearest

class MultiPrototypeClassifier:
    def __init__(self, n_prototypes=3, seed=42):
        self.n_prototypes = n_prototypes
        self.seed = seed

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        self.prototypes = []
        self.labels = []
        for label in np.unique(y):
            samples = X[y == label]
            k = min(self.n_prototypes, len(samples))
            model = KMeans(n_clusters=k,random_state=self.seed,n_init=10).fit(samples)
            self.prototypes.extend(model.cluster_centers_)
            self.labels.extend([label] * k)
        self.prototypes = np.asarray(self.prototypes)
        self.labels = np.asarray(self.labels)
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        distances = ((X[:, None, :] - self.prototypes[None, :, :]) ** 2).sum(axis=2)
        return self.labels[distances.argmin(axis=1)]

def overlap_summary(X,y,groups):
    a,b=np.triu_indices(len(X),1)
    different=groups[a]!=groups[b]
    sim=(X[a]==X[b]).mean(axis=1)*2-1
    within=different & (y[a]==y[b]); between=different & (y[a]!=y[b])
    return dict(within_overlap=float(sim[within].mean()) if within.any() else np.nan,
                between_overlap=float(sim[between].mean()) if between.any() else np.nan)

def experiment(ENC,y,groups,meta,group_table,cv,repeats=3, seed=42, budgets_proto=(1,2), min_support=2, min_purity=.7, mode="load", H=None):
    preds=[]; diag=[]; states_log=[]; availability=[]; split_log=[]; prototype_log=[]
    classes=np.unique(y)
    for fold,(a,b) in enumerate(cv.split(group_table,group_table.culture)):
        train=group_table.iloc[a]; valid=group_table.iloc[b]
        te=np.flatnonzero(np.isin(groups,valid.group_id))
        cap=int(train.culture.value_counts().min())
        budgets=sorted(set([v for v in [2,4,8,16,32] if v<=cap]+[cap])) if mode=="load" else [-1]
        for rep in range(repeats):
            rng=np.random.default_rng(seed+100*fold+rep)
            orders={c:rng.permutation(train.loc[train.culture==c,'group_id'].to_numpy()) for c in classes}
            for kgroup in budgets:
                chosen=np.concatenate([orders[c][:kgroup] for c in classes]) if mode=="load" else train.group_id.to_numpy()
                tr=np.flatnonzero(np.isin(groups,chosen))
                assert not set(groups[tr]) & set(groups[te])
                split_log.extend(dict(fold=fold,repeat=rep,groups_per_class=kgroup,group_id=g,role=role) for role,gs in [('train',chosen),('validation',valid.group_id)] for g in gs)
                for (w,h),X in ENC.items():
                    common=dict(fold=fold,repeat=rep,groups_per_class=kgroup,width=w,height=h,N=X.shape[1],P=len(tr),alpha=len(tr)/X.shape[1])
                    mem=HopfieldMemory(seed=seed).fit(X[tr])
                    recalled=[mem.recall(x) for x in X[te]]
                    R=np.stack([r[0] for r in recalled]); ok=np.array([r[1] for r in recalled])
                    direct=predict_nearest(X[te],X[tr],y[tr]); after=predict_nearest(R,X[tr],y[tr]).astype(object); after[~ok]='Unknown'
                    diag.append(dict(**common,**overlap_summary(X[tr],y[tr],groups[tr]),convergence=ok.mean(),unique_validation_states=len(np.unique(R[ok],axis=0)),input_similarity=(R==X[te]).mean(),corrected=int(((direct!=y[te])&(after==y[te])).sum()),broken=int(((direct==y[te])&(after!=y[te])).sum())))
                    models=[('Direct 1-NN',0,direct),('Recall + 1-NN',0,after)]
                    if mode=='full':
                        models.append(('Majority',0,DummyClassifier(strategy='most_frequent').fit(X[tr],y[tr]).predict(X[te])))
                        models.append(('Nearest centroid (continuous)',0,NearestCentroid().fit(X[tr],y[tr]).predict(X[te])))
                        models.append(('Multi-prototype (continuous K-means)',0,MultiPrototypeClassifier(seed=seed).fit(X[tr],y[tr]).predict(X[te])))
                        if H is not None: models.append(('HOG + SVM',0,SVC(C=1,kernel='linear').fit(H[tr],y[tr]).predict(H[te])))
                        centered=CenteredHopfieldMemory(seed=seed).fit(X[tr])
                        cr=[centered.recall(x) for x in X[te]]
                        cp=predict_nearest(np.stack([v[0] for v in cr]),X[tr],y[tr]).astype(object)
                        cp[~np.array([v[1] for v in cr])]='Unknown'
                        models.append(('Centered shared + 1-NN',0,cp))
                    for arch in ['shared','classwise']:
                        pool=discover_attractors(X[tr],y[tr],groups[tr],arch,seed,min_support,min_purity,mem if arch=="shared" else None)
                        for i,r in enumerate(pool):
                            states_log.append(dict(**common,architecture=arch,attractor_id=i,**{key:v for key,v in r.items() if key!='state'},state_bits=''.join('1' if v==1 else '0' for v in r['state'])))
                        if mode=='full' and arch=='shared':
                            lookup={r['state'].tobytes():r['label'] for r in pool if r['accepted']}
                            exact=np.array([lookup.get(r.tobytes(),'Unknown') if v else 'Unknown' for r,v in zip(R,ok)])
                            models.append(('Exact attractors',0,exact))
                        for k in budgets_proto:
                            bank=associative_prototypes(pool,classes,k)
                            name=f'Hopfield {arch}'
                            availability.append(dict(**common,method=name,k=k,available=bank is not None,**{f'eligible_{c}':len({r['state'].tobytes() for r in pool if r['accepted'] and r['label']==c}) for c in classes}))
                            if bank is not None:
                                models.append((name,k,predict_nearest(X[te],*bank)))
                                prototype_log.extend(dict(**common,method=name,k=k,prototype_id=i,label=l,state_bits=''.join('1' if v==1 else '0' for v in s)) for i,(s,l) in enumerate(zip(*bank)))
                    for k in budgets_proto:
                        bank=explicit_prototypes(X[tr],y[tr],k,seed)
                        availability.append(dict(**common,method='Explicit prototypes',k=k,available=bank is not None))
                        if bank is not None:
                            models.append(('Explicit prototypes',k,predict_nearest(X[te],*bank)))
                            prototype_log.extend(dict(**common,method='Explicit prototypes',k=k,prototype_id=i,label=l,state_bits=''.join('1' if v==1 else '0' for v in s)) for i,(s,l) in enumerate(zip(*bank)))
                    for name,k,pred in models:
                        preds.extend(dict(**common,method=name,k=k,feature_id=meta.iloc[i].feature_id,group_id=groups[i],culture=y[i],prediction=str(v)) for i,v in zip(te,pred))
    return tuple(map(pd.DataFrame,(preds,diag,states_log,availability,split_log,prototype_log)))

