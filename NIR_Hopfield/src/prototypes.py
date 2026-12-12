import numpy as np
from collections import defaultdict, Counter
from sklearn.cluster import KMeans
from .hopfield import HopfieldMemory

def explicit_prototypes(X, y, k, seed=42):
    P, L = [], []
    for label in np.unique(y):
        z = X[y == label].astype(float)
        if len(np.unique(z,axis=0)) < k:
            return None
        centers = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(z).cluster_centers_
        p = np.unique(np.where(centers >= 0,1,-1).astype(np.int8),axis=0)
        if len(p) != k:
            return None
        P.extend(p); L.extend([label]*k)
    return np.stack(P), np.asarray(L)


def discover_attractors(X, y, groups, architecture, seed=42, min_support=2, min_purity=0.7, memory=None):
    classes = np.unique(y)
    banks = [('shared', X)] if architecture == 'shared' else [(label,X[y==label]) for label in classes]
    records = []
    for bank, train in banks:
        memory_bank = memory if bank == "shared" and memory is not None else HopfieldMemory(seed=seed).fit(train)
        if np.allclose(memory_bank.W,0):
            continue  # zero memory is not evidence of associative structure
        reached = defaultdict(dict)
        for x,label,g in zip(X,y,groups):
            state, converged, _ = memory_bank.recall(x)
            if converged:
                reached[state.tobytes()][g] = label
        for key, members in reached.items():
            counts = Counter(members.values())
            label,n = sorted(counts.items(), key=lambda t:(-t[1],str(t[0])))[0]
            support = len(members); purity = n/support
            state = np.frombuffer(key,dtype=np.int8).copy()
            accepted = support >= min_support and purity >= min_purity and (bank == 'shared' or bank == label)
            records.append(dict(bank=bank,bank_P=len(train),bank_alpha=len(train)/train.shape[1],label=label,state=state,support=support,purity=purity,
                                class_counts=dict(counts),accepted=accepted,
                                stored=bool(np.any(np.all(train==state,axis=1))),
                                inverted=bool(np.any(np.all(train==-state,axis=1)))))
    return records


def associative_prototypes(records, classes, k):
    P,L = [],[]
    for label in classes:
        valid = [a for a in records if a['accepted'] and a['label']==label]
        valid.sort(key=lambda a:(-a['support'],-a['purity'],a['state'].tobytes()))
        unique = {a['state'].tobytes(): a for a in reversed(valid)}
        chosen = sorted(unique.values(),key=lambda a:(-a['support'],-a['purity'],a['state'].tobytes()))[:k]
        if len(chosen)!=k: return None
        P.extend(a['state'] for a in chosen); L.extend([label]*k)
    return np.stack(P),np.asarray(L)


def predict_nearest(X, P, labels):
    # Same raw input, same Hamming distance, same tie policy for all methods.
    distances = (X[:,None,:] != P[None,:,:]).mean(axis=2)
    out = []
    for d in distances:
        nearest = np.unique(labels[d == d.min()])
        out.append(str(nearest[0]) if len(nearest)==1 else 'Unknown')
    return np.asarray(out)

