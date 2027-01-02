"""Nested comparison of feature blocks on identical repeated patient-level folds (prereg_multiplex.txt).
input npz: pid, y (1 = death within 36 months, 0 = followed beyond 36 months), blocks named stage, comp, ZC, ZE (patients x features).
usage: mx_eval.py <features.npz> [repeats]"""
import sys, warnings, numpy as np; warnings.filterwarnings('ignore')
from multiprocessing import Pool
from scipy.stats import t as tdist
from sklearn.linear_model import LogisticRegressionCV
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
SETS = {'stage': ['stage'], 'composition': ['comp'], 'composition+contact': ['comp', 'ZC'], 'composition+contact+enclosure': ['comp', 'ZC', 'ZE'],
        'stage+composition': ['stage', 'comp'], 'stage+composition+contact': ['stage', 'comp', 'ZC'], 'FULL': ['stage', 'comp', 'ZC', 'ZE']}


def block(D, n, tr):   # z-score on training patients; each block is scaled to unit total variance so its size does not decide its weight
    X = D[n].reshape(len(D['y']), -1).astype(float); m, s = X[tr].mean(0), X[tr].std(0); k = s > 1e-9
    return (X[:, k] - m[k]) / s[k] / np.sqrt(max(k.sum(), 1))


def one(a):
    D, rep = a; y = D['y']; out = []
    folds = StratifiedKFold(5, shuffle=True, random_state=rep).split(y, y) if rep >= 0 else [(np.flatnonzero((D['part'] >= 0) & (D['part'] != k)), np.flatnonzero(D['part'] == k)) for k in range(5)]
    for f, (tr, te) in enumerate(folds):
        r = {}
        for n, bl in SETS.items():
            X = np.concatenate([block(D, b, tr) for b in bl], 1)
            c = LogisticRegressionCV(Cs=np.logspace(-3, 2, 8), cv=StratifiedKFold(4, shuffle=True, random_state=abs(rep)), scoring='roc_auc', class_weight='balanced', max_iter=3000).fit(X[tr], y[tr])
            t = te[~np.isin(D['pid'][te], D['skip'])] if 'skip' in D else te   # test patients that a compared method cannot score
            r[n] = roc_auc_score(y[t], c.decision_function(X[t]))
        out.append(r)
    return out


if __name__ == '__main__':
    import os
    D = dict(np.load(sys.argv[1], allow_pickle=True)); assert len(set(D['pid'])) == len(D['pid']); R = int(sys.argv[2]) if len(sys.argv) > 2 else 20
    with Pool(int(os.environ.get('P', 2))) as p: O = [r for o in p.map(one, [(D, i) for i in range(R)]) for r in o]
    print('patients', len(D['y']), 'events', int(D['y'].sum()), 'folds', len(O))
    for n in SETS: v = np.array([r[n] for r in O]); print(f'  {n:32s} AUROC {v.mean():.3f} (sd over folds {v.std():.3f})')
    for lab, a, b in (('PRIMARY', 'FULL', 'stage+composition+contact'), ('secondary', 'composition+contact+enclosure', 'composition+contact')):
        d = np.array([r[a] - r[b] for r in O]); se = np.sqrt(d.var(ddof=1) * (1 / len(d) + 1 / 4))   # Nadeau-Bengio, test/train = 1/4
        print(f'{lab}: {a} minus {b} = {d.mean():+.4f}, one-sided p={tdist.sf(d.mean() / se, len(d) - 1):.3g}')
    if 'part' in D:
        v = one((D, -1)); print('published HiGINE folds (test parts 0-4), mean AUROC:', {n: round(float(np.mean([r[n] for r in v])), 3) for n in SETS})
