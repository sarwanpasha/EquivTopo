"""Summarise results_fm: mean +- sd per dataset/variant and paired tests of the fusion models vs every baseline.
TCGA tasks are scored per patient (mean tile probability) with AUROC; the rest with macro-F1 (and weighted F1 for official BRACS)."""
import json, glob, sys, collections
import numpy as np
from scipy.stats import ttest_rel
from sklearn.metrics import roc_auc_score
W = '/path/to/EquivTopo_work'
R = collections.defaultdict(dict); BV = collections.defaultdict(dict)
import os
for f in glob.glob(W + '/results_fm' + os.environ.get('FM_TAG', '') + '/*.json'):
    j = json.load(open(f))
    ds = j['dataset'] + ('_official' if j.get('split', 'random') == 'official' else '')
    if ds.startswith('tcga'):
        P = collections.defaultdict(list); Y = {}
        lab = {}
        for nm, p in zip(j['test_names'], j['test_prob']):
            pid = nm.split('__')[0]; P[pid].append(p[1])
        # patient labels: recover from the cache-free json (labels are identical for all tiles of a patient)
        y = j.get('test_y')
        if y is None:
            continue
        for nm, yy in zip(j['test_names'], y):
            Y[nm.split('__')[0]] = yy
        ks = sorted(P)
        m = roc_auc_score([Y[k] for k in ks], [np.mean(P[k]) for k in ks])
    elif ds.endswith('_official'):
        m = j['test']['weighted_f1']
    else:
        m = j['test']['macro_f1']
    # several learning rates per seed: keep the run with the best VALIDATION macro-F1 (same rule for every variant)
    k = (ds, j['variant']); vv = j['val']['macro_f1']
    if j['seed'] not in BV[k] or vv > BV[k][j['seed']]:
        BV[k][j['seed']] = vv; R[k][j['seed']] = m
dss = sorted({d for d, _ in R})
V = ['fm_ltopoctx', 'fm_ltopo', 'fm_ltopo_type', 'fm_capctx', 'fm_cap', 'fm_abmil', 'fm_mean']
B = ['fm_capctx', 'fm_cap', 'fm_abmil', 'fm_mean']
for d in dss:
    print('==', d, '(metric: %s)' % ('patient AUROC' if d.startswith('tcga') else 'weighted F1' if d.endswith('official') else 'macro-F1'))
    for v in V:
        a = np.array(list(R[(d, v)].values()))
        if len(a):
            print(f'  {v:14s} n={len(a):2d} {a.mean():.4f} +- {a.std():.4f}')
    for L in ['fm_ltopoctx', 'fm_ltopo']:
        P_, out = [], []
        for c in B + (['fm_ltopo'] if L == 'fm_ltopoctx' else []):
            S = sorted(set(R[(d, L)]) & set(R[(d, c)]))
            if len(S) < 3:
                continue
            a = np.array([R[(d, L)][s] for s in S]); b = np.array([R[(d, c)][s] for s in S])
            p = ttest_rel(a, b).pvalue; P_.append(p); out.append((c, a.mean() - b.mean(), p, int((a > b).sum()), len(S)))
        o = np.argsort(P_); H = np.zeros(len(P_)); r = 0
        for k, i in enumerate(o):
            r = max(r, min(1, (len(P_) - k) * P_[i])); H[i] = r
        print('   ', L, ' | '.join(f'{c}:{dd:+.4f} p={p:.3g}{"*" if H[k] < 0.05 else ""} {w}/{n}' for k, (c, dd, p, w, n) in enumerate(out)))
