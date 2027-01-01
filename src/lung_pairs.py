"""EXPLORATORY: which enclosure entries carry the lung signal. Family-wise p by permuting outcomes (max statistic over all tested pairs)."""
import sys, numpy as np
from scipy.stats import rankdata, spearmanr
D = np.load(sys.argv[1], allow_pickle=True); y, Z, T = D['y'], D['ZE'], [str(t) for t in D['types']] + ['ANY']; st = D['stage'][:, 0]
W = ['Cancer', 'Endothelial cell']; X = Z.reshape(len(y), -1); nm = [f'{a} encloses {b}' for a in W for b in T]
k = (X != 0).mean(0) >= .1; R = np.apply_along_axis(rankdata, 0, X[:, k]); nm = [n for n, q in zip(nm, k) if q]; n1 = y.sum(); n0 = len(y) - n1
auc = lambda v: (v @ R - n1 * (n1 + 1) / 2) / (n1 * n0); a = auc(y); rng = np.random.default_rng(0)
M = np.array([np.abs(auc(rng.permutation(y)) - .5).max() for _ in range(5000)]); print('pairs tested', len(nm), '| AUC > 0.5 = more in patients who died within 36 months')
for i in np.argsort(-np.abs(a - .5))[:12]:
    v = X[:, np.flatnonzero(k)[i]]; c = [round(float(spearmanr(v, q)[0]), 2) for q in (st, D['comp'][:, T.index('Cancer')])]
    print(f'  {nm[i]:38s} AUC {a[i]:.3f} family-wise p={(1 + (M >= abs(a[i] - .5)).sum()) / 5001:.3g} | rho with stage {c[0]}, cancer fraction {c[1]} | median Z {np.median(v[y == 1]):.2f} vs {np.median(v[y == 0]):.2f}')
