"""Random-effects (DerSimonian-Laird) meta-analysis of the adjusted per-SD odds ratio (C2 vs C1) from the fitted models in holes_assoc.csv."""
import sys, numpy as np, pandas as pd
from scipy.stats import norm
W = '/path/to/EquivTopo_work'
def meta(b, se):
    w = 1 / se**2; fe = (w * b).sum() / w.sum(); Q = (w * (b - fe)**2).sum(); df = len(b) - 1
    tau = max(0, (Q - df) / (w.sum() - (w**2).sum() / w.sum())) if df > 0 else 0; wr = 1 / (se**2 + tau); m = (wr * b).sum() / wr.sum(); s = wr.sum()**-.5
    return np.exp(m), np.exp(m - 1.96 * s), np.exp(m + 1.96 * s), 2 * norm.sf(abs(m / s)), (100 * max(0, (Q - df) / Q) if Q > 0 else 0)
for f in ['holes_with_lym_p100', 'holes_single_lym_p100', 'h1_per100_epi', 'holes_single_con_p100', 'holes_nolym_p100']:
    R = {}
    for ds in ['tcga', 'stad', 'ucec', 'esca', 'paad']:
        A = pd.read_csv(f'{W}/datasets/{ds}/holes_assoc.csv'); r = A[(A.feature == f) & (A.cohort == 'all') & A.adjusted]
        if len(r):
            r = r.iloc[0]; R[ds] = (np.log(r.OR), (np.log(r.hi) - np.log(r.lo)) / 3.92, int(r.n))
    print(f, {k: (round(float(np.exp(v[0])), 2), v[2]) for k, v in R.items()})
    for nm, ks in [('replication cohorts stad+ucec+esca+paad', ['stad', 'ucec', 'esca', 'paad']), ('evaluable replication stad+ucec+esca', ['stad', 'ucec', 'esca']), ('all five incl. discovery', ['tcga', 'stad', 'ucec', 'esca', 'paad'])]:
        ks = [k for k in ks if k in R]; o = meta(np.array([R[k][0] for k in ks]), np.array([R[k][1] for k in ks]))
        print(f'   {nm:42s} k={len(ks)} OR {o[0]:.2f} [{o[1]:.2f},{o[2]:.2f}] p={o[3]:.2g} I2={o[4]:.0f}%')
