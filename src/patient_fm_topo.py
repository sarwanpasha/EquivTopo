"""Patient-level test: does epithelial-ring topology add to foundation-model features?
Task: Thorsson C2 vs C1 (and MSI) in TCGA COADREAD and STAD.  Repeated stratified 5-fold CV (20 repeats),
L2-logistic with inner CV for C; features standardised inside each fold.
Models: FM (PCA of mean tile embedding) | FM + non-topological spatial features (composition, density, proximity)
        | FM + spatial + ring topology.   usage: patient_fm_topo.py <tcga|stad> [fmtag]"""
import sys, glob, os, numpy as np, pandas as pd, torch, collections
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegressionCV
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score
from scipy.stats import ttest_rel
DS = sys.argv[1]; TAG = sys.argv[2] if len(sys.argv) > 2 else ''
W = '/path/to/EquivTopo_work'; D = f'{W}/datasets/{DS}'
E = collections.defaultdict(list)
for p in glob.glob(f'{W}/fm{TAG}/{DS}_s*.pt'):
    for nm, v in torch.load(p, weights_only=False).items():
        E[nm.split('__')[0]].append(v['emb'].float().mean(0).numpy())
FM = pd.DataFrame({k: np.mean(v, 0) for k, v in E.items()}).T
L = pd.read_csv(f'{D}/labels.tsv', sep='\t').set_index('patient')
F = pd.read_csv(f'{D}/topofeat_patients.csv').set_index('patient')
T = pd.read_csv(f'{D}/holes_tiles.csv'); T = T[T['error'].isna()] if 'error' in T else T
G = T.groupby('patient').sum(numeric_only=True); e = G['n_epi'].clip(lower=1)
R = pd.DataFrame({'ring_p100': 100 * G['n_holes'] / e, 'ring_lym_p100': 100 * G['holes_with_lym'] / e,
                  'ring_single_lym_p100': 100 * G['holes_single_lym'] / e, 'ring_single_p100': 100 * G['holes_single'] / e})
spat = [c for c in F.columns if c.startswith('frac_') or c in ('lym_within20_epi', 'lym_epi_meandist', 'density')]
topo = list(R.columns) + [c for c in F.columns if c.startswith(('h0_', 'h1_'))]
X = FM.join(F[spat + [c for c in topo if c in F]], how='inner').join(R, how='inner').join(L, how='inner')
print(DS, TAG, 'patients', len(X), 'FM dim', FM.shape[1])
fmc = list(FM.columns)
for task, col, pos, neg in [('C2vsC1', 'immune', 'C2', 'C1'), ('MSI', 'msi', 1, 0)]:
    d = X[X[col].isin([pos, neg])].copy(); y = (d[col] == pos).astype(int).values
    d = d.fillna(d.median(numeric_only=True))
    sets = {'FM': fmc, 'FM+spatial': fmc + spat, 'FM+spatial+topo': fmc + spat + [c for c in topo if c in d],
            'spatial': spat, 'spatial+topo': spat + [c for c in topo if c in d]}
    res = collections.defaultdict(list)
    for rep in range(20):
        for name, cols in sets.items():
            P = np.zeros(len(y))
            for tr, te in StratifiedKFold(5, shuffle=True, random_state=rep).split(d, y):
                A = d.iloc[tr][cols].values.astype(float); B = d.iloc[te][cols].values.astype(float)
                nfm = sum(c in fmc for c in cols)
                if nfm:  # PCA only on the FM block, fitted on the training fold
                    sc = StandardScaler().fit(A[:, :nfm]); pca = PCA(32, random_state=0).fit(sc.transform(A[:, :nfm]))
                    A = np.hstack([pca.transform(sc.transform(A[:, :nfm])), A[:, nfm:]]); B = np.hstack([pca.transform(sc.transform(B[:, :nfm])), B[:, nfm:]])
                m = make_pipeline(StandardScaler(), LogisticRegressionCV(Cs=8, cv=4, max_iter=3000, scoring='roc_auc')).fit(A, y[tr])
                P[te] = m.predict_proba(B)[:, 1]
            res[name].append(roc_auc_score(y, P))
    print(f'== {task}: n={len(y)} pos={y.sum()}')
    for k, v in res.items():
        print(f'   {k:18s} AUROC {np.mean(v):.4f} +- {np.std(v):.4f}')
    for a, b in [('FM+spatial+topo', 'FM'), ('FM+spatial+topo', 'FM+spatial'), ('spatial+topo', 'spatial')]:
        x, z = np.array(res[a]), np.array(res[b])
        print(f'   {a} vs {b}: {x.mean() - z.mean():+.4f} (repeats won {(x > z).sum()}/20; CV repeats are not independent)')
