# Robustness of the replicated topology findings (C2 vs C1).
import numpy as np, pandas as pd, statsmodels.api as sm
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
exec(open('tcga_assoc.py').read().split("out = []")[0])        # reuse data loading / standardisation / split
d = df[df.immune.isin(['C1', 'C2'])].copy(); d['y'] = (d.immune == 'C2').astype(int)
ctrl = ['age', 'stage', 'msi', 'frac_epi', 'frac_lym', 'frac_con', 'lym_within20_epi', 'lym_epi_meandist', 'density']

def logit(sub, f, cols, tag):
    s = sub[[f] + cols + ['y']].dropna()
    m = sm.Logit(s.y, sm.add_constant(s[[f] + cols])).fit(disp=0)
    print(f'{tag:42s} {f:16s} OR/SD={np.exp(m.params[f]):.2f} [{np.exp(m.conf_int().loc[f,0]):.2f},{np.exp(m.conf_int().loc[f,1]):.2f}] p={m.pvalues[f]:.2g} n={len(s)} (C2={int(s.y.sum())})')

for f in ['h1_per100_epi', 'h0_lym', 'h1_epi']:
    logit(d, f, [], 'unadjusted')
    logit(d, f, ctrl, 'adj: age,stage,MSI,fractions,lym proximity,density')
    logit(d[d.msi == 0], f, [c for c in ctrl if c != 'msi'], 'MSS only, adjusted')
    logit(d[d.split == 1], f, ctrl, 'validation sites only, adjusted')

# Does the topology feature add predictive value over all non-topological features? (5-fold CV AUROC, repeated)
base = ctrl; full = ctrl + ['h1_per100_epi', 'h0_lym']
s = d[full + ['y']].dropna()
for cols, tag in [(base, 'non-topological'), (full, 'non-topological + 2 topology features')]:
    aucs = []
    for rep in range(20):
        p = cross_val_predict(LogisticRegression(max_iter=2000), s[cols], s.y, cv=StratifiedKFold(5, shuffle=True, random_state=rep), method='predict_proba')[:, 1]
        aucs.append(roc_auc_score(s.y, p))
    print(f'CV AUROC {tag:40s} {np.mean(aucs):.3f} +- {np.std(aucs):.3f}')
print('corr h1_per100_epi vs lym_within20_epi', round(d[['h1_per100_epi', 'lym_within20_epi']].corr().iloc[0, 1], 3),
      ' vs frac_lym', round(d[['h1_per100_epi', 'frac_lym']].corr().iloc[0, 1], 3))
