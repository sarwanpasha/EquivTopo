"""prereg_external.txt (3), EXPLORATORY: cSCC before anti-PD-1 (n=45), lymphocyte-containing epithelial rings in responders vs non-responders."""
import numpy as np, pandas as pd
from scipy.stats import mannwhitneyu
W = '/path/to/EquivTopo_work'; D = f'{W}/datasets/cscc'
T = pd.read_csv(f'{D}/holes_tiles.csv'); T = T[T['error'].isna()] if 'error' in T else T
T['resp'] = [1 if t.split('__')[1] == 'R' else 0 for t in T['tile']]
G = T.groupby('patient').sum(numeric_only=True); e = G['n_epi'].clip(lower=1)
H = pd.DataFrame({'ring_lym_p100': 100 * G['holes_with_lym'] / e, 'ring_single_lym_p100': 100 * G['holes_single_lym'] / e,
                  'ring_p100': 100 * G['n_holes'] / e, 'frac_lym': G['n_lym'] / G['n'], 'frac_epi': G['n_epi'] / G['n']})
H['resp'] = T.groupby('patient')['resp'].max(); H['tiles'] = T.groupby('patient').size()
print('patients', len(H), 'responders', int(H.resp.sum()), 'non-responders', int((1 - H.resp).sum()), 'median tiles', H.tiles.median())
print('class fractions over all tiles:', {k: round(float(G[f'n_{k}'].sum() / G['n'].sum()), 3) for k in ['epi', 'lym', 'pla', 'neu', 'con', 'eos', 'oth']})
for f in ['ring_lym_p100', 'ring_single_lym_p100', 'ring_p100', 'frac_lym', 'frac_epi']:
    a = H.loc[H.resp == 1, f]; b = H.loc[H.resp == 0, f]; u = mannwhitneyu(a, b, alternative='greater')
    print(f"{f:22s} median responders {a.median():.3f} vs non-responders {b.median():.3f}; AUC {u.statistic / (len(a) * len(b)):.3f}; one-sided p={u.pvalue:.3g}")
H.to_csv(f'{D}/cscc_patient.csv')
