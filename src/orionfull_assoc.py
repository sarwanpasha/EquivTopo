"""prereg_more.txt (B) + addendum 1: Orion-CRC whole slides, lymphocyte-containing epithelial rings vs progression-free survival."""
import os, numpy as np, pandas as pd
from lifelines import CoxPHFitter
from scipy.stats import norm, spearmanr
D = os.environ['W'] + '/datasets/orionfull'
T = pd.read_csv(f'{D}/holes_tiles.csv'); T = T[T['error'].isna()] if 'error' in T else T
G = T.groupby('patient').sum(numeric_only=True); e = G['n_epi'].clip(lower=1)
H = pd.DataFrame({'ring_lym_p100': 100 * G['holes_with_lym'] / e, 'ring_single_lym_p100': 100 * G['holes_single_lym'] / e,
                  'ring_p100': 100 * G['n_holes'] / e, 'frac_lym': G['n_lym'] / G['n'], 'frac_epi': G['n_epi'] / G['n']})
H['tiles'] = T.groupby('patient').size()
O = pd.read_csv(f'{D}/outcome.csv').set_index('case'); X = H.join(O, how='inner')
print('cases with features', len(H), 'with outcome', len(X), 'recurrences', int(X.recurrence.sum()), 'median tiles', X.tiles.median(), 'not in outcome table:', sorted(set(H.index) - set(O.index)))
for ev, lab in (('recurrence', 'event = Recurrence (primary)'), ('ev2', 'event = 1 - PFSCensor (sensitivity)')):
    X['ev2'] = 1 - X.pfs_censor; print(lab, 'events', int(X[ev].sum()))
    for f in ['ring_lym_p100', 'ring_single_lym_p100', 'ring_p100', 'frac_lym', 'frac_epi']:
        d = pd.DataFrame({'t': X.pfs_days, 'e': X[ev], 'x': (X[f] - X[f].mean()) / X[f].std()})
        c = CoxPHFitter().fit(d, 't', 'e'); s = c.summary.loc['x']; z = s['z']
        print(f"  {f:22s} HR/SD {s['exp(coef)']:.2f} [{s['exp(coef) lower 95%']:.2f},{s['exp(coef) upper 95%']:.2f}] two-sided p={s['p']:.3g} one-sided (HR<1) p={norm.cdf(z):.3g}")
    d = pd.DataFrame({'t': X.pfs_days, 'e': X[ev], 'x': (X.ring_lym_p100 - X.ring_lym_p100.mean()) / X.ring_lym_p100.std(), 'l': (X.frac_lym - X.frac_lym.mean()) / X.frac_lym.std()})
    s = CoxPHFitter().fit(d, 't', 'e').summary; print('  joint: rings HR', round(s.loc['x', 'exp(coef)'], 2), 'p', round(s.loc['x', 'p'], 3), '| lymphocyte fraction HR', round(s.loc['l', 'exp(coef)'], 2), 'p', round(s.loc['l', 'p'], 3))
r = spearmanr(X.ring_lym_p100, X.pfs_days); print('Spearman rings vs PFS days', round(r[0], 3), 'p', round(r[1], 3))
X.to_csv(f'{D}/orionfull_patient.csv')
