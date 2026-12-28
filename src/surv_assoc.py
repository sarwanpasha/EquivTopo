"""Pre-specified outcome analysis: Cox models for OS / DSS / PFS per SD of ring features,
adjusted for age and stage (and MSI where available).  usage: surv_assoc.py <ds>"""
import sys, numpy as np, pandas as pd
from lifelines import CoxPHFitter
DS = sys.argv[1]
src = open('tcga_assoc.py').read().split("out = []")[0].replace("datasets/tcga'", f"datasets/{DS}'")
exec(src)
T = pd.read_csv(f'{W}/holes_tiles.csv'); T = T[T['error'].isna()] if 'error' in T else T
G = T.groupby('patient').sum(numeric_only=True); e = G['n_epi'].clip(lower=1)
H = pd.DataFrame({'ring_lym_p100': 100 * G['holes_with_lym'] / e, 'ring_single_lym_p100': 100 * G['holes_single_lym'] / e,
                  'ring_p100': 100 * G['n_holes'] / e})
H = (H - H.mean()) / H.std()
d = df.join(H, how='inner')
print(DS, 'patients', len(d))
for ep in ['OS', 'DSS', 'PFS']:
    for f in H.columns:
        for adj in ([], ['age', 'stage'], ['age', 'stage', 'frac_lym', 'lym_within20_epi']):
            cols = [f] + [c for c in adj if c in d]
            s = d[[f'{ep}_t', f'{ep}_e'] + cols].dropna(); s = s[s[f'{ep}_t'] > 0]
            if len(s) < 50 or s[f'{ep}_e'].sum() < 15:
                continue
            try:
                m = CoxPHFitter().fit(s, f'{ep}_t', f'{ep}_e'); r = m.summary.loc[f]
                print(f"{ep} {f:22s} adj={'+'.join(adj) or 'none':32s} n={len(s)} ev={int(s[f'{ep}_e'].sum())} HR={r['exp(coef)']:.3f} [{r['exp(coef) lower 95%']:.2f},{r['exp(coef) upper 95%']:.2f}] p={r['p']:.3g}")
            except Exception as ex:
                print(ep, f, 'fail', str(ex)[:60])
