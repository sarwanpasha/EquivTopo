"""Which cells fill the epithelial H1 holes, and which fillers carry the C2-vs-C1 association?
usage: holes_assoc.py <tcga|stad>"""
import sys, numpy as np, pandas as pd, statsmodels.api as sm
DS = sys.argv[1] if len(sys.argv) > 1 else 'tcga'
src = open('tcga_assoc.py').read().split("out = []")[0].replace("datasets/tcga'", f"datasets/{DS}'")
exec(src)  # -> df (standardised topo features, stage, age, msi, split by TSS), W
T = pd.read_csv(f'{W}/holes_tiles.csv')
if 'error' in T:
    T = T[T['error'].isna()]
NM = ['oth', 'lym', 'pla', 'neu', 'con', 'eos']
T['holes_lym'] = T['holes_with_lym']; T['holes_nolym'] = T['n_holes'] - T['holes_with_lym']
T['holes_immune'] = T[['holes_with_lym', 'holes_with_pla', 'holes_with_neu', 'holes_with_eos']].max(axis=1)
G = T.groupby('patient').sum(numeric_only=True)
H = pd.DataFrame(index=G.index)
e = G['n_epi'].clip(lower=1)
for c in ['n_holes', 'h1_epi', 'holes_single', 'holes_lym', 'holes_nolym', 'holes_small', 'holes_large', 'holes_small_lym', 'holes_large_lym', 'holes_single_lym', 'holes_single_con'] + [f'holes_with_{n}' for n in NM] + [f'holes_only_{n}' for n in NM]:
    H[c + '_p100'] = 100 * G[c] / e
H['size_mean'] = T.groupby('patient')['hole_size_mean'].mean()
for n in NM:  # share of all cells of type n that sit inside an epithelial ring
    H[f'enclosed_frac_{n}'] = G[f'fill_{n}'] / G[f'n_{n}'].clip(lower=1)
print(DS, 'tiles', len(T), 'patients', len(H))
print('tile-level n_holes == h1_epi:', float((T['n_holes'] == T['h1_epi']).mean()),
      'corr', float(np.corrcoef(T['n_holes'], T['h1_epi'])[0, 1]))
print('filler composition (all holes, % of filler cells):',
      {n: round(100 * G[f'fill_{n}'].sum() / sum(G[f'fill_{k}'].sum() for k in NM), 1) for n in NM})
print('holes containing a lymphocyte: %.1f%%; only lymphocytes: %.1f%%; only connective: %.1f%%; single-cell holes %.1f%%' % (
    100 * G['holes_with_lym'].sum() / G['n_holes'].sum(), 100 * G['holes_only_lym'].sum() / G['n_holes'].sum(),
    100 * G['holes_only_con'].sum() / G['n_holes'].sum(), 100 * G['holes_single'].sum() / G['n_holes'].sum()))
d = df.join(H, how='inner')
hf = list(H.columns)
d[hf] = (d[hf] - d[hf].mean()) / d[hf].std()
d = d[d['immune'].isin(['C1', 'C2'])].copy(); d['y'] = (d['immune'] == 'C2').astype(float)
cov = ['age', 'stage', 'msi', 'frac_epi', 'frac_lym', 'frac_con', 'lym_within20_epi', 'lym_epi_meandist', 'density']
cov = [c for c in cov if c in d]
print('class counts C1/C2:', int((d.y == 0).sum()), int((d.y == 1).sum()), '| covariates usable:', [c for c in cov if d[c].notna().sum() > 0 and d[c].std() > 0])


def logit(sub, xs):
    xs = [xs[0]] + [x for x in xs[1:] if sub[x].notna().sum() > 0]  # drop covariates absent in this cohort
    s = sub[['y'] + xs].dropna()
    xs = [xs[0]] + [x for x in xs[1:] if s[x].std() > 0]  # drop covariates constant in this cohort
    if len(s) < 30 or s['y'].nunique() < 2 or s[xs[0]].std() == 0:
        return None
    try:
        r = sm.Logit(s['y'], sm.add_constant(s[xs])).fit(disp=0)
    except Exception as ex:
        print('SKIP', xs[0], len(s), type(ex).__name__)
        return None
    return r, len(s)


rows = []
for f in hf + ['h1_per100_epi']:
    for nm, sub in [('all', d), ('disc', d[d.split == 0]), ('val', d[d.split == 1])]:
        for adj in [False, True]:
            o = logit(sub, [f] + (cov if adj else []))
            if o:
                r, n = o
                rows.append(dict(feature=f, cohort=nm, adjusted=adj, n=n, OR=float(np.exp(r.params[f])),
                                 lo=float(np.exp(r.conf_int().loc[f, 0])), hi=float(np.exp(r.conf_int().loc[f, 1])), p=float(r.pvalues[f])))
R = pd.DataFrame(rows)
R.to_csv(f'{W}/holes_assoc.csv', index=False)
pd.set_option('display.width', 200); pd.set_option('display.max_rows', 200)
A = R[R.adjusted].pivot_table(index='feature', columns='cohort', values=['OR', 'p'])
print((A.sort_values(('p', 'all')) if ('p', 'all') in A else A).round(4).to_string() if len(R) else 'NO MODELS FIT')
# joint models: which kind of ring carries the association?
for pair in (['holes_lym_p100', 'holes_nolym_p100'], ['holes_small_lym_p100', 'holes_large_lym_p100'], ['holes_single_lym_p100', 'holes_single_con_p100']):
    for nm, sub in [('all', d), ('disc', d[d.split == 0]), ('val', d[d.split == 1])]:
        o = logit(sub, pair + cov)
        if o:
            r, n = o
            print('JOINT', nm, n, {k: (round(float(np.exp(r.params[k])), 2), float('%.2g' % r.pvalues[k])) for k in pair})
