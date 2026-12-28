"""prereg_external.txt (2): SurGen SR386, lymphocyte-containing epithelial rings vs 5-year survival and MMR status."""
import glob, re, numpy as np, pandas as pd, statsmodels.api as sm
from scipy.stats import mannwhitneyu
W = '/path/to/EquivTopo_work'; D = f'{W}/datasets/surgen'; C = '/path/to/scratch/equivTopo_ext/surgen/repo'
T = pd.read_csv(f'{D}/holes_tiles.csv'); T = T[T['error'].isna()] if 'error' in T else T
G = T.groupby('patient').sum(numeric_only=True); e = G['n_epi'].clip(lower=1)
H = pd.DataFrame({'ring_lym_p100': 100 * G['holes_with_lym'] / e, 'ring_single_lym_p100': 100 * G['holes_single_lym'] / e,
                  'ring_p100': 100 * G['n_holes'] / e, 'frac_lym': G['n_lym'] / G['n'], 'frac_epi': G['n_epi'] / G['n']})
H['tiles'] = T.groupby('patient').size()


def lab(tag):
    L = pd.concat([pd.read_csv(f).assign(split=f.split('_')[-1][:-4]) for f in sorted(glob.glob(f'{C}/reproducibility/dataset_csv/SR386_{tag}_*.csv'))])
    L['patient'] = ['T%d' % int(re.search(r'_T(\d+)', c).group(1)) for c in L['case_id']]
    return L.drop_duplicates('patient').set_index('patient')


S = lab('5y_sur'); M = lab('msi')
print('README lines on the labels:'); import subprocess
print(subprocess.run(f"grep -rih -E '5.?y|surviv|label' {C}/README.md {C}/reproducibility/*.md 2>/dev/null | head -n 25", shell=True, capture_output=True, text=True).stdout)
print('survival label counts', S['label'].value_counts().to_dict(), '| msi label counts', M['label'].value_counts().to_dict())
d = H.join(S['label'].rename('sur'), how='inner').join(M['label'].rename('msi'), how='left')
print('patients with rings', len(H), 'with survival label', len(d), 'with msi', int(d['msi'].notna().sum()), 'median tiles', d['tiles'].median())
Z = d.copy(); ft = ['ring_lym_p100', 'ring_single_lym_p100', 'ring_p100', 'frac_lym']
Z[ft] = (Z[ft] - Z[ft].mean()) / Z[ft].std()
for f in ft:
    for adj in ([], ['msi'], ['msi', 'frac_lym']):
        if f in adj:
            continue
        s = Z[['sur', f] + adj].dropna()
        try:
            r = sm.Logit(s['sur'], sm.add_constant(s[[f] + adj])).fit(disp=0); ci = np.exp(r.conf_int().loc[f])
            print(f"sur ~ {f:22s} adj={'+'.join(adj) or 'none':14s} n={len(s)} OR/SD={np.exp(r.params[f]):.3f} [{ci[0]:.2f},{ci[1]:.2f}] p2={r.pvalues[f]:.3g}")
        except Exception as ex:
            print(f, adj, 'fail', str(ex)[:60])
    a = d.loc[d.sur == 1, f]; b = d.loc[d.sur == 0, f]
    print(f"   {f}: median label1 {a.median():.3f} (n={len(a)}) vs label0 {b.median():.3f} (n={len(b)}); MWU two-sided p={mannwhitneyu(a, b).pvalue:.3g}")
m = d.dropna(subset=['msi'])
for f in ft:
    a = m.loc[m.msi == 1, f]; b = m.loc[m.msi == 0, f]
    print(f"msi: {f}: median label1 {a.median():.3f} (n={len(a)}) vs label0 {b.median():.3f} (n={len(b)}); MWU one-sided (1>0) p={mannwhitneyu(a, b, alternative='greater').pvalue:.3g}")
d.to_csv(f'{D}/surgen_patient.csv')
