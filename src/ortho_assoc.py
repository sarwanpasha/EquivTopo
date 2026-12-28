"""Orthogonal molecular validation: ring features (from H&E nuclei) vs RNA-based immune signatures
(Thorsson et al. 68 immune signatures, PanCanAtlas / Xena).  Spearman and partial Spearman
(controlling lymphocyte fraction and lymphocyte-epithelium proximity).  usage: ortho_assoc.py <ds> [...]"""
import sys, re, numpy as np, pandas as pd
from scipy.stats import spearmanr, rankdata
import statsmodels.api as sm
W = '/path/to/EquivTopo_work'
S = pd.read_csv(f'{W}/pancan/TCGA_pancancer_10852whitelistsamples_68ImmuneSigs.xena.gz', sep='\t', index_col=0)
if not str(S.columns[0]).startswith('TCGA'):
    S = S.T
S = S.loc[:, [c for c in S.columns if str(c)[13:15] == '01']]          # primary tumours
S.columns = [c[:12] for c in S.columns]; S = S.loc[:, ~S.columns.duplicated()].T
PRIMARY = [c for c in S.columns if re.search(r'^CD8_PCA|^IFNG_score|^IFN_21978456|CD8_CD68', c)]
SEC = [c for c in S.columns if re.search(r'LYMPHS_PCA|Cytolytic|^TcClassII|^CD103pos|^Bcell_21050467|TGFB_PCA|CSF1_response|^Module11_Prolif', c, re.I)]
print('signatures', S.shape, 'primary', PRIMARY, 'secondary', SEC)


def pspear(x, y, Z):
    rx, ry = rankdata(x), rankdata(y); Zr = sm.add_constant(np.column_stack([rankdata(z) for z in Z.T]))
    ex = rx - Zr @ np.linalg.lstsq(Zr, rx, rcond=None)[0]; ey = ry - Zr @ np.linalg.lstsq(Zr, ry, rcond=None)[0]
    r = np.corrcoef(ex, ey)[0, 1]; n = len(x); k = Z.shape[1]
    t = r * np.sqrt((n - 2 - k) / max(1e-12, 1 - r * r))
    from scipy.stats import t as tdist
    return r, 2 * tdist.sf(abs(t), n - 2 - k)


for DS in sys.argv[1:]:
    D = f'{W}/datasets/{DS}'
    T = pd.read_csv(f'{D}/holes_tiles.csv'); T = T[T['error'].isna()] if 'error' in T else T
    G = T.groupby('patient').sum(numeric_only=True); e = G['n_epi'].clip(lower=1)
    F = pd.read_csv(f'{D}/topofeat_patients.csv').set_index('patient')
    H = pd.DataFrame({'ring_lym': 100 * G['holes_with_lym'] / e, 'ring_single_lym': 100 * G['holes_single_lym'] / e,
                      'ring_single_con': 100 * G['holes_single_con'] / e}).join(F[['frac_lym', 'lym_within20_epi']], how='inner').join(S, how='inner').dropna(subset=['frac_lym', 'lym_within20_epi'])
    print(f'== {DS}: patients with H&E rings and RNA signatures: {len(H)}')
    for grp, sigs in (('PRIMARY', PRIMARY), ('secondary', SEC)):
        for s in sigs:
            d = H.dropna(subset=[s])
            out = []
            for f in ['ring_lym', 'ring_single_lym', 'ring_single_con', 'frac_lym']:
                r, p = spearmanr(d[f], d[s]); out.append(f'{f}: rho={r:+.3f} p={p:.2g}')
            pr, pp = pspear(d['ring_lym'].values, d[s].values, d[['frac_lym', 'lym_within20_epi']].values)
            print(f'  [{grp}] {s:28s} n={len(d)} | ' + ' | '.join(out) + f' | ring_lym partial(frac_lym,prox): rho={pr:+.3f} p={pp:.2g}')
