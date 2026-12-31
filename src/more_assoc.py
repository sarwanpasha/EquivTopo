"""Pre-specified analyses of prereg_more.txt (A) CPTAC-COAD, (C) IMPRESS, (D) HANCOCK.  usage: more_assoc.py <cptac|impress|hancock>
env: W (work dir), EXT (download dir). Patient feature = lymphocyte-containing epithelial rings per 100 epithelial cells."""
import os, sys, re, glob, numpy as np, pandas as pd
from scipy.stats import mannwhitneyu, spearmanr, norm, rankdata
DS = sys.argv[1]; W = os.environ['W']; E = os.environ['EXT']; D = f'{W}/datasets/{DS}'
FE = ['ring_lym_p100', 'ring_single_lym_p100', 'ring_p100', 'frac_lym', 'frac_epi']
z = lambda s: (s - s.mean()) / s.std()


def feats(T):
    T = T[T['error'].isna()] if 'error' in T else T
    G = T.groupby('patient').sum(numeric_only=True); e = G['n_epi'].clip(lower=1)
    H = pd.DataFrame({'ring_lym_p100': 100 * G['holes_with_lym'] / e, 'ring_single_lym_p100': 100 * G['holes_single_lym'] / e,
                      'ring_p100': 100 * G['n_holes'] / e, 'frac_lym': G['n_lym'] / G['n'], 'frac_epi': G['n_epi'] / G['n']})
    H['tiles'] = T.groupby('patient').size()
    print('class fractions over all tiles:', {k: round(float(G[f'n_{k}'].sum() / G['n'].sum()), 3) for k in ['epi', 'lym', 'pla', 'neu', 'con', 'eos', 'oth'] if f'n_{k}' in G or k == 'epi'})
    return H


def mwu(H, lab, pos='1', neg='0'):
    for f in FE:
        a = H.loc[H[lab] == 1, f]; b = H.loc[H[lab] == 0, f]; u = mannwhitneyu(a, b, alternative='greater')
        print(f"  {f:22s} median {pos} {a.median():.3f} vs {neg} {b.median():.3f}; AUC {u.statistic / (len(a) * len(b)):.3f}; one-sided p={u.pvalue:.3g}")


def logit(H, lab, cov, name):
    import statsmodels.api as sm
    X = pd.DataFrame({'ring': z(H['ring_lym_p100'])})
    for c in cov: X[c] = z(H[c].astype(float)) if H[c].nunique() > 2 else H[c].astype(float)
    try:
        m = sm.Logit(H[lab].astype(float), sm.add_constant(X)).fit(disp=0); ci = m.conf_int().loc['ring']
        print(f"  logistic ({name}): OR/SD {np.exp(m.params['ring']):.2f} [{np.exp(ci[0]):.2f},{np.exp(ci[1]):.2f}] two-sided p={m.pvalues['ring']:.3g} one-sided p={1 - norm.cdf(m.tvalues['ring']):.3g}", {c: round(float(np.exp(m.params[c])), 2) for c in cov})
    except Exception as ex: print('  logistic failed', name, str(ex)[:80])


def van_elteren(H, lab, strat, f):
    """stratified Wilcoxon rank-sum, weights 1/(n_s+1), tie-corrected variance; one-sided for larger values in lab==1"""
    num = var = 0.0
    for _, S in H.groupby(strat):
        n1 = int((S[lab] == 1).sum()); n0 = int((S[lab] == 0).sum()); N = n1 + n0
        if n1 == 0 or n0 == 0: continue
        r = rankdata(S[f]); w = 1.0 / (N + 1); _, t = np.unique(S[f], return_counts=True)
        num += w * (r[(S[lab] == 1).values].sum() - n1 * (N + 1) / 2)
        var += w * w * n1 * n0 / 12.0 * ((N + 1) - (t ** 3 - t).sum() / (N * (N - 1)))
    zz = num / np.sqrt(var); return zz, 1 - norm.cdf(zz)


def cox(X, t, e, cov, name):
    from lifelines import CoxPHFitter
    for f in FE:
        d = pd.DataFrame({'t': X[t].astype(float), 'e': X[e].astype(int), 'x': z(X[f])})
        for c in cov: d[c] = X[c].astype(float)
        d = d.dropna(); d = d.loc[:, [c for c in d.columns if c in ('t', 'e') or d[c].nunique() > 1]]
        try:
            s = CoxPHFitter(penalizer=1e-4).fit(d, 't', 'e').summary.loc['x']
            print(f"  {name} {f:22s} HR/SD {s['exp(coef)']:.2f} [{s['exp(coef) lower 95%']:.2f},{s['exp(coef) upper 95%']:.2f}] two-sided p={s['p']:.3g} one-sided (HR<1) p={norm.cdf(s['z']):.3g} n={len(d)} events={int(d.e.sum())}")
        except Exception as ex: print('  cox failed', name, f, str(ex)[:80])


T = pd.read_csv(f'{D}/holes_tiles.csv')
if DS == 'impress':
    H = feats(T); f = glob.glob(E + '/impress/**/cohort_meta.xlsx', recursive=True)[0]; X = pd.read_excel(f, sheet_name=None); R = []
    for sh, v in X.items():
        arm = 'H' if 'HER2' in sh.upper() else 'T'; pc = [c for c in v.columns if str(c).startswith('pCR')][0]
        cd = [c for c in v.columns if 'CD8-intratumoral' in str(c)][0]
        for i, p, c in zip(v['Unique ID'], v[pc], v[cd]):
            if pd.notna(i) and pd.notna(p): R.append((f'{arm}{int(i):03d}', arm, int(p), pd.to_numeric(c, errors='coerce')))
    L = pd.DataFrame(R, columns=['patient', 'arm', 'pcr', 'cd8_intra']).set_index('patient'); H = H.join(L, how='inner'); H['armT'] = (H.arm == 'T').astype(int)
    print('IMPRESS (breast: outside the nucleus classifier training domain). patients with features and pCR label:', len(H), '| label rows', len(L), '| by arm', H.groupby('arm').pcr.agg(['size', 'sum']).to_dict(), 'median tiles', H.tiles.median())
    print('PRIMARY pooled, stratified by arm (van Elteren, one-sided: higher in pCR):')
    for f in FE: zz, p = van_elteren(H, 'pcr', 'arm', f); print(f'  {f:22s} z={zz:.2f} one-sided p={p:.3g}')
    logit(H, 'pcr', ['armT'], 'pCR ~ rings + arm'); logit(H, 'pcr', ['armT', 'frac_lym'], 'pCR ~ rings + arm + lymphocyte fraction')
    for a, n in (('H', 'HER2-positive'), ('T', 'triple-negative')): print(f'arm {n}: pCR vs residual disease'); mwu(H[H.arm == a], 'pcr', 'pCR', 'residual')
    print('EXPLORATORY: pathologist CD8-intratumoral from the paired IHC (HER2 arm: >=10% yes/no; TNBC arm: percent)')
    h = H[(H.arm == 'H') & H.cd8_intra.isin([0, 1])].copy(); h['c'] = h.cd8_intra.astype(int); mwu(h, 'c', 'CD8-high', 'CD8-low')
    t = H[(H.arm == 'T') & H.cd8_intra.notna()]
    for f in FE: r = spearmanr(t[f], t.cd8_intra); print(f'  TNBC {f:22s} rho={r[0]:.3f} p={r[1]:.3g} n={len(t)}')
elif DS == 'hancock':
    T['patient'] = pd.to_numeric(T['patient'], errors='coerce'); H = feats(T.dropna(subset=['patient'])); H.index = H.index.astype(int)
    C = pd.read_json(glob.glob(E + '/hancock/StructuredData/**/clinical_data.json', recursive=True)[0]); P = pd.read_json(glob.glob(E + '/hancock/StructuredData/**/pathological_data.json', recursive=True)[0])
    for d in (C, P): d['patient_id'] = pd.to_numeric(d['patient_id'], errors='coerce'); d.dropna(subset=['patient_id'], inplace=True); d['patient_id'] = d['patient_id'].astype(int)
    M = C.set_index('patient_id').join(P.set_index('patient_id'), how='left')
    print('survival_status', M.survival_status.value_counts(dropna=False).to_dict(), '| recurrence', M.recurrence.value_counts(dropna=False).to_dict(), '| sites', M.primary_tumor_site.value_counts(dropna=False).to_dict())
    X = H.join(M, how='inner'); X['os_e'] = X.survival_status.astype(str).str.lower().str.contains('dece|dead').astype(int); X['os_t'] = pd.to_numeric(X.days_to_last_information, errors='coerce')
    X['rec_e'] = (X.recurrence.astype(str).str.lower() == 'yes').astype(int); X['rec_t'] = pd.to_numeric(X.days_to_recurrence, errors='coerce').where(X.rec_e == 1, X.os_t)
    num = lambda s: pd.to_numeric(s.astype(str).str.extract(r'(\d)')[0], errors='coerce')
    X['age'] = z(pd.to_numeric(X.age_at_initial_diagnosis, errors='coerce')); X['pT'] = num(X.pT_stage); X['pN'] = num(X.pN_stage); cov = ['age', 'pT', 'pN']
    for s, n in X.primary_tumor_site.value_counts().items():
        if n >= 20 and s != X.primary_tumor_site.value_counts().index[0]: X['site_' + re.sub(r'\W', '', str(s))] = (X.primary_tumor_site == s).astype(int); cov.append('site_' + re.sub(r'\W', '', str(s)))
    X = X[X.os_t > 0]
    print('HANCOCK (head and neck squamous: outside the nucleus classifier training domain). patients with features and outcome:', len(X), 'deaths', int(X.os_e.sum()), 'recurrences', int(X.rec_e.sum()), 'median tiles', X.tiles.median(), 'covariates', cov)
    print('PRIMARY overall survival, Cox adjusted for age, pT, pN, site:'); cox(X, 'os_t', 'os_e', cov, 'OS adj')
    print('overall survival, unadjusted:'); cox(X, 'os_t', 'os_e', [], 'OS unadj')
    print('SECONDARY recurrence, adjusted:'); cox(X, 'rec_t', 'rec_e', cov, 'REC adj')
    F = pd.concat([pd.read_csv(f) for f in glob.glob(E + '/hancock/TMA_CellDensityMeasurements/**/*.csv', recursive=True)])
    print('TMA images:', sorted(set(re.sub(r'_block\d+.*', '', str(i)) for i in F['Image'].unique())))
    for mk in ('CD8', 'CD3'):
        S = F[F['Image'].astype(str).str.contains('TumorCenter') & F['Image'].astype(str).str.contains(mk + '_') & (F['Missing'].astype(str) != 'True')]
        dens = S.groupby(pd.to_numeric(S['Case ID'], errors='coerce'))['Num Positive per mm^2'].mean(); Y = H.join(dens.rename('dens'), how='inner').dropna(subset=['dens'])
        print(f'SECONDARY Spearman with tumour-centre {mk} density of the tissue microarrays (n={len(Y)}):')
        for f in FE: r = spearmanr(Y[f], Y.dens); print(f'  {f:22s} rho={r[0]:.3f} p={r[1]:.3g}')
elif DS == 'cptac':
    Mf = pd.read_csv(f'{D}/manifest.csv'); S = pd.read_csv(E + '/cptac_coad/series.csv'); desc = dict(zip(S.SeriesInstanceUID, S.SeriesDescription.astype(str)))
    Mf['desc'] = [desc.get(s.rstrip('/').split('/')[-1], '?') for s in Mf.source]; kd = {f'{p}__{k}': d for p, k, d in zip(Mf.patient, Mf.slidekey, Mf.desc)}
    T['desc'] = [kd.get('__'.join(str(t).split('__')[:2]), '?') for t in T.tile]; print('tiles by slide type', T.desc.value_counts().to_dict())
    CS = pd.read_csv(E + '/cptac_coad/cbio/clinical_sample.csv'); msi = CS.dropna(subset=['MSI_STATUS']).groupby('patientId').MSI_STATUS.first()
    R = pd.read_csv(E + '/cptac_coad/cbio/coad_cptac_2019_rna_seq_v2_mrna.csv').set_index('sampleId'); s2p = dict(zip(CS.sampleId, CS.patientId))
    R = np.log2(R.clip(lower=0) + 1) if R.max().max() > 50 else R; rna = R.apply(z).mean(axis=1); rna.index = [s2p.get(i, i) for i in rna.index]; rna = rna.groupby(level=0).mean()
    Pq = pd.read_csv(E + '/cptac_coad/cbio/coad_cptac_2019_protein_quantification.csv').set_index('sampleId'); cd8p = Pq['CD8A'] if 'CD8A' in Pq else pd.Series(dtype=float); cd8p.index = [s2p.get(i, i) for i in cd8p.index]; cd8p = cd8p.groupby(level=0).mean()
    print('RNA score genes', list(R.columns), '(IFNG is not in the released matrix)' if 'IFNG' not in R.columns else '')
    for name, sel in (('PRIMARY slides: tumour-marked and unmarked series', T.desc != 'HE normal_tissue'), ('SENSITIVITY slides: tumour-marked series only', T.desc == 'HE tumor_tissue')):
        H = feats(T[sel]); H = H.join(msi.rename('msi'), how='left').join(rna.rename('rna'), how='left').join(cd8p.rename('cd8p'), how='left')
        A = H[H.msi.isin(['MSI-H', 'MSS'])].copy(); A['y'] = (A.msi == 'MSI-H').astype(int)
        print(name, '| patients with features', len(H), '| with MSI label', len(A), 'MSI-H', int(A.y.sum()), 'MSS', int((1 - A.y).sum()), 'median tiles', H.tiles.median())
        print(' MSI-H vs MSS (one-sided: higher in MSI-H):'); mwu(A, 'y', 'MSI-H', 'MSS'); logit(A, 'y', ['frac_lym'], 'MSI-H ~ rings + lymphocyte fraction')
        for lab, col in (('RNA cytotoxic/interferon score', 'rna'), ('CD8A protein', 'cd8p')):
            Y = H.dropna(subset=[col]); print(f' Spearman with {lab} (n={len(Y)}):')
            for f in FE: r = spearmanr(Y[f], Y[col]); print(f'  {f:22s} rho={r[0]:.3f} p={r[1]:.3g}')
H.to_csv(f'{D}/{DS}_patient.csv')
