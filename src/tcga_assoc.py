# Pre-specified association analysis of interpretable cell-type topology features in TCGA COAD/READ.
# Plan (fixed before looking at outcomes):
#  1. Features: per-patient means of frac_*, h0_*, h1_*, h1_per100_* (epi, lym, pla, con), lym_within20_epi,
#     lym_epi_meandist, density. Each standardised (z-score) across patients.
#  2. Discovery / validation split by tissue source site (TSS = barcode field 2): sites sorted by patient count and
#     assigned alternately, so no site contributes to both halves.
#  3. Outcomes: (a) MSI-H vs MSS, immune C2 vs C1, molecular subtype MSI vs CIN (Mann-Whitney U, BH-FDR);
#     (b) overall survival and disease-specific survival (univariable Cox, HR per SD; BH-FDR in discovery).
#  4. A feature is reported as a finding only if FDR < 0.05 in discovery AND p < 0.05 with the same sign in validation,
#     AND it remains significant (p < 0.05) in a multivariable Cox / logistic model adjusted for age, stage, MSI and
#     the corresponding cell-type fraction (topology beyond abundance) in the pooled cohort.
import numpy as np, pandas as pd, sys
from scipy.stats import mannwhitneyu
from statsmodels.stats.multitest import multipletests
from lifelines import CoxPHFitter

W = '/path/to/EquivTopo_work/datasets/tcga'
F = pd.read_csv(f'{W}/topofeat_patients.csv').set_index('patient')
C = pd.read_csv(f'{W}/clinical_patient.tsv', sep='\t').set_index('patient')
L = pd.read_csv(f'{W}/labels.tsv', sep='\t').set_index('patient')
df = F.join(C, how='inner').join(L[['msi', 'immune']], how='left')
df['msi'] = df['msi'].replace(-1, np.nan)
feats = [c for c in F.columns if c.startswith(('frac_', 'h0_', 'h1_', 'lym_')) or c == 'density']
Z = df[feats].astype(float); Z = (Z - Z.mean()) / Z.std()
df[feats] = Z

def stage(s):
    s = str(s).upper().replace('STAGE ', '')
    return 4 if s.startswith('IV') else 3 if s.startswith('III') else 2 if s.startswith('II') else 1 if s.startswith('I') else np.nan
df['stage'] = df['AJCC_PATHOLOGIC_TUMOR_STAGE'].map(stage)
df['age'] = pd.to_numeric(df['AGE'], errors='coerce')
for ep in ['OS', 'DSS', 'PFS']:
    df[f'{ep}_t'] = pd.to_numeric(df[f'{ep}_MONTHS'], errors='coerce')
    df[f'{ep}_e'] = df[f'{ep}_STATUS'].astype(str).str.startswith('1').astype(float)
df['tss'] = [p.split('-')[1] for p in df.index]
sites = df['tss'].value_counts()
half = {s: i % 2 for i, s in enumerate(sites.index)}
df['split'] = df['tss'].map(half)
print('patients', len(df), 'discovery', int((df.split == 0).sum()), 'validation', int((df.split == 1).sum()))

out = []
def mw(sub, col, pos, neg):
    a, b = sub[sub[col] == pos], sub[sub[col] == neg]
    R = []
    for f in feats:
        x, y = a[f].dropna(), b[f].dropna()
        if len(x) > 5 and len(y) > 5:
            R.append((f, x.mean() - y.mean(), mannwhitneyu(x, y).pvalue))
    return R

tasks = {'MSI-H vs MSS': ('msi', 1, 0), 'C2 vs C1': ('immune', 'C2', 'C1'),
         'MSI vs CIN subtype': ('SUBTYPE2', 'MSI', 'CIN')}
df['SUBTYPE2'] = df['SUBTYPE'].astype(str).str.split('_').str[-1]
for name, (col, pos, neg) in tasks.items():
    d0 = mw(df[df.split == 0], col, pos, neg); d1 = {f: (dd, p) for f, dd, p in mw(df[df.split == 1], col, pos, neg)}
    q = multipletests([p for _, _, p in d0], method='fdr_bh')[1]
    for (f, dd, p), qq in zip(d0, q):
        v = d1.get(f, (np.nan, np.nan))
        out.append(dict(test=name, feature=f, disc_diff=dd, disc_p=p, disc_q=qq, val_diff=v[0], val_p=v[1],
                        replicated=bool(qq < 0.05 and v[1] < 0.05 and np.sign(v[0]) == np.sign(dd))))

for ep in ['OS', 'DSS']:
    for s in (0, 1):
        sub = df[(df.split == s) & df[f'{ep}_t'].notna() & (df[f'{ep}_t'] > 0)]
        for f in feats:
            d = sub[[f, f'{ep}_t', f'{ep}_e']].dropna()
            try:
                m = CoxPHFitter().fit(d, f'{ep}_t', f'{ep}_e')
                hr, p = float(np.exp(m.params_[f])), float(m.summary.loc[f, 'p'])
            except Exception:
                hr, p = np.nan, np.nan
            out.append(dict(test=f'{ep} cox split{s}', feature=f, disc_diff=hr, disc_p=p))
R = pd.DataFrame(out)
# BH within discovery Cox, then replication
for ep in ['OS', 'DSS']:
    d0 = R[R.test == f'{ep} cox split0'].copy(); d1 = R[R.test == f'{ep} cox split1'].set_index('feature')
    d0['disc_q'] = multipletests(d0.disc_p.fillna(1), method='fdr_bh')[1]
    d0['val_diff'] = d0.feature.map(d1.disc_diff); d0['val_p'] = d0.feature.map(d1.disc_p)
    d0['replicated'] = (d0.disc_q < 0.05) & (d0.val_p < 0.05) & (np.sign(np.log(d0.disc_diff)) == np.sign(np.log(d0.val_diff)))
    d0['test'] = f'{ep} cox'
    R = pd.concat([R[~R.test.str.startswith(f'{ep} cox')], d0])
R.to_csv(f'{W}/assoc_results.csv', index=False)
pd.set_option('display.width', 250)
for t in R.test.unique():
    s = R[R.test == t].sort_values('disc_p').head(8)
    print('==', t); print(s[['feature', 'disc_diff', 'disc_p', 'disc_q', 'val_diff', 'val_p', 'replicated']].round(4).to_string(index=False))

# adjusted models for replicated features
rep = R[R.replicated == True]
print('\nreplicated:', rep[['test', 'feature']].values.tolist())
for _, r in rep.iterrows():
    f = r.feature; typ = f.split('_')[-1]; frac = f'frac_{typ}' if f'frac_{typ}' in feats and not f.startswith('frac_') else None
    if 'cox' in r.test:
        ep = r.test.split()[0]
        cols = [f, 'age', 'stage', 'msi'] + ([frac] if frac else [])
        d = df[cols + [f'{ep}_t', f'{ep}_e']].dropna(); d = d[d[f'{ep}_t'] > 0]
        m = CoxPHFitter().fit(d, f'{ep}_t', f'{ep}_e')
        print(f'ADJ {ep} {f}: HR/SD={np.exp(m.params_[f]):.3f} p={m.summary.loc[f, "p"]:.4g} n={len(d)} (adj: {cols[1:]})')
    else:
        import statsmodels.api as sm
        col, pos, neg = tasks[r.test]
        d = df[df[col].isin([pos, neg])].copy(); d['y'] = (d[col] == pos).astype(int)
        cols = [f, 'age', 'stage'] + ([frac] if frac else [])
        d = d[cols + ['y']].dropna()
        m = sm.Logit(d['y'], sm.add_constant(d[cols])).fit(disp=0)
        print(f'ADJ {r.test} {f}: OR/SD={np.exp(m.params[f]):.3f} p={m.pvalues[f]:.4g} n={len(d)} (adj: {cols[1:]})')
