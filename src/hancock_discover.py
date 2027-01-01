"""EXPLORATORY discovery on HANCOCK (already analysed; nothing here is a confirmatory test).
Question: which ring-derived quantity carries outcome information beyond plain lymphocyte fraction?
A fixed list of four candidates is scored in a Cox model of overall survival that always contains age, pT, pN, site AND lymphocyte
fraction. Patients are split by odd/even id: the candidate is chosen on the odd half and checked on the even half.
The chosen feature is then frozen and tested once on cohorts that have never been looked at (prereg_validation.txt)."""
import os, re, glob, numpy as np, pandas as pd
from lifelines import CoxPHFitter
from scipy.stats import norm
W = os.environ['W']; E = os.environ['EXT']; z = lambda s: (s - s.mean()) / s.std()
T = pd.read_csv(f'{W}/datasets/hancock/holes_tiles.csv'); T = T[T['error'].isna()] if 'error' in T else T
T['patient'] = pd.to_numeric(T['patient'], errors='coerce'); T = T.dropna(subset=['patient'])
G = T.groupby('patient').sum(numeric_only=True); G.index = G.index.astype(int); e = G['n_epi'].clip(lower=1)
H = pd.DataFrame({'ring_lym_p100': 100 * G['holes_with_lym'] / e, 'ring_single_lym_p100': 100 * G['holes_single_lym'] / e,
                  'enc_lym_share': G['fill_lym'] / G['n_lym'].clip(lower=1), 'ring_lym_share': G['holes_with_lym'] / G['n_holes'].clip(lower=1),
                  'frac_lym': G['n_lym'] / G['n']})
CAND = ['ring_lym_p100', 'ring_single_lym_p100', 'enc_lym_share', 'ring_lym_share']
C = pd.read_json(glob.glob(E + '/hancock/StructuredData/**/clinical_data.json', recursive=True)[0]); P = pd.read_json(glob.glob(E + '/hancock/StructuredData/**/pathological_data.json', recursive=True)[0])
for d in (C, P): d['patient_id'] = pd.to_numeric(d['patient_id'], errors='coerce'); d.dropna(subset=['patient_id'], inplace=True); d['patient_id'] = d['patient_id'].astype(int)
X = H.join(C.set_index('patient_id').join(P.set_index('patient_id'), how='left'), how='inner')
X['e'] = X.survival_status.astype(str).str.lower().str.contains('dece|dead').astype(int); X['t'] = pd.to_numeric(X.days_to_last_information, errors='coerce')
num = lambda s: pd.to_numeric(s.astype(str).str.extract(r'(\d)')[0], errors='coerce')
X['age'] = z(pd.to_numeric(X.age_at_initial_diagnosis, errors='coerce')); X['pT'] = num(X.pT_stage); X['pN'] = num(X.pN_stage); cov = ['age', 'pT', 'pN']
for s in ('Larynx', 'Oral_Cavity', 'Hypopharynx'): X['site_' + s] = (X.primary_tumor_site == s).astype(int); cov.append('site_' + s)
X = X[X.t > 0]; print('patients', len(X), 'deaths', int(X.e.sum())); print('Spearman of candidates with lymphocyte fraction:', {c: round(float(X[c].corr(X.frac_lym, method='spearman')), 2) for c in CAND})


def fit(S, f):
    d = pd.DataFrame({'t': S.t, 'e': S.e, 'x': z(S[f]), 'lym': z(S.frac_lym)}); d[cov] = S[cov]; d = d.dropna()
    m = CoxPHFitter(penalizer=1e-4).fit(d, 't', 'e').summary
    return m.loc['x', 'exp(coef)'], m.loc['x', 'exp(coef) lower 95%'], m.loc['x', 'exp(coef) upper 95%'], norm.cdf(m.loc['x', 'z']), m.loc['lym', 'exp(coef)'], len(d), int(d.e.sum())


best = None
for nm, S in (('odd ids (selection)', X[X.index % 2 == 1]), ('even ids (internal check)', X[X.index % 2 == 0]), ('all', X)):
    print(nm)
    for f in CAND:
        hr, lo, hi, p, hl, n, ev = fit(S, f); print(f'  {f:22s} HR/SD {hr:.2f} [{lo:.2f},{hi:.2f}] one-sided p={p:.3g} | lymphocyte fraction HR {hl:.2f} | n={n} events={ev}')
        if nm.startswith('odd') and (best is None or p < best[1]): best = (f, p)
    if nm.startswith('odd'): print('  SELECTED on the odd half:', best[0])
open(f'{W}/datasets/hancock/selected_feature.txt', 'w').write(best[0] + '\n')
