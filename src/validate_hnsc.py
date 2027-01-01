"""CONFIRMATORY test of prereg_validation.txt: one frozen ring feature vs overall survival on TCGA-HNSC.
usage: validate_hnsc.py <ds>   (any ds other than hnsc is a software check on an already analysed cohort)
Refuses to run if an output already exists (one look) or if the cohort is incomplete."""
import os, sys, re, numpy as np, pandas as pd
from lifelines import CoxPHFitter
from scipy.stats import norm
DS = sys.argv[1]; D = f"{os.environ['W']}/datasets/{DS}"; OUT = f'{DS}_validation_out.txt'
FEATURE = 'ring_single_lym_p100'  # selected on HANCOCK odd ids (hancock_discover.py), frozen 2026-12-31
if os.path.exists(OUT): sys.exit('output exists: one look only')
n_png = len([f for f in os.listdir(f'{D}/png05') if f.endswith('.png')]); n_npz = len([f for f in os.listdir(f'{D}/nuclei') if f.endswith('.npz')])
if DS == 'hnsc' and n_npz < 0.93 * n_png: sys.exit(f'incomplete segmentation {n_npz}/{n_png}: no outcome read')
z = lambda s: (s - s.mean()) / s.std(); L = [f'{DS}: tiles {n_png}, with nuclei {n_npz}; feature {FEATURE}']
T = pd.read_csv(f'{D}/holes_tiles.csv'); T = T[T['error'].isna()] if 'error' in T else T
G = T.groupby('patient').sum(numeric_only=True)
H = pd.DataFrame({'x': 100 * G['holes_single_lym'] / G['n_epi'].clip(lower=1), 'lym': G['n_lym'] / G['n']})
C = pd.read_csv(f'{D}/clinical_patient.tsv', sep='\t', dtype=str).set_index('patient')
def stage(s):
    m = re.search(r'STAGE\s+(IV|I{1,3})', str(s).upper()); return {'I': 1, 'II': 2, 'III': 3, 'IV': 4}[m.group(1)] if m else np.nan
C['age'] = pd.to_numeric(C.AGE, errors='coerce'); C['stage'] = C.AJCC_PATHOLOGIC_TUMOR_STAGE.map(stage)
C['stage_missing'] = C.stage.isna().astype(int); C['stage'] = C.stage.fillna(C.stage.median())
for k in ('OS', 'DSS'):
    C[f'{k}_t'] = pd.to_numeric(C[f'{k}_MONTHS'], errors='coerce'); C[f'{k}_e'] = pd.to_numeric(C[f'{k}_STATUS'].str[0], errors='coerce')
X = H.join(C, how='inner'); L.append(f'patients with features and clinical row {len(X)}')
def fit(ep, cov, lab, strata=None):
    d = X[[f'{ep}_t', f'{ep}_e', 'x'] + cov + ([strata] if strata else [])].dropna(); d = d[d[f'{ep}_t'] > 0].copy()
    for c in ['x'] + [c for c in cov if c in ('lym', 'age')]: d[c] = z(d[c])
    d = d[[c for c in d if c == strata or d[c].nunique() > 1]]
    r = CoxPHFitter().fit(d, f'{ep}_t', f'{ep}_e', strata=strata).summary; s = r.loc['x']
    L.append(f"{lab}: HR/SD {s['exp(coef)']:.3f} [{s['exp(coef) lower 95%']:.3f},{s['exp(coef) upper 95%']:.3f}] one-sided p={norm.cdf(s['z']):.4g} n={len(d)} events={int(d[f'{ep}_e'].sum())}"
             + (f" | lymphocyte fraction HR {r.loc['lym', 'exp(coef)']:.3f} p={r.loc['lym', 'p']:.3g}" if 'lym' in r.index else ''))
base = ['age', 'stage', 'stage_missing']
fit('OS', ['lym'] + base, 'PRIMARY OS, adjusted for lymphocyte fraction, age, stage')
fit('OS', base, 'secondary OS without lymphocyte fraction')
fit('DSS', ['lym'] + base, 'secondary DSS')
if DS == 'hnsc':
    X['SUBTYPE'] = X.SUBTYPE.replace('', np.nan); fit('OS', ['lym'] + base, 'secondary OS stratified by HPV', 'SUBTYPE')
open(OUT, 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
