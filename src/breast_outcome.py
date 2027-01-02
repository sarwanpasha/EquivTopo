"""One-look breast outcome test (prereg_breast_outcome.txt). usage: breast_outcome.py <SingleCells.csv> <clinical.csv or 'fetch:<path>'> [repeats]"""
import sys, os, json, urllib.request as U, numpy as np, pandas as pd; from multiprocessing import Pool; from scipy.stats import t as tdist; from sklearn.model_selection import StratifiedKFold
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from enclosure import features
SETS = {'composition': ['comp'], 'composition+contact': ['comp', 'ZC'], 'composition+contact+enclosure': ['comp', 'ZC', 'ZE'], 'clinical': ['clin'],
        'clinical+composition+contact': ['clin', 'comp', 'ZC'], 'clinical+composition+contact+enclosure': ['clin', 'comp', 'ZC', 'ZE']}


def fetch(path):
    r = U.Request('https://www.cbioportal.org/api/studies/brca_metabric/clinical-data?clinicalDataType=PATIENT&projection=SUMMARY&pageSize=10000000', headers={'Accept': 'application/json'})
    J = pd.DataFrame(json.load(U.urlopen(r, timeout=180))); J.pivot_table(index='patientId', columns='clinicalAttributeId', values='value', aggfunc='first').to_csv(path)


def cox(X, t, e, a, it=30):
    """ridge Cox (Breslow) by Newton steps with halving"""
    o = np.argsort(-t, kind='stable'); X, t, e = X[o], t[o], e[o].astype(float); n, p = X.shape; last = np.searchsorted(-t, -t, side='right') - 1; b = np.zeros(p)
    def ll(b): eta = X @ b; m = eta.max(); S = np.cumsum(np.exp(eta - m))[last]; return (e * (eta - m - np.log(S))).sum() - .5 * a * b @ b
    f = ll(b)
    for _ in range(it):
        eta = X @ b; w = np.exp(eta - eta.max()); S0 = np.cumsum(w)[last]; S1 = np.cumsum(w[:, None] * X, 0)[last]; d = e / S0
        # cumulative baseline hazard at each subject's own time: events with time <= t_i
        first = np.searchsorted(-t, -t, side='left'); A = np.cumsum(d[::-1])[::-1][first]; M = S1 / S0[:, None]; g = X.T @ e - M.T @ e - a * b
        H = (X * (w * A)[:, None]).T @ X - (M * e[:, None]).T @ M + a * np.eye(p); s = np.linalg.solve(H, g); k = 1.
        while ll(b + k * s) < f and k > 1e-4: k /= 2
        nf = ll(b + k * s); b = b + k * s
        if nf - f < 1e-6: break
        f = nf
    return b


def cindex(r, t, e):
    D = (t[:, None] < t[None]) & (e[:, None] == 1); d = r[:, None] - r[None]; return ((d > 0)[D].sum() + .5 * (d == 0)[D].sum()) / D.sum()


def block(D, n, tr):
    X = D[n].reshape(len(D['pid']), -1).astype(float); m, s = X[tr].mean(0), X[tr].std(0); k = s > 1e-9; return (X[:, k] - m[k]) / s[k] / np.sqrt(max(k.sum(), 1))


def rep(a):
    D, ep, r = a; t, e = D[ep + '_t'], D[ep + '_e']; out = []
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=r).split(t, e):
        q = {}
        for n, bl in SETS.items():
            X = np.concatenate([block(D, b, tr) for b in bl], 1); G = np.logspace(-1.5, 2.5, 7); sc = np.zeros(len(G))
            for i, v in StratifiedKFold(4, shuffle=True, random_state=r).split(tr, e[tr]):
                for j, g in enumerate(G): sc[j] += cindex(X[tr[v]] @ cox(X[tr[i]], t[tr[i]], e[tr[i]], g), t[tr[v]], e[tr[v]])
            q[n] = cindex(X[te] @ cox(X[tr], t[tr], e[tr], G[sc.argmax()]), t[te], e[te])
        out.append(q)
    return out


def img(a):
    i, pid, pos, c, K, w = a
    try: f = features(pos, c, K, w, int(os.environ.get('NPERM', 100)), seed=int(i)); f.update(pid=pid, any=f['E'][:, -1] > 0, n=len(c)); return f
    except Exception as ex: return dict(err=f'{i}: {str(ex)[:80]}')


if __name__ == '__main__':
    P = int(os.environ.get('P', 2)); R = int(sys.argv[3]) if len(sys.argv) > 3 else 20
    d = pd.read_csv(sys.argv[1], usecols=['ImageNumber', 'metabric_id', 'cellPhenotype', 'is_epithelial', 'Location_Center_X', 'Location_Center_Y']).dropna()
    d['ty'] = np.where(d.is_epithelial == 1, 'EPITHELIAL', d.cellPhenotype); T = sorted(d.ty.unique()); d['k'] = d.ty.map({x: i for i, x in enumerate(T)}); W = [T.index('EPITHELIAL'), T.index('Endothelial')]
    J = [(i, x.metabric_id.iloc[0], x[['Location_Center_X', 'Location_Center_Y']].values, x.k.values, len(T), W) for i, x in d.groupby('ImageNumber') if len(x) >= 200]; print('types', T)
    with Pool(P) as p: F = p.map(img, J, chunksize=1)
    bad = [f['err'] for f in F if 'err' in f]; F = [f for f in F if 'err' not in f]; ids = np.array([f['pid'] for f in F]); u = np.unique(ids); print('images', len(F), 'failed', len(bad), bad[:2], 'patients', len(u), 'median cells', np.median([f['n'] for f in F]), 'images with epithelial / endothelial wall', np.sum([f['any'] for f in F], 0))
    if len(F) < .95 * len(J): sys.exit('GATE_FAILED images')
    pm = lambda k: np.stack([np.mean([f[k] for f, q in zip(F, ids == x) if q], 0) for x in u]); D = dict(pid=u, comp=np.log(pm('comp') + 1e-3), ZC=pm('ZC'), ZE=pm('ZE'))
    path = sys.argv[2]
    if path.startswith('fetch:'): path = path[6:]; fetch(path)
    C = pd.read_csv(path).set_index('patientId').reindex(u); t = pd.to_numeric(C.OS_MONTHS, errors='coerce').values; os_ = C.OS_STATUS.astype(str).str.startswith('1') | C.OS_STATUS.astype(str).str.upper().str.contains('DECEASED')
    clin = np.c_[pd.to_numeric(C.AGE_AT_DIAGNOSIS, errors='coerce'), pd.to_numeric(C.NPI, errors='coerce')]; ok = (t > 0) & C.VITAL_STATUS.notna().values & C.OS_STATUS.notna().values
    clin = np.where(np.isnan(clin), np.nanmedian(clin[ok], 0), clin); D = {k: v[ok] for k, v in D.items()}; D.update(clin=clin[ok], dss_t=t[ok], os_t=t[ok], dss_e=(C.VITAL_STATUS == 'Died of Disease').values[ok].astype(int), os_e=os_.values[ok].astype(int))
    print('patients with outcome', ok.sum(), 'deaths of disease', D['dss_e'].sum(), 'all deaths', D['os_e'].sum(), 'median follow-up months', np.median(t[ok]).round(0))
    if ok.sum() < int(os.environ.get('MINPAT', 500)) or D['dss_e'].sum() < int(os.environ.get('MINEV', 100)): sys.exit('GATE_FAILED outcome counts')
    for ep, nm in (('dss', 'BREAST-CANCER-SPECIFIC SURVIVAL'), ('os', 'overall survival (secondary)')):
        with Pool(P) as p: O = [q for o in p.map(rep, [(D, ep, r) for r in range(R)], chunksize=1) for q in o]
        print(nm, 'folds', len(O)); [print(f'  {n:40s} C-index {np.mean([q[n] for q in O]):.3f} (sd over folds {np.std([q[n] for q in O]):.3f})') for n in SETS]
        for lab, a, b in (('PRIMARY' if ep == 'dss' else 'secondary', 'composition+contact+enclosure', 'composition+contact'), ('secondary', 'clinical+composition+contact+enclosure', 'clinical+composition+contact')):
            v = np.array([q[a] - q[b] for q in O]); se = np.sqrt(v.var(ddof=1) * (1 / len(v) + 1 / 4)); print(f'{lab}: {a} minus {b} = {v.mean():+.4f}, one-sided p={tdist.sf(v.mean() / se, len(v) - 1):.3g}, better in {(v > 0).mean():.0%} of folds')
    print('BREAST_OUTCOME_DONE')
