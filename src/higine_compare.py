"""PRIMARY comparison of prereg_higine.txt. usage: higine_compare.py <features.npz> <HiGINE dir> [repeats]"""
import sys, os, numpy as np, pandas as pd; from multiprocessing import Pool; from scipy.stats import t as tdist; from sklearn.metrics import roc_auc_score; from sklearn.model_selection import StratifiedKFold
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from mx_eval import one, SETS
if __name__ == '__main__':
    D = dict(np.load(sys.argv[1], allow_pickle=True)); H = sys.argv[2]; R = int(sys.argv[3]) if len(sys.argv) > 3 else 10; y, pid = D['y'], D['pid']; G = []; SKIP = [1015, 1020]; D['skip'] = np.array(SKIP)   # too few cells for HiGINE's graphs (addendum 1)
    for r in range(R):
        for k, (_, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=r).split(y, y)):
            d = pd.read_csv(f'{H}/rep/{r}/out/train_coregraphs/predictions_hbest_test_split_{k}.csv'); e = np.exp(d[['preds_0', 'preds_1']].values); d['p'] = e[:, 0] / e.sum(1)   # HiGINE class 0 = died within 36 months
            s = d.groupby(d.pid // 10).p.mean(); te = te[~np.isin(pid[te], SKIP)]; assert set(s.index) == set(pid[te]), (r, k); G.append(roc_auc_score(y[te], s.loc[pid[te]].values))
    with Pool(int(os.environ.get('P', 2))) as p: O = [q for o in p.map(one, [(D, r) for r in range(R)]) for q in o]
    G = np.array(G); print('folds', len(G)); print(f'  {"HiGINE (with stage)":32s} AUROC {G.mean():.3f} (sd over folds {G.std():.3f})')
    for n in SETS: v = np.array([q[n] for q in O]); print(f'  {n:32s} AUROC {v.mean():.3f} (sd over folds {v.std():.3f})')
    for lab, n in (('PRIMARY', 'FULL'), ('control', 'stage+composition+contact'), ('control', 'stage+composition')):
        d = np.array([q[n] for q in O]) - G; se = np.sqrt(d.var(ddof=1) * (1 / len(d) + 1 / 4)); print(f'{lab}: {n} minus HiGINE = {d.mean():+.4f}, one-sided p={tdist.sf(d.mean() / se, len(d) - 1):.3g}, better in {(d > 0).mean():.0%} of folds')
