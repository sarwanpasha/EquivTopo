"""HACT-Net, 20 seeds: per seed pick the lr with the best validation macro-F1; compare to results_fm on the same seeds."""
import json, glob, collections, numpy as np
from scipy.stats import ttest_rel
W = '/path/to/EquivTopo_work'
H = collections.defaultdict(dict)
for f in glob.glob(W + '/results/*_graph_hact_s*.json'):
    j = json.load(open(f)); d = f.split('/')[-1].split('_graph_')[0]
    if d not in ('bach', 'bach2', 'bracs', 'bracs2'):
        continue
    s = int(f.split('_s')[-1].split('_')[0]); v = j['val']['macro_f1']
    if s not in H[d] or v > H[d][s][0]:
        H[d][s] = (v, j['test']['macro_f1'])
F = collections.defaultdict(dict)
for f in glob.glob(W + '/results_fm/*.json'):
    j = json.load(open(f))
    if j.get('split', 'random') == 'random' and j['dataset'] in H:
        F[(j['dataset'], j['variant'])][j['seed']] = j['test']['macro_f1']
for d in sorted(H):
    h = {s: t for s, (_, t) in H[d].items()}
    a = np.array(list(h.values()))
    print(f'== {d}: HACT n={len(a)} {a.mean():.4f} +- {a.std():.4f}')
    for v in ['fm_ltopoctx', 'fm_ltopo', 'fm_cap', 'fm_abmil']:
        S = sorted(set(h) & set(F[(d, v)]))
        if len(S) > 2:
            x = np.array([F[(d, v)][s] for s in S]); y = np.array([h[s] for s in S])
            print(f'   {v:12s} vs HACT: {x.mean():.4f} vs {y.mean():.4f}  d={x.mean()-y.mean():+.4f} p={ttest_rel(x, y).pvalue:.2g} wins {(x>y).sum()}/{len(S)}')
