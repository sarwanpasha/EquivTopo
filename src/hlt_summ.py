"""HACT-Net +/- topology heads, all seeds: per seed pick lr by validation macro-F1; paired tests vs plain HACT and vs HACT+cap."""
import json, glob, collections, numpy as np
from scipy.stats import ttest_rel
W = '/path/to/EquivTopo_work'
R = collections.defaultdict(dict)
for f in glob.glob(W + '/results/*_graph_hact*_s*.json'):
    b = f.split('/')[-1]; d, r = b.split('_graph_'); v = r.split('_s')[0]; s = int(r.split('_s')[1].split('_')[0].split('.')[0])
    j = json.load(open(f)); val = j['val']['macro_f1']
    if s not in R[(d, v)] or val > R[(d, v)][s][0]:
        R[(d, v)][s] = (val, j['test']['macro_f1'])
for d in ['bach', 'bach2', 'bracs', 'bracs2']:
    print('==', d)
    for v in ['hact', 'hact_lt', 'hact_cap', 'hact_topo']:
        h = R[(d, v)]; a = np.array([t for _, t in h.values()]); line = f'  {v:10s} n={len(a)} {a.mean():.4f} +- {a.std():.4f}'
        for ref in ['hact', 'hact_cap']:
            if v != ref and not (v == 'hact' and ref == 'hact_cap'):
                S = sorted(set(h) & set(R[(d, ref)]))
                x = np.array([h[s][1] for s in S]); y = np.array([R[(d, ref)][s][1] for s in S])
                line += f' | vs {ref}: {x.mean()-y.mean():+.4f} p={ttest_rel(x, y).pvalue:.3g} wins {(x>y).sum()}/{len(S)}'
        print(line)
