import json, glob, collections, numpy as np
W = '/path/to/EquivTopo_work'
R = collections.defaultdict(dict); BV = collections.defaultdict(dict)
for f in glob.glob(W + '/results_fm/bracs_graph_*_official.json'):
    j = json.load(open(f)); k = j['variant']; v = j['val']['macro_f1']
    if j['seed'] not in BV[k] or v > BV[k][j['seed']]:
        BV[k][j['seed']] = v; R[k][j['seed']] = (j['test']['bal_acc'], j['test']['weighted_f1'], j['test']['acc'])
for k in sorted(R):
    a = np.array(list(R[k].values()))
    print(f'{k:14s} n={len(a)} bal_acc {a[:,0].mean():.4f}+-{a[:,0].std():.4f} (max {a[:,0].max():.4f})  wF1 {a[:,1].mean():.4f}  acc {a[:,2].mean():.4f}')
