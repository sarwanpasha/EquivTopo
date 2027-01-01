"""Write the splits of mx_eval.py repeat r in HiGINE's format and per-repeat settings. usage: higine_folds.py <features.npz> <r>   (run in HiGINE/)"""
import sys, os, re, numpy as np, pandas as pd; from sklearn.model_selection import StratifiedKFold
D = np.load(sys.argv[1], allow_pickle=True); r = int(sys.argv[2]); y, pid = D['y'], D['pid']; F = [pid[te] for _, te in StratifiedKFold(5, shuffle=True, random_state=r).split(y, y)]
C = pd.read_csv('data/imc/clinical_data.csv').set_index('ID').label; assert (C.loc[pid].values == 1 - y).all()
d = f'rep/{r}'; os.makedirs(d + '/folds', exist_ok=True)
for k in range(5):
    for n, ids in (('test', F[k]), ('val', F[(k + 1) % 5]), ('train', np.concatenate([F[(k + j) % 5] for j in (2, 3, 4)]))): pd.DataFrame({'ID': np.sort(ids)}).to_csv(f'{d}/folds/split_{k}_{n}.csv', index=False)
for s in ('train_subgraphs', 'train_coregraphs', 'aggregation_patient'):
    t = open(f'settings/imc/{s}.yaml').read().replace('./data/imc/folds', f'./{d}/folds').replace('./results/train_subgraphs', f'./{d}/out'); open(f'{d}/{s}.yaml', 'w').write(t)
