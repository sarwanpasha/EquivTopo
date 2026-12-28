# extend group-aware splits to seeds 0..NS-1; seeds 0..6 are regenerated identically (RandomState(s)) and checked
import json, sys, numpy as np, torch
W='/path/to/EquivTopo_work'
NS=int(sys.argv[1])
for ds in sys.argv[2:]:
    g=torch.load(f'{W}/cache/{ds}.pt', weights_only=False)['graphs']
    groups=np.array([x['group'] for x in g]); ug=np.unique(groups)
    old=json.load(open(f'{W}/splits/{ds}.json')); out={}
    for s in range(NS):
        rng=np.random.RandomState(s); order=rng.permutation(ug); sizes={u:(groups==u).sum() for u in ug}
        tot=len(groups); acc=0; assign={}
        for u in order:
            f=acc/tot; assign[u]='test' if f<0.2 else ('val' if f<0.3 else 'train'); acc+=sizes[u]
        out[str(s)]={k:[int(i) for i in range(len(groups)) if assign[groups[i]]==k] for k in ('train','val','test')}
        if str(s) in old: assert out[str(s)]==old[str(s)], (ds,s)
    json.dump(out, open(f'{W}/splits/{ds}.json','w')); print(ds, len(out), 'seeds ok')
