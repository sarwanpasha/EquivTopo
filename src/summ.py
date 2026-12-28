import json,glob,collections
R=collections.defaultdict(list)
for f in glob.glob('/path/to/EquivTopo_work/results/b*.json'):
  j=json.load(open(f)); n=f.split('/')[-1].split('_s')[0]; R[n].append(j.get('test',{}).get('macro_f1',-1))
for k in sorted(R): print(f'{k:24s} n={len(R[k])} {sum(R[k])/len(R[k]):.3f}')
