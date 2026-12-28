import json,glob,numpy as np
from scipy.stats import ttest_rel
W='/path/to/EquivTopo_work/results_patient/'
V=['ltopo','ltopo_type','ltopo_geo','cap','geo','topo','equiv']
for ds in ['tcga_msi','tcga_imm']:
  R={v:{} for v in V}
  for f in glob.glob(W+f'{ds}_*.json'):
    j=json.load(open(f)); R[j['variant']][j['seed']]=j['auroc']
  print('==',ds)
  for v in V: a=np.array(list(R[v].values())); print(f'  {v:11s} n={len(a)} AUROC {np.nanmean(a):.3f}+-{np.nanstd(a):.3f}')
  for L in ['ltopo','ltopo_type']:
    out=[];P=[]
    for c in ['cap','geo','topo','ltopo_geo']:
      S=sorted(set(R[L])&set(R[c])); a=np.array([R[L][s] for s in S]); b=np.array([R[c][s] for s in S]); p=ttest_rel(a,b).pvalue; P.append(p); out.append((c,a.mean()-b.mean(),p,int((a>b).sum()),len(S)))
    o=np.argsort(P); H=np.zeros(4); r=0
    for k,i in enumerate(o): r=max(r,min(1,(4-k)*P[i])); H[i]=r
    print('  ',L,' | '.join(f'{c}:{d:+.3f} p={p:.3f}{"*" if H[k]<0.05 else ""} w={w}/{n}' for k,(c,d,p,w,n) in enumerate(out)))
