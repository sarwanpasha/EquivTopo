"""Enclosure test with an INDEPENDENT tumour outline (e.g. from a cytokeratin image), simulation only.
Null: labels exchanged only among cells in the same band of signed distance to the outline.
Outline error: a smooth random displacement with the given SD in um."""
import os,sys,numpy as np; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from region_bootstrap_k import tissue,count,ALL
from multiprocessing import Pool
EDGES=np.array([-40,-25,-15,-7.5,0,7.5,15,25,40.]); SD=(0,5,10,20)
def depth(i,kind):
    r=np.random.default_rng(i); pos=r.uniform(0,600,(1500,2)); cen=np.array([[x,y] for x in (100,300,500) for y in (100,300,500)])+r.uniform(-25,25,(9,2))
    return np.sqrt(((pos[:,None]-cen[None])**2).sum(2)).min(1)-(50 if kind=='small nests' else 75)
def wobble(pos,r,m=40):
    k=r.normal(size=(m,2)); k*=(2*np.pi/r.uniform(60,200,m)/np.linalg.norm(k,axis=1))[:,None]; return np.cos(pos@k.T+r.uniform(0,2*np.pi,m)).sum(1)*np.sqrt(2/m)
def test(c,g,s,r,B=39):
    u=count(c,g[0]); q=np.argsort(s,kind='stable'); b=[]
    for _ in range(B):
        d=c.copy(); d[q]=c[np.lexsort((r.random(len(c)),s))]; b.append(count(d,g[0]))
    b=np.array(b); return (1+(b>=u).sum())/(B+1),(u-b.mean())/(b.std()+.5)
def f(a):
    i,k=a; c,g,pos,r=tissue(i,k); d=depth(i,k); w=wobble(pos,r); o=[]
    o+=test(c,g,(d>0).astype(int),r)
    for sd in SD: o+=test(c,g,np.digitize(d+sd*w,EDGES),r)
    return o
if __name__=='__main__':
    s0,N=int(sys.argv[1]),int(sys.argv[2])
    with Pool(os.cpu_count()) as p:
        for k in ALL:
            F=np.array(p.map(f,[(s0+i,k) for i in range(N)],chunksize=4)); print(f'{k:17s} '+' | '.join(f'{nm} {(F[:,2*j]<=.05).mean():.3f} z{F[:,2*j+1].mean():+.2f} t{F[:,2*j+1].mean()/(F[:,2*j+1].std(ddof=1)/N**.5):+.1f}' for j,nm in enumerate(['in/out only']+[f'bands,err{s}' for s in SD])),flush=True)
