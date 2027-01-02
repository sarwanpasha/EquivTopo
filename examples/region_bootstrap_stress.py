src=open('examples/region_bootstrap.py').read().split("if __name__=='__main__'")[0]; exec(src)
def scen(a):
    i,kind,B=a; r=np.random.default_rng(i); n=1500; S=600; pos=r.uniform(0,S,(n,2)); cx=complex_(pos); e=cx[1]
    A=coo_matrix((np.ones(2*len(e)),(np.r_[e[:,0],e[:,1]],np.r_[e[:,1],e[:,0]])),shape=(n,n)).tocsr(); AA=(A@A).tocsr(); g=(cx,A,AA,np.maximum(np.asarray(AA.sum(1)).ravel(),1))
    cen=np.array([[x,y] for x in (100,300,500) for y in (100,300,500)])+r.uniform(-25,25,(9,2)); d=np.sqrt(((pos[:,None]-cen[None])**2).sum(2)).min(1); hi,lo=np.array([.1,.8,.1]),np.array([.7,.1,.2])
    if kind=='gradient': w=1/(1+np.exp((d-75)/20)); P=w[:,None]*hi+(1-w)[:,None]*lo
    elif kind=='three regions': P=np.where((d<75)[:,None],hi,np.where((pos[:,0]>S/2)[:,None],np.array([.35,.05,.6]),lo))
    elif kind=='no regions': P=np.tile([.4,.45,.15],(n,1))
    else: P=np.where((d<75)[:,None],hi,lo)
    c=(r.random(n)[:,None]>np.cumsum(P,1)).sum(1).clip(0,2)
    if kind=='clustered within':   # same-type attraction inside both regions
        Co=np.zeros((n,3))
        for s in range(25):
            o=r.permutation(n)
            for h in np.array_split(o,6):
                N=np.stack([A[h]@(c==k).astype(float) for k in range(3)],1); q=np.log(P[h])+.35*N; q=np.exp(q-q.max(1,keepdims=True)); q/=q.sum(1,keepdims=True); c[h]=(r.random(len(h))[:,None]>np.cumsum(q,1)).sum(1).clip(0,2)
    t,R,Q=stat(c,g,r); b=np.array([stat(draw(R,Q,r),g,r)[0] for _ in range(B)]); u=count(c,cx); sh=np.array([count(r.permutation(c),cx) for _ in range(B)])
    return (1+(b>=t).sum())/(B+1),(t-b.mean())/(b.std()+1e-9),(1+(sh>=u).sum())/(B+1),(u-sh.mean())/(sh.std()+1e-9)
if __name__=='__main__':
    for k in ('no regions','gradient','three regions','clustered within'):
        with Pool(2) as p: F=np.array(p.map(scen,[(i,k,19) for i in range(50)]))
        print(f'{k:17s} no walls built | bootstrap: reject',(F[:,0]<=.05).mean().round(2),'z',F[:,1].mean().round(2),'t',(F[:,1].mean()/(F[:,1].std()/50**.5)).round(1),'| shuffle: reject',(F[:,2]<=.05).mean().round(2),'z',F[:,3].mean().round(2),flush=True)
