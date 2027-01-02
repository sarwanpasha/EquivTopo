"""List a remote tar over HTTP range requests without downloading it: python remote_tar.py URL seconds"""
import sys,time,tarfile,io,urllib.request
class R(io.RawIOBase):
    def __init__(s,u): s.u=u; s.p=0; r=s.get(0,0); q=r.headers['Content-Range'].split('/')[-1]; s.n=int(q) if q.isdigit() else 10**13   # some servers hide the size; s.c=(0,b'')
    def get(s,a,b): return urllib.request.urlopen(urllib.request.Request(s.u,headers={'Range':f'bytes={a}-{b}'}),timeout=30)
    def seekable(s): return True
    def readable(s): return True
    def tell(s): return s.p
    def seek(s,o,w=0): s.p=o if w==0 else s.p+o if w==1 else s.n+o; return s.p
    def read(s,k=-1):
        k=min(k if k>=0 else s.n-s.p,s.n-s.p); a,d=s.c
        if not(a<=s.p and s.p+k<=a+len(d)): a=s.p; d=s.get(a,min(a+max(k,16384),s.n)-1).read(); s.c=(a,d)
        o=d[s.p-a:s.p-a+k]; s.p+=k; return o
if __name__=='__main__':
    f=R(sys.argv[1]); print('total GB',f.n/1e9); t=time.time(); n=0
    for m in tarfile.open(fileobj=f,mode='r:'):
        n+=1; print(f'{m.size/1e6:10.1f} MB {m.name}',flush=True)
        if time.time()-t>float(sys.argv[2]): print('STOPPED'); break
    print('members',n)
