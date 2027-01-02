"""Space-map CODEX stacks: index the remote tar, inspect TIFF layout, fetch selected channels only.
python codex_remote.py index OUT.json | look INDEX.json | size INDEX.json ch,ch | get INDEX.json ch,ch OUTDIR"""
import sys,os,json,tarfile,io,re,time,numpy as np; import remote_tar as R
U='https://g-fe647.7c4a7.36fe.data.globus.org/archive_spacemap.tar'
class Sub(io.RawIOBase):
    def __init__(s,o,n): s.f=R.R(U); s.o=o; s.n=n; s.p=0
    def seekable(s): return True
    def readable(s): return True
    def tell(s): return s.p
    def seek(s,o,w=0): s.p=o if w==0 else s.p+o if w==1 else s.n+o; return s.p
    def read(s,k=-1):
        k=min(k if k>=0 else s.n-s.p,s.n-s.p); s.f.seek(s.o+s.p); b=s.f.read(k); s.p+=len(b); return b
    def readinto(s,b): d=s.read(len(b)); b[:len(d)]=d; return len(d)
def tif(m): import tifffile; return tifffile.TiffFile(Sub(m['offset'],m['size']))
if __name__=='__main__':
    c=sys.argv[1]
    if c=='index':
        o={}
        for m in tarfile.open(fileobj=R.R(U),mode='r:'):
            if m.name.startswith('CODEX-Input') and m.name.endswith('.tif'): o[os.path.basename(m.name)[:-4]]=dict(offset=m.offset_data,size=m.size)
            if len(o)==32: break
        json.dump(o,open(sys.argv[2],'w')); print(len(o),sum(v['size'] for v in o.values())/1e9,'GB')
    if c=='look':
        I=json.load(open(sys.argv[2]))
        for k in list(I)[:2]:
            t=tif(I[k]); p=t.pages[0]; print(k,'bigtiff',t.is_bigtiff,'pages',len(t.pages),'shape',p.shape,p.dtype,'compression',p.compression.name,'tiled',p.is_tiled,'segments',len(p.dataoffsets),'planar',p.planarconfig.name,'series',[(s.shape,s.axes,len(s.levels)) for s in t.series]); print('   tags',{x.name:str(x.value)[:60] for x in p.tags.values() if x.name not in('ImageDescription','StripOffsets','StripByteCounts','TileOffsets','TileByteCounts')}); d=p.description or ''; print('   description',len(d),d[:1500]); print('   channels',re.findall(r'<Channel [^>]*Name="([^"]+)"',d) or re.findall(r'Name="([^"]+)"',d)[:80]); print('   page descriptions',[(q.description or '')[:60] for q in t.pages[1:4]])
