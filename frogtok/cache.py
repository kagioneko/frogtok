"""Resumable sparse features. JSON only; checkpoint must be trusted."""
import json, hashlib, math, os, tempfile
from collections import defaultdict, Counter
from pathlib import Path
from . import _engine, _sparse

def compute(corpus, path, *, normalization='none', max_len=8, chunk=1000, steps=None, end_policy='one'):
    if isinstance(corpus,str): raise TypeError('expected documents')
    ds=list(corpus)
    if normalization not in ('none','max','l1') or type(max_len) is not int or max_len<1 or type(chunk) is not int or chunk<1 or (steps is not None and (type(steps) is not int or steps<1)) or end_policy not in ('one','skip'): raise ValueError('invalid settings')
    for s in ds: s.encode('utf8')
    h=hashlib.sha256(json.dumps([ds,normalization,max_len] if end_policy=='one' else [ds,normalization,max_len,end_policy],ensure_ascii=False).encode())
    for mod in (_engine,_sparse): h.update(Path(mod.__file__).read_bytes())
    h.update(Path(__file__).read_bytes()); sig=h.hexdigest(); p=Path(path)
    sums=defaultdict(float); counts=Counter(); n=0
    if p.exists():
        d=json.loads(p.read_text()); n=d['position']
        if d['signature']!=sig or type(n) is not int or not 0<=n<=len(ds): raise ValueError('cache mismatch')
        for k,v in d['stats'].items():
            if not 2<=len(k)<=max_len or len(v)!=2 or not math.isfinite(v[0]) or type(v[1]) is not int or v[1]<=0: raise ValueError('invalid stats')
            sums[k],counts[k]=v
    ids,dst,w,*_=_sparse.graph(ds)
    loops=0
    while n<len(ds) and (steps is None or loops<steps):
        end=min(n+chunk,len(ds))
        for t in ds[n:end]:
            a=_engine.deltas(t,ids,w,dst,w,normalization); r=a/(1+a)
            for i in range(len(t)):
                for j in range(i+2,min(len(t),i+max_len)+1):
                    if end_policy=='skip' and j==len(t): continue
                    k=t[i:j]; sums[k]+=(r[i]+(r[j] if j<len(t) else 1))/2-(r[i+1:j].mean() if max_len==5 else sum(r[i+1:j])/(j-i-1)); counts[k]+=1
        n=end; loops+=1
        with tempfile.NamedTemporaryFile(mode='w',encoding='utf8',dir=p.parent,delete=False) as f:
            tmp=f.name
            try: json.dump({'signature':sig,'position':n,'stats':{k:[float(sums[k]),counts[k]] for k in counts}},f,ensure_ascii=False); f.flush(); os.fsync(f.fileno())
            except BaseException: os.unlink(tmp); raise
        os.replace(tmp,p)
    return (n,len(ds),{k:sums[k]/counts[k] for k in counts} if n==len(ds) else None)
