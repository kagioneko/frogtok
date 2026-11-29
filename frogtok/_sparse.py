import numpy as np
from collections import defaultdict

def graph(ds):
    ids={c:i+3 for i,c in enumerate(sorted(set(''.join(ds))))}; n=len(ids)+3
    rows=defaultdict(dict); step=0
    for s in ds:
        seq=[0]+[ids[c] for c in s]+[1]
        for a,b in zip(seq,seq[1:]):
            step+=1; val,last=rows[a].get(b,(0.,step)); rows[a][b]=(min(10,val*.9995**(step-last)+.1),step)
    dst=np.zeros((n,3),np.intp); weights=np.zeros((n,3),np.float32)
    scratch=np.zeros(n,np.float32); fallback=0
    for a,row in rows.items():
        pairs=[(np.float32(v*.9995**(step-t)),b) for b,(v,t) in row.items()]
        dst[a],weights[a],used=select(pairs,n,scratch)
        fallback+=used
    return ids,dst,weights,sum(map(len,rows.values())),fallback


def select(pairs,n,scratch=None):
    pairs=[(v,b) for v,b in pairs if v>0]
    pairs.sort(key=lambda p:(-p[0],p[1]))
    if len(pairs)>3 and pairs[2][0]==pairs[3][0]:
        if scratch is None: scratch=np.zeros(n,np.float32)
        scratch.fill(0)
        for v,b in pairs: scratch[b]=v
        k=np.argpartition(scratch,-3)[-3:]
        return k,scratch[k],1
    d=np.zeros(3,np.intp);w=np.zeros(3,np.float32)
    for j,(v,b) in enumerate(pairs[:3]): d[j]=b;w[j]=v
    return d,w,0
