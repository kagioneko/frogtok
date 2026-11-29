"""Byte-trie encoder; cost calibration uses training text only."""
import math
from collections import Counter
class WeightedEncoder:
    def __init__(self,vocab):
        self.pieces={i:bytes([i]) for i in range(256)}
        self.pieces.update({i:s.encode('utf-8') for s,i in vocab.items()})
        self.root={}
        for i,b in self.pieces.items():
            n=self.root
            for c in b:n=n.setdefault(c,{})
            n.setdefault(None,i)
    def encode(self,text,costs=None):
        b=text.encode('utf-8'); d=[0.]*(len(b)+1); path=[None]*len(b)
        for i in range(len(b)-1,-1,-1):
            n=self.root; best=(float('inf'),0,0)
            for j in range(i,len(b)):
                if b[j] not in n:break
                n=n[b[j]]
                if None in n:
                    k=n[None]; best=min(best,((1 if costs is None else costs[k])+d[j+1],-j-1,k))
            d[i],j,k=best;path[i]=(-j,k)
        out=[];i=0
        while i<len(b):i,k=path[i];out.append(k)
        return out
    def calibrate(self,docs,alpha=.1):
        if isinstance(docs,str):raise TypeError('expected documents')
        if not math.isfinite(alpha) or alpha<=0:raise ValueError('invalid alpha')
        counts=Counter(k for t in docs for k in self.encode(t));N=sum(counts.values());V=len(self.pieces)
        return [-math.log2((counts[i]+alpha)/(N+alpha*V)) for i in range(V)]
