"""Adapter for the CSE-Frog course engine; no silent fallback."""
from collections import Counter, defaultdict
import numpy as np

class OfficialFeatures:
    def __init__(self, *, engine_factory=None, max_nodes=4096, max_len=5, end_policy='one'):
        if end_policy not in ('one','skip'): raise ValueError('invalid end_policy')
        self.end_policy=end_policy
        self.factory=engine_factory
        self.max_nodes=max_nodes
        self.max_len=max_len

    def __call__(self, docs):
        docs=[t for t in docs if t]
        if not docs: return {}
        n=len(set(''.join(docs)))+3
        if n>self.max_nodes: raise ValueError('official engine node budget exceeded')
        if self.factory is None:
            try:
                from cse._engine import CSEConfig, ChainSpikeEngine
            except ImportError as e:
                raise ImportError('Install a compatible cse-frog package before using OfficialFeatures') from e
            engine=ChainSpikeEngine(CSEConfig(max_nodes=n))
        else:
            engine=self.factory(n)
        engine.train_corpus(docs,epochs=1)
        sums=defaultdict(float); counts=Counter()
        for t in docs:
            engine.reset_state(); cur=engine.symbol_to_id['<START>']; delta=[]
            for ch in t:
                node=engine.symbol_to_id[ch]
                engine._inject(cur,1.0)
                old=engine.activation.astype(float).copy()
                engine._propagate_once()
                engine._inject(node,1.0)
                engine._remember_context(node)
                engine.recent_fired.append(node)
                new=engine.activation.astype(float)
                delta.append(float(np.abs(new-old).sum()/(1+np.abs(old).sum())))
                cur=node
            a=np.asarray(delta); r=a/(1+a)
            for i in range(len(t)):
                for j in range(i+2,min(len(t),i+self.max_len)+1):
                    if self.end_policy=='skip' and j==len(t): continue
                    p=t[i:j]; sums[p]+=(r[i]+(r[j] if j<len(t) else 1))/2-r[i+1:j].mean(); counts[p]+=1
        return {p:sums[p]/counts[p] for p in counts}
