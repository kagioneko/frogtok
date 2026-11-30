"""Research tokenizer; activation-guided vocabulary, deterministic DP encoding."""
import codecs, json, math
from collections import Counter
from pathlib import Path
from . import _engine
__version__ = '1.1.0'
class FrogTok:
    def __init__(self, vocab_size=768, activation_weight=1., feature_provider=None, *, normalization="none", max_len=8, supplement=True, encoder="dp", graph_backend="sparse", frequency_weight=0.1, end_policy="one"):
        if type(vocab_size) is not int or vocab_size < 256: raise ValueError('vocab_size >= 256 required')
        if not math.isfinite(activation_weight) or activation_weight < 0: raise ValueError('invalid weight')
        if normalization not in ("none","max","l1"): raise ValueError("invalid normalization")
        if type(max_len) is not int or max_len<1: raise ValueError('invalid max_len')
        if encoder not in ('dp','greedy','frequency'): raise ValueError('invalid encoder')
        if type(supplement) is not bool: raise ValueError('invalid supplement')
        if graph_backend not in ('dense','sparse'): raise ValueError('invalid graph backend')
        if not math.isfinite(frequency_weight) or frequency_weight<0: raise ValueError('invalid frequency weight')
        if end_policy not in ('one','skip'): raise ValueError('invalid end_policy')
        self.end_policy=end_policy
        self.graph_backend=graph_backend; self.frequency_weight=frequency_weight; self._surprisal=None; self._weighted=None; self._cost_cache=None
        self.max_len=max_len; self.supplement=supplement; self.encoder=encoder
        self.normalization=normalization
        self.budget=vocab_size; self.weight=activation_weight; self.provider=feature_provider; self._v={}
    @property
    def vocab_size(self): return 256+len(self._v)
    @property
    def eos_id(self): return self.vocab_size
    @property
    def bos_id(self): return self.vocab_size+1
    @property
    def vocab(self): return dict(self._v)
    def fit(self, corpus):
        if isinstance(corpus,str): raise TypeError('expected iterable of documents')
        ds=list(corpus)
        for t in ds: t.encode('utf-8')
        feat={}
        if self.weight and any(ds) and self.budget>256:
            if self.provider: feat=self.provider(ds)
            elif self.graph_backend=='sparse':
                from ._sparse import graph
                from ._features import features
                ids,d,w,*_=graph(ds); feat=features(ds,ids,d,w,self.normalization,self.max_len,self.end_policy)
            else: feat=_engine.features(ds,*_engine.graph(ds),normalization=self.normalization,max_len=self.max_len,end_policy=self.end_policy)
        from ._fit import fit_vocab
        self._v=fit_vocab(ds,self.budget,feat,self.weight,self.max_len,self.supplement)
        self._weighted=None; self._surprisal=None; self._cost_cache=None
        return self
    def fit_cached(self, corpus, path, *, chunk=1000, steps=None):
        """Return (processed,total); only fit vocabulary when cache is complete."""
        from .cache import compute
        from ._fit import fit_vocab
        if self.provider is not None or self.graph_backend != 'sparse': raise ValueError('cache requires built-in sparse graph')
        if isinstance(corpus,str): raise TypeError('expected documents')
        ds=list(corpus)
        n,total,feat=compute(ds,path,normalization=self.normalization,max_len=self.max_len,chunk=chunk,steps=steps,end_policy=self.end_policy)
        if feat is not None:
            self._v=fit_vocab(ds,self.budget,feat,self.weight,self.max_len,self.supplement)
            self._weighted=self._surprisal=self._cost_cache=None
        return n,total
    def fit_frequency(self, corpus, alpha=.1):
        self._surprisal=self._trie().calibrate(corpus,alpha); self._cost_cache=None
        return self
    def _trie(self):
        from ._weighted import WeightedEncoder
        if self._weighted is None: self._weighted=WeightedEncoder(self._v)
        return self._weighted
    def encode(self,text, *, mode=None):
        text.encode('utf-8'); mode=self.encoder if mode is None else mode
        if mode=='dp': return _engine.enc(text,self._v,self.max_len)
        if mode=='frequency':
            if self._surprisal is None: raise ValueError('call fit_frequency on training data first')
            key=(id(self._surprisal),self.frequency_weight)
            if self._cost_cache is None or self._cost_cache[0]!=key: self._cost_cache=(key,[1+self.frequency_weight*x for x in self._surprisal])
            return self._trie().encode(text,self._cost_cache[1])
        if mode=='greedy': return _engine.greedy(text,self._v,self.max_len)
        raise ValueError('invalid encoder')
    def token_bytes(self,i):
        if type(i) is not int or not 0<=i<self.vocab_size: raise ValueError('invalid token ID')
        if i<256: return bytes([i])
        return self._inverse()[i].encode('utf-8')
    def _inverse(self): return {i:p for p,i in self._v.items()}
    def tokenize(self,text): return [self.token_bytes(i) for i in self.encode(text)]
    def decode(self,ids):
        inv=self._inverse(); out=[]
        for i in ids:
            if type(i) is not int or not 0<=i<self.vocab_size: raise ValueError('invalid token ID')
            out.append(bytes([i]) if i<256 else inv[i].encode('utf-8'))
        return b''.join(out).decode('utf-8',errors='strict')
    def save(self,path):
        Path(path).write_text(json.dumps({'version':4,'graph_backend':self.graph_backend,'frequency_weight':self.frequency_weight,'surprisal':self._surprisal,'max_len':self.max_len,'supplement':self.supplement,'encoder':self.encoder,'normalization':self.normalization,'budget':self.budget,'weight':self.weight,'end_policy':self.end_policy,'vocab':self._v},ensure_ascii=False),encoding='utf-8')
    @classmethod
    def load(cls,path):
        d=json.loads(Path(path).read_text(encoding='utf-8'))
        if d['version'] not in (1,2,3,4): raise ValueError('unsupported version')
        t=cls(d['budget'],d['weight'],normalization=d.get('normalization','none'),max_len=d.get('max_len',5),supplement=d.get('supplement',False),encoder=d.get('encoder','dp'),graph_backend=d.get('graph_backend','dense'),frequency_weight=d.get('frequency_weight',.1),end_policy=d.get('end_policy','one')); v=d['vocab']
        if any(not p or len(p)>t.max_len or type(i) is not int for p,i in v.items()) or sorted(v.values())!=list(range(256,256+len(v))) or 256+len(v)>t.budget: raise ValueError('invalid vocabulary')
        for p in v: p.encode('utf-8')
        t._v=v
        q=d.get('surprisal')
        if q is not None:
            if not isinstance(q,list) or len(q)!=t.vocab_size or any(type(x) not in (float,int) or not math.isfinite(x) or x<0 for x in q): raise ValueError('invalid frequency table')
            t._surprisal=q
        return t
    def allowed_ids(self,prefix,remaining=None):
        """Valid next IDs for strict UTF-8; remaining includes next token, excludes EOS."""
        if remaining is not None and (type(remaining) is not int or remaining<0): raise ValueError('invalid remaining')
        dec=codecs.getincrementaldecoder('utf-8')('strict')
        dec.decode(b''.join(self.token_bytes(i) for i in prefix),final=False); state=dec.getstate(); out=[]
        p=state[0]
        if len(p)>=2 and ((p[0]==0xed and p[1]>=0xa0) or (p[0]==0xe0 and p[1]<0xa0) or (p[0]==0xf0 and p[1]<0x90) or (p[0]==0xf4 and p[1]>=0x90)): raise UnicodeError("invalid UTF-8 prefix")
        if not state[0]: out.append(self.eos_id)
        if remaining==0: return out
        inv=self._inverse()
        for i in range(self.vocab_size):
            dec.setstate(state)
            try: dec.decode(bytes([i]) if i<256 else inv[i].encode(),final=False)
            except UnicodeDecodeError: continue
            pending=dec.getstate()[0]
            if len(pending)>=2 and ((pending[0]==0xed and pending[1]>=0xa0) or (pending[0]==0xe0 and pending[1]<0xa0) or (pending[0]==0xf0 and pending[1]<0x90) or (pending[0]==0xf4 and pending[1]>=0x90)): continue
            if remaining is not None and pending:
                lead=pending[0]; need=(2 if lead<224 else 3 if lead<240 else 4)-len(pending)
                if need>remaining-1: continue
            out.append(i)
        return out
