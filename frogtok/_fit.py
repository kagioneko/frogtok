import math
from collections import Counter,defaultdict
def fit_vocab(train,B,feat,weight,max_len,supplement):
 c=Counter(''.join(train));basic=sorted((p for p in c if len(p.encode())>1),key=lambda p:(-c[p],p));v={p:256+i for i,p in enumerate(basic[:B-256])};seqs=[list(t) for t in train]
 def pairs(s):return Counter(a+b for a,b in zip(s,s[1:]) if len(a+b)<=max_len)
 local=[pairs(s) for s in seqs];counts=Counter();docs=defaultdict(set)
 for i,q in enumerate(local):
  counts.update(q)
  for p in q:docs[p].add(i)
 import heapq
 heap=[]
 def push(p):
  k=counts[p]
  if k>0 and p not in v:heapq.heappush(heap,(-k*math.exp(weight*feat.get(p,0)),-k,p))
 for p in counts:push(p)
 while len(v)+256<B and heap:
  _,neg,p=heapq.heappop(heap)
  if p in v or counts[p]!=-neg or counts[p]<=0:continue
  v[p]=len(v)+256;changed=set()
  for i in list(docs[p]):
   s=seqs[i];z=[];j=0
   while j<len(s):
    if j+1<len(s) and s[j]+s[j+1]==p:z.append(p);j+=2
    else:z.append(s[j]);j+=1
   q=local[i];r=pairs(z);seqs[i]=z;local[i]=r
   for k in q.keys()|r.keys():
    delta=r[k]-q[k]
    if delta:counts[k]+=delta;changed.add(k)
    if k not in r:docs[k].discard(i)
    elif k not in q:docs[k].add(i)
  for k in changed:push(k)
 if not supplement or len(v)+256>=B:return v
 counts=Counter(t[i:j] for t in train for i in range(len(t)) for j in range(i+2,min(len(t),i+max_len)+1))
 candidates=sorted((p for p in counts if p not in v),key=lambda p:(-counts[p]*(len(p)-1)*math.exp(weight*feat.get(p,0)),-counts[p],p))
 for p in candidates[:B-256-len(v)]:v[p]=256+len(v)
 return v
