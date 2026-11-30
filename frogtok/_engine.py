import collections as C, numpy as np
def graph(ds):
 chars=sorted(set(''.join(ds))); ids={c:i+3 for i,c in enumerate(chars)}; n=len(chars)+3
 w=np.zeros((n,n),np.float64);last={};step=0
 for s in ds:
  seq=[0]+[ids[c] for c in s]+[1]
  for a,b in zip(seq,seq[1:]):
   step+=1;k=(a,b);w[a,b]=min(10,w[a,b]*(.9995**(step-last.get(k,step)))+.1);last[k]=step
 for (a,b),t in last.items():w[a,b]*=.9995**(step-t)
 return ids,w.astype(np.float32)
def deltas(t,ids,w,dst,weights,normalization="none"):
 cap=float(.5*np.finfo(np.float32).max/(.6+len(w)*10))
 n=len(w);a=np.zeros(n,np.float32);cur=0;out=[]
 for c in t:
  a[cur]+=1;np.clip(a,0,cap,out=a);old=a.copy(); a*=.6
  a+=np.bincount(dst.ravel(),weights=(old[:,None]*(old[:,None]>=.05)*weights).ravel(),minlength=n).astype(np.float32)
  np.clip(a,0,cap,out=a);a[ids[c]]+=1;np.clip(a,0,cap,out=a);out.append(float(np.abs(a.astype(float)-old).sum()/(1+np.abs(old.astype(float)).sum())));cur=ids[c]
  if normalization=="max": a/=max(1.,float(a.max()))
  elif normalization=="l1": a/=max(1.,float(a.astype(float).sum()))
 return np.array(out)
def features(ds,ids,w,normalization="none",max_len=5,end_policy="one"):
 dst=np.argpartition(w,-3,axis=1)[:,-3:];weights=np.take_along_axis(w,dst,axis=1)
 sums=C.defaultdict(float);counts=C.Counter()
 for t in ds:
  a=deltas(t,ids,w,dst,weights,normalization);r=a/(1+a)
  for i in range(len(t)):
   for j in range(i+2,min(len(t),i+max_len)+1):
    if end_policy=="skip" and j==len(t):continue
    p=t[i:j];sums[p]+=(r[i]+(r[j] if j<len(t) else 1))/2-(r[i+1:j].mean() if max_len==5 else sum(r[i+1:j])/(j-i-1));counts[p]+=1
 return {p:sums[p]/counts[p] for p in counts}
def enc(t,v,max_len=5):
 d=[0]*(len(t)+1);path=[None]*len(t)
 for i in range(len(t)-1,-1,-1):
  opts=[(len(t[i].encode())+d[i+1],i+1,None)]
  opts.extend((1+d[j],j,v[t[i:j]]) for j in range(i+1,min(len(t),i+max_len)+1) if t[i:j] in v)
  d[i],j,k=min(opts,key=lambda x:(x[0],-x[1]));path[i]=(j,k)
 out=[];i=0
 while i<len(t):
  j,k=path[i];out.extend(t[i:j].encode() if k is None else [k]);i=j
 return out

def greedy(t,v,max_len=5):
 out=[];i=0
 while i<len(t):
  for j in range(min(len(t),i+max_len),i,-1):
   if t[i:j] in v:out.append(v[t[i:j]]);i=j;break
  else:out.extend(t[i].encode());i+=1
 return out
