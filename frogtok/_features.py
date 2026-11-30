from collections import defaultdict, Counter
def features(ds,ids,dst,weights,normalization='none',max_len=8,end_policy='one'):
    from ._engine import deltas
    # deltas only needs len(w), not the matrix itself
    sums=defaultdict(float); counts=Counter()
    for t in ds:
        a=deltas(t,ids,weights,dst,weights,normalization);r=a/(1+a)
        for i in range(len(t)):
            for j in range(i+2,min(len(t),i+max_len)+1):
                if end_policy=='skip' and j==len(t): continue
                p=t[i:j];sums[p]+=(r[i]+(r[j] if j<len(t) else 1))/2-(r[i+1:j].mean() if max_len==5 else sum(r[i+1:j])/(j-i-1));counts[p]+=1
    return {p:sums[p]/counts[p] for p in counts}
