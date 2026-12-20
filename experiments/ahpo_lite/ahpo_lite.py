"""Exact multiple-choice DP for scalar group-relative advantages, CPU NumPy."""
import numpy as np

GRID = (2048,3072,4096,5120,6144,7168,8192)

def allocate(lengths, advantages, rho=0.90, grid=GRID):
    """Rows are groups in canonical UID order. Lengths include valid EOS."""
    t = np.asarray(lengths)
    a = np.asarray(advantages, dtype=np.float64)
    h = np.asarray(grid)
    if (t.ndim != 2 or not t.size or t.shape != a.shape or t.dtype.kind not in 'iu'
        or h.ndim != 1 or not h.size or h.dtype.kind not in 'iu'
        or np.any(h < 1) or np.any(h[1:] <= h[:-1]) or np.any(t < 0)
        or np.any(t > h[-1]) or not np.isfinite(a).all() or not 0 < rho <= 1):
        raise ValueError('invalid [groups, samples] lengths, scalar advantages, grid or rho')
    t,h = t.astype(np.int64),h.astype(np.int64)
    kept = np.minimum(t[:,:,None], h)
    cost = kept.sum(axis=1)
    with np.errstate(over='raise', invalid='raise'):
        value = (kept * (a*a)[:,:,None]).sum(axis=1)
    n = len(t)
    full = float(value[:,-1].sum())
    base = float(value[:,0].sum())
    if not np.isfinite(full):
        raise ValueError('nonfinite total energy')
    target = rho*full
    choice = np.zeros(n,dtype=np.int32)
    tol = 1e-12*full
    if base < target-tol:
        # DP on exact extra tokens. Only Pareto-optimal states survive each layer.
        costs = np.array([0],dtype=np.int64)
        vals = np.array([0.])
        back = []
        for c,v in zip(cost,value):
            idx = np.flatnonzero(np.r_[True,np.diff(c)>0])
            d = c[idx]-c[0]
            best = np.full(int(costs[-1]+d[-1])+1,-np.inf)
            who = np.full(len(best),-1,dtype=np.int32)
            for k,x in zip(idx,d):
                loc = costs+x
                new = vals+v[k]
                win = new>best[loc]
                best[loc[win]] = new[win]
                who[loc[win]] = k
            stop = np.flatnonzero(best>=target-tol)
            end = int(stop[0])+1 if stop.size else len(best)
            # Even adding zero to each remaining group preserves feasibility.
            front = np.maximum.accumulate(best[:end])
            costs = np.flatnonzero(np.r_[True,front[1:]>front[:-1]])
            vals = best[costs]
            back.append((costs,who[costs]))
        feasible = np.flatnonzero(vals>=target-tol)
        if not feasible.size:
            raise ArithmeticError('infeasible DP')
        extra = int(costs[feasible[0]])
        for i in reversed(range(n)):
            c,k = back[i]
            pos = np.searchsorted(c,extra)
            assert c[pos]==extra
            choice[i] = k[pos]
            extra -= int(cost[i,choice[i]]-cost[i,0])
        assert extra==0
    rows = np.arange(n)
    got = float(value[rows,choice].sum())
    assert got>=target-2*tol
    return dict(horizons=h[choice].tolist(),actor_tokens=int(cost[rows,choice].sum()),
                base_tokens=int(cost[:,0].sum()),full_tokens=int(cost[:,-1].sum()),
                coverage=got/full if full else 1.,zero_energy=full==0)
