import numpy as np
from itertools import product
from time import perf_counter
from ahpo_lite import allocate
rng=np.random.default_rng(20261220)
for i in range(300):
    grid=(2,4,6,8)
    n=int(rng.integers(1,6))
    t=rng.integers(0,9,(n,3))
    a=rng.normal(size=t.shape) if i%2 else rng.integers(-2,3,t.shape)
    rho=float(rng.choice([.1,.75,.90,1.]))
    out=allocate(t,a,rho,grid)
    kept=np.minimum(np.array(list(product(grid,repeat=n)))[:,:,None],t)
    e=(kept*a**2).sum((1,2))
    full=(t*a**2).sum()
    optimum=kept.sum((1,2))[e>=rho*full-1e-12*full].min()
    assert out['actor_tokens']==optimum and out['coverage']>=rho-2e-12
print('300 brute-force comparisons passed')
assert allocate([[8192]],[[0]])['zero_energy']
assert allocate([[500,800]],[[1,-1]])['actor_tokens']==1300
for t,a in [([[8193]],[[1]]),([[1]],[[np.nan]]),([[-1]],[[0]])]:
    try: allocate(t,a)
    except ValueError: continue
    raise AssertionError()
for name in ['mixed','long']:
    t=rng.integers(128,8193,(64,8)) if name=='mixed' else np.full((64,8),8192)
    a=rng.normal(size=t.shape)
    a=(a-a.mean(1,keepdims=True))/a.std(1,keepdims=True)
    start=perf_counter()
    o=allocate(t,a)
    print(name,round(perf_counter()-start,3),'seconds',o)
    assert o==allocate(t,a)
    assert o['coverage']>=.90-2e-12
    assert o['base_tokens']<=o['actor_tokens']<=o['full_tokens']
    assert allocate(t,a,1.)['actor_tokens']==o['full_tokens']
print('edge cases and synthetic B64 G8 passed')
