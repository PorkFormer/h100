"""Reproduce the two offline diagnostics. Reads existing local data only."""
import argparse
import csv
from collections import Counter, defaultdict
import io
import json
from zipfile import ZipFile
import numpy as np
from horizon import allocate, observe


def unique_member(z, suffix):
    match = [n for n in z.namelist() if ('/' + n).endswith('/' + suffix)]
    if len(match) != 1:
        raise ValueError(f'expected one {suffix}')
    return z.open(match[0])


def stratify(path):
    with ZipFile(path) as z, unique_member(z, 'results/original.csv') as f:
        rows = list(csv.DictReader(io.TextIOWrapper(f, encoding='utf-8-sig')))
    by_key = {(r['source'], r['benchmark'], r['prompt_id'], int(r['rollout_index'])):r for r in rows}
    keys = sorted({(r['benchmark'], r['prompt_id']) for r in rows})
    if len(keys) != 600 or len(by_key) != len(rows) or len(rows) != 19200:
        raise ValueError('incomplete or duplicate rows')
    data = [by_key[s, ds, q, j] for s in ('floor100','floor200') for ds, q in keys for j in range(16)]
    def col(k):
        return np.array([int(r[k]) for r in data]).reshape(2,600,16)
    t, b, m, y = map(col, ('T','r2048','r4096','r8'))
    stop = np.array([r['finish_reason']=='stop' for r in data]).reshape(t.shape)
    for start in [0, 8]:
        label = slice(start, start+8)
        test = slice(8-start,16-start)
        ref = observe(t[0,:,label],b[0,:,label],y[0,:,label],stop[0,:,label],np.zeros(600))
        groups = [('easy',ref.easy),('recoverable',ref.protect),('other',~(ref.easy|ref.protect))]
        for name, ids in groups:
            stats = []
            for j in [0,1]:
                T, R2, R4, Y, E = [v[j,ids,test] for v in (t,b,m,y,stop)]
                metrics = [R2,Y, (T<=4096)&E&(Y==0), (T>4096)&(R4==0)&(Y==1), T]
                a = np.stack(metrics,axis=2).mean(axis=1)
                stats.append(a)
                print('label start',start,name,int(sum(ids)),[100,200][j],
                      'q2 q8 wrong-by-4k recover-after-4k mean-length',
                      np.round(a.mean(0)*[100,100,100,100,1],2))
                if j == 1 and name == 'recoverable':
                    now = observe(T,R2,Y,E,np.zeros(len(T)))
                    missed = ~now.easy & ~now.delayed.any(1)
                    mixed = (Y.min(1)!=Y.max(1))
                    mid = ((T>2048)&(T<=4096)&E&(Y==0)).any(1)
                    print('absent now / not easy / mixed / mixed with mid wrong',
                          int((~now.delayed.any(1)).sum()),int(missed.sum()),
                          int((missed&mixed).sum()),int((missed&mixed&mid).sum()))
            diff = (stats[1]-stats[0])[:,1]*100
            rng = np.random.default_rng(42)
            draws = rng.multinomial(len(diff), [1/len(diff)]*len(diff),size=10000)
            print('8K pp delta & paired question interval',round(diff.mean(),2),
                  np.round(np.percentile(draws@diff/len(diff), [2.5,97.5]),2))


def replay(path):
    from ahpo_floor import allocate as floor6
    counts=defaultdict(Counter)
    with ZipFile(path) as z, unique_member(z,'formal/trajectories.jsonl') as f:
        for step,line in enumerate(f,101):
            obj=json.loads(line)
            if obj['step'] != step:
                raise ValueError('step mismatch')
            groups=defaultdict(list)
            for r in obj['rows']:
                if r.get('h') is not None:
                    groups[r['uid']].append(r)
            if len(groups)!=64 or any(len(g)!=8 for g in groups.values()):
                raise ValueError('B64 G8 required')
            if len({r['trajectory_id'] for g in groups.values() for r in g})!=512:
                raise ValueError('trajectory ID mismatch')
            def field(k):
                return np.array([[r[k] for r in group] for group in groups.values()])
            t,b,y,cap,a = map(field, ('length','2048','acc','cap','adv'))
            eos=(cap==0)  # Legacy proxy only. Actual training must use finish reason.
            blank=np.zeros(len(t))
            ev=observe(t,b,y,eos,blank)
            h=floor6(t,a,rho=0.90,final_correct=y,prefix_correct=b,easy_count=6)['horizons']
            plans={'floor6':np.minimum(t,np.array(h)[:,None]),
                   'current_only':allocate(t,b,y,eos,a,blank)}
            d=ev.protect[:,None]&ev.delayed&(a>0)
            early=ev.protect[:,None]&eos&(t>2048)&(t<=4096)&(y==0)&(a<0)
            late=ev.protect[:,None]&(t>4096)&(y==0)&(a<0)
            for name,u in plans.items():
                counts[((step-1)//100,name)].update(dict(
                    steps=1,full=int(t.sum()),actor=int(u.sum()),groups=int(ev.protect.sum()),
                    d=int(d.sum()),d_full=int((d&(u==t)).sum()),
                    mid_wrong=int(early.sum()),mid_full=int((early&(u==t)).sum()),
                    continued_wrong_mid_tokens=int((u[late]-2048).clip(0,2048).sum())))
    for key,c in counts.items():
        print(key,dict(c),'actor %',round(100*c['actor']/c['full'],3))


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--floor-original', help='Floor6 Crossover ZIP. Reads only natural responses.')
    p.add_argument('--lite', help='Old Lite ZIP. Requires trusted ahpo_floor.py on PYTHONPATH.')
    args=p.parse_args()
    if args.floor_original:
        stratify(args.floor_original)
    if args.lite:
        replay(args.lite)
    if not (args.lite or args.floor_original):
        p.print_help()
