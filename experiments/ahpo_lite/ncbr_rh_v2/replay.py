"""Reproduce the two offline diagnostics. Reads existing local data only."""
import argparse
import csv
from collections import Counter, defaultdict
import io
import json
from zipfile import ZipFile
import numpy as np
from horizon_v2 import allocate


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
    short = stop & (t<=2048) & (y==1)
    delayed = stop & (t>2048) & (b==0) & (y==1)
    for start in (0,8):
        ix=slice(start,start+8)
        out=slice(8-start,16-start)
        easy=short[0,:,ix].sum(1)>=6
        recoverable=~easy & delayed[0,:,ix].any(1)
        now_easy=short[1,:,out].sum(1)>=6
        mixed=np.ptp(y[1,:,out],axis=1)>0
        mid=((t>2048)&(t<=4096)&stop&(y==0))[1,:,out].any(1)
        extra=~now_easy & mixed & mid & ~delayed[1,:,out].any(1)
        print('Floor6 proxy split',start,'extra, formerly recoverable, formerly easy, other',
              extra.sum(),(extra&recoverable).sum(),(extra&easy).sum(),(extra&~easy&~recoverable).sum())
def replay(path):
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
            new=allocate(t,b,y,eos,a)
            short=(eos&(t<=2048)&(y==1)).sum(1,keepdims=True)
            d=eos&(t>2048)&(b==0)&(y==1)
            pos=d&(a>0)
            wrong=eos&(t>2048)&(t<=4096)&(y==0)&(a<0)
            old=np.where((short<6)&d.any(1,keepdims=True)&(pos|wrong),t,np.minimum(t,2048))
            assert ((new<=old)|wrong).all()
            counts[(step-1)//100].update(dict(steps=1,full=t.sum(),old=old.sum(),new=new.sum(),
                added=(new>old).sum(),groups=(new>old).any(1).sum(),lost=(new<old).sum(),
                wrong_old=(wrong&(old==t)).sum(),wrong_new=(wrong&(new==t)).sum(),
                pos=pos.sum(),pos_old=(pos&(old==t)).sum(),pos_new=(pos&(new==t)).sum()))
    assert step==300
    for key,c in counts.items():
        print('Lite steps',100*key+1,100*key+100,{k:int(v) for k,v in c.items()})
        print('actor %',*[round(100*c[k]/c['full'],3) for k in ('old','new')])

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('lite')
    p.add_argument('floor')
    args=p.parse_args()
    stratify(args.floor)
    replay(args.lite)
