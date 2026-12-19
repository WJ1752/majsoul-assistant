"""Offline supervised training on complete, four-player Mahjong Soul MJAI records."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import hashlib
from io import BytesIO
import json
from pathlib import Path
import re
import tarfile

try:
    from compression import zstd
except ImportError:  # Python < 3.14, for replay tools using mjai
    import zstandard as zstd

import mahjong_engine as engine
import risk_model as model

CACHE = Path('build-next/risk')
WINDS = '东南西北'
CODES = {c: c for c in map(engine.idx34_to_code, range(27))}
CODES.update({c: f'{i+1}z' for i,c in enumerate('ESWNPFC')})
CODES.update({f'5{s}r': f'0{s}' for s in 'mps'})


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def decompress(blob):
    """Throne frames may omit their decompressed byte length."""
    with zstd.open(BytesIO(blob), 'rb') as stream:
        return stream.read()


def payments(events, index):
    """Only ron immediately following an actual discard. Never charge a stick to the loser."""
    actor = events[index]['actor']
    amounts = [0]*4
    index += 1
    while events[index]['type'] == 'hora':
        e = events[index]
        winner = e['actor']
        require(e['target'] == actor and winner != actor and not amounts[winner], 'ron_target')
        amount = -e['deltas'][actor]
        require(0 < amount <= 65535 and amount % 100 == 0 and e['deltas'][winner] >= amount, 'payment')
        amounts[winner] = amount
        index += 1
    return amounts


def samples(events, discard_hook=None):
    require(events[0]['type']=='start_game' and events[-1]['type']=='end_game', 'incomplete')
    active = ended = False
    rows = []
    scores = None
    for i in range(1,len(events)-1):
        e = events[i]
        t = e['type']
        a = e.get('actor')
        if a is not None:
            require(a in range(4), 'actor')
        if t=='start_kyoku':
            require(not active and len(e['tehais'])==4 and all(len(h)==13 for h in e['tehais']), 'hand_start')
            require(e['scores']==(scores if scores is not None else [25000]*4), 'score_transition')
            scores = list(e['scores'])
            hands = [[CODES[c] for c in h] for h in e['tehais']]
            closed_quads = [[] for _ in range(4)]
            called = [[] for _ in range(4)]
            honba, sticks, wall = e.get('honba', 0), e.get('kyotaku', 0), 70
            remaining = max(0, (2-'ESWN'.index(e['bakaze']))*4-e.get('kyoku', 1))
            rivers, melds, ready = [[] for _ in range(4)], [[] for _ in range(4)], [False]*4
            markers = [CODES[e['dora_marker']]]
            dealer, wind = e['oya'], WINDS['ESWN'.index(e['bakaze'])]
            active, ended = True, False
            continue
        require(active and (not ended or t in ('hora','end_kyoku')), 'sequence')
        if t=='end_kyoku':
            require(ended,'missing_result')
            active = False
        elif t in ('hora','ryukyoku'):
            if t=='hora' and a!=e['target']:
                require(events[i-1]['type'] in ('dahai','hora','kakan','ankan'), 'ambiguous_ron')
            require(len(e['deltas'])==4, 'deltas')
            scores = [s+d for s,d in zip(scores,e['deltas'])]
            ended = True
        elif t=='tsumo':
            hands[a].append(CODES[e['pai']])
            wall -= 1
        elif t=='reach_accepted':
            ready[a] = True
            scores[a] -= 1000
            sticks += 1
        elif t=='reach':
            continue
        elif t=='dora':
            markers.append(CODES[e['dora_marker']])
        elif t in ('pon','chi','daiminkan','ankan','kakan'):
            if t=='kakan':
                c = CODES[e['pai']]
                hands[a].remove(c)
                group = next(g for g in melds[a] if Counter(g)==Counter(CODES[x] for x in e['consumed']))
                group.append(c)
            else:
                group = [CODES[x] for x in e['consumed']]
                for c in group:
                    hands[a].remove(c)
                if t!='ankan':
                    source = e['target']
                    require(source!=a and rivers[source].pop()==CODES[e['pai']], 'call_target')
                    called[source].append(CODES[e['pai']])
                    group.append(CODES[e['pai']])
                melds[a].append(group)
                if t=='ankan':
                    closed_quads[a].append(group)
            require(engine.valid_meld(group),'meld')
        elif t=='dahai':
            c = CODES[e['pai']]
            require(c in hands[a] and len(hands[a])+3*len(melds[a])==14, 'hand_size')
            def relative(items):
                return items[a:]+items[:a]
            board = engine.BoardState(hands[a], markers, relative(rivers), relative(melds), relative(ready),
                                      seat_wind=WINDS[(a-dealer)%4], round_label=wind,
                                      called_discards=relative(called), wall_remaining=wall,
                                      self_dealer=a==dealer, rounds_to_all_last=remaining,
                                      honba=honba, riichi_sticks=sticks)
            if discard_hook is not None:
                board.scores = relative(scores)
                board.concealed_kans = [engine.code_to_34(g[0]) for g in melds[a]
                                        if len(g)==4 and g in closed_quads[a]]
                rows.extend(discard_hook(board, c))
                hands[a].remove(c)
                rivers[a].append(c)
                continue
            visible = engine.build_visible34(board)
            doras = list(map(engine.dora_indicator_to_dora34, markers))
            tile, red = engine.code_to_34(c), engine.is_aka5(c)
            labels = relative(payments(events,i))
            for p in (1,2,3):
                danger,_ = engine._single_opponent_danger(tile,red,set(map(engine.code_to_34,board.river_history(p))),
                        board.riichi[p],len(board.rivers[p]),len(board.melds[p]),visible,doras)
                points = engine.estimated_ron_value(board,p,tile,red,doras) if danger else 0
                require(labels[p]==0 or tile not in map(engine.code_to_34,board.river_history(p)), 'furiten_ron')
                rows.append(model.features(board,p,tile,red,visible,doras,danger,points)+(labels[p],))
            hands[a].remove(c)
            rivers[a].append(c)
        else:
            raise ValueError('event')
    require(not active and (rows or discard_hook is not None), 'unfinished')
    return rows


def batches(paths, audit):
    seen = set()
    for path in sorted(paths):
        stats = Counter()
        audit[path.name] = {'sha256': hashlib.sha256(path.read_bytes()).hexdigest(), 'bytes':path.stat().st_size, 'counts':stats}
        batch = []
        try:
            with tarfile.open(path) as archive:
                for m in archive:
                    if not m.isfile():
                        continue
                    match = re.fullmatch(r'majsoul-throne-(20[0-9]{2})/(([0-9]{2})[0-9]{4}_[0-9a-f]{8}(?:_[0-9a-f]{4}){3}_[0-9a-f]{12})[.]mjai[.]json[.]zst',m.name)
                    if not match or match[1][2:]!=match[3]:
                        stats['wrong_id']+=1
                        continue
                    try:
                        data = archive.extractfile(m).read()
                        raw = decompress(data)
                    except zstd.ZstdError:
                        stats['zstd']+=1
                        continue
                    uid = match[2][7:]
                    digest = hashlib.sha256(raw.partition(b'\n')[2]).digest()
                    if uid in seen or digest in seen:
                        stats['duplicate']+=1
                        continue
                    seen.update([uid,digest])
                    year = int(match[1])
                    split = 'test' if year>=2024 else ('valid' if year==2023 and int(uid[0],16)<7 else 'train')
                    batch.append((split,data))
                    stats['read'] += 1
                    if len(batch)==64:
                        yield path.name, batch
                        batch = []
        except tarfile.ReadError:
            stats['truncated_end'] += 1
        if batch:
            yield path.name, batch


def process(job):
    import numpy as np
    number, (name,batch) = job
    stats = Counter()
    parts = {'train':[], 'valid':[], 'test':[]}
    for split,data in batch:
        try:
            rows = samples(list(map(json.loads,decompress(data).splitlines())))
        except (ValueError, KeyError, StopIteration, IndexError) as exc:
            stats['reject_'+(str(exc) or type(exc).__name__)]+=1
            continue
        parts[split].extend(rows)
        stats[split]+=1
    for split,rows in parts.items():
        if rows:
            np.asarray(rows,dtype='<u2').tofile(CACHE/f'{split}-{number:05}.bin')
    return name,stats


def init_worker():
    engine.code_to_34 = lru_cache(maxsize=64)(engine.code_to_34)


def extract(paths,workers):
    audit = {}
    CACHE.mkdir(parents=True,exist_ok=True)
    for f in CACHE.glob('*-?????.bin'):
        if f.stem.split('-')[0] in ('train','valid','test'):
            f.unlink()
    with ProcessPoolExecutor(workers, initializer=init_worker) as pool:
        for n,(name,stats) in enumerate(pool.map(process,enumerate(batches(paths,audit)),buffersize=workers*3)):
            audit[name]['counts'].update(stats)
            if n%20==0:
                print(n,name,audit[name]['counts'],flush=True)
    (CACHE/'audit.json').write_text(json.dumps(audit,indent=2))
    print(audit,flush=True)



def read_split(split, report):
    import numpy as np
    rng = np.random.default_rng(20261215)
    chunks = []
    counts = Counter()
    for path in sorted(CACHE.glob(split+'-*.bin')):
        data = np.fromfile(path, '<u2').reshape((-1,len(model.FEATURES)+1))
        counts['rows'] += len(data)
        counts['discards'] += len(data)//3
        counts['ron'] += int((data[:,-1]>0).sum())
        counts['ron_discards'] += int((data[:,-1].reshape(-1,3).max(axis=1)>0).sum())
        if split=='train':
            data = data[(data[:,-1]>0) | (rng.random(len(data))<.2)]
        chunks.append(data)
    data = np.concatenate(chunks)
    counts['used'] = len(data)
    report[split] = counts
    print(split,counts,flush=True)
    return data[:,:-1].astype('float32'),data[:,-1].astype('float64')


def forest(booster):
    def walk(node):
        if 'leaf_value' in node:
            return node['leaf_value']
        require(node['decision_type']=='<=','unknown split type')
        return [node['split_feature'],node['threshold'],walk(node['left_child']),walk(node['right_child'])]
    return [walk(tree['tree_structure']) for tree in booster.dump_model()['tree_info']]


def fit(x,y,v,w,kind):
    import lightgbm as lgb
    import numpy as np
    binary = kind=='binary'
    if not binary:
        x,y,v,w = x[y>0],y[y>0],v[w>0],w[w>0]
    weights = np.where(y>0,1.,5.) if binary else None
    params = dict(objective=kind, learning_rate=.065, num_leaves=27 if binary else 12,
                  min_data_in_leaf=180 if binary else 110, lambda_l2=2, max_bin=96,
                  num_threads=9, seed=20261215, verbosity=-1, force_col_wise=True,deterministic=True)
    train = lgb.Dataset(x,label=(y>0) if binary else y,weight=weights,feature_name=list(model.FEATURES))
    valid = lgb.Dataset(v,label=(w>0) if binary else w,reference=train)
    result = lgb.train(params,train,160,[valid],callbacks=[lgb.early_stopping(15),lgb.log_evaluation(20)])
    result.save_model(str(CACHE/(kind+'.txt')))
    return result


def calibrate(logits,labels):
    import numpy as np
    scale,offset = 1.,0.
    for _ in range(8):
        prob = 1/(1+np.exp(-(scale*logits+offset)))
        grad = prob-labels
        curvature = prob*(1-prob)
        h = (curvature*logits).sum()
        ds,db = np.linalg.solve([[(curvature*logits**2).sum(),h],[h,curvature.sum()]],
                                [(grad*logits).sum(),grad.sum()])
        scale,offset = scale-ds,offset-db
        if abs(ds)+abs(db)<1e-8:
            break
    return [float(scale),float(offset)]


def train():
    report = dict(audit=json.loads((CACHE/'audit.json').read_text()))
    x,y = read_split('train',report)
    v,w = read_split('valid',report)
    points = fit(x,y,v,w,'regression')
    classifier = fit(x,y,v,w,'binary')
    raw = classifier.predict(v,raw_score=True,num_threads=9)
    mask = v[:,0]>0
    report['calibration'] = calibrate(raw[mask],w[mask]>0)
    report['base_prob'] = float((y>0).sum()/report['train']['rows'])
    report['base_points'] = float(y[y>0].mean())
    report['trees'] = [classifier.best_iteration,points.best_iteration]
    (CACHE/'fit.json').write_text(json.dumps(report,indent=2))
    print('trained',report['trees'],report['calibration'])



def evaluate():
    import lightgbm as lgb
    import numpy as np
    from scipy.stats import rankdata
    report = json.loads((CACHE/'fit.json').read_text())
    x,y = read_split('test', report)
    ron = y>0
    boosters = {k:lgb.Booster(model_file=str(CACHE/(k+'.txt'))) for k in ('binary','regression')}
    payload = dict(version=1, features=model.FEATURES, calibration=report['calibration'],
                   **{k:forest(b) for k,b in boosters.items()})
    encoded = model.encode(dict(model=payload,sha256=hashlib.sha256(model.encode(payload)).hexdigest()))
    temp = CACHE/'ron4.json'
    temp.write_bytes(encoded)
    model.load.cache_clear()
    loaded = model.load(temp)
    require(loaded, 'model load failed')
    logits = boosters['binary'].predict(x,num_threads=9,raw_score=True)
    scale,offset = report['calibration']
    prob = np.where(x[:,0]>0,1/(1+np.exp(-(scale*logits+offset))),0.)
    points = np.where(x[:,0]>0,np.maximum(1000,boosters['regression'].predict(x,num_threads=9).round()),0.)
    indices = np.r_[np.arange(0,len(x),2000),np.flatnonzero(ron)[:1000]]
    for i in indices:
        a,b = model.predict(loaded,x[i].tolist())
        require(abs(a-prob[i]) < 1e-10 and b==points[i], 'conversion')
    report['checked_predictions'] = len(indices)
    weight = np.where(x[:,2],1.,np.minimum(.90,.18+.025*x[:,3]+.12*x[:,4]))
    old = .19*weight**1.6*(x[:,0].astype(float)/10000)**1.25
    old[x[:,0]==100] = 0.  # legacy rule treated a fourth orphan as safe
    actual = y.reshape(-1,3).sum(axis=1)
    def loss_rmse(p,cost):
        estimated = np.round((p*cost).reshape(-1,3).sum(axis=1))
        return float(np.sqrt(np.mean((estimated-actual)**2)))
    def metrics(p,cost):
        err = cost[ron]-y[ron]
        n = int(ron.sum())
        auc = (rankdata(p)[ron].sum()-n*(n+1)/2)/(n*(len(p)-n))
        result = dict(log_loss=float(-np.log(np.where(ron,p,1-p).clip(1e-15)).mean()),
                      brier=float(((p-ron)**2).mean()),auc=float(auc),
                      mean_prediction=float(p.mean()),observed=float(ron.mean()),
                      points_mae=float(abs(err).mean()),points_rmse=float(np.sqrt((err**2).mean())),
                      loss_rmse=loss_rmse(p,cost))
        print(result,flush=True)
        return result
    report['mean'] = metrics(np.full_like(y,report['base_prob']),np.full_like(y,report['base_points']))
    report['rule'] = metrics(old,x[:,1])
    report['model'] = metrics(prob,points)
    report['probability_only_loss_rmse'] = loss_rmse(prob,report['base_points'])
    report['bins'] = []
    edges = [0,.001,.005,.01,.02,.05,.1,1.01]
    for l,r in zip(edges,edges[1:]):
        group = (prob>=l)&(prob<r)
        if group.any():
            report['bins'].append([l,r,int(group.sum()),float(prob[group].mean()),float(ron[group].mean())])
    report['model_sha256'] = hashlib.sha256(encoded).hexdigest()
    (CACHE/'report.json').write_text(json.dumps(report,indent=2))
    require(all(report['model'][k]<report['rule'][k] for k in ('log_loss','brier','points_rmse','loss_rmse')), 'failed baseline')
    model.MODEL_PATH.write_bytes(encoded)
    Path('risk_report.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archives', type=Path, nargs='+')
    parser.add_argument('--workers',type=int,default=10)
    args = parser.parse_args()
    extract(args.archives,args.workers)
    train()
    evaluate()

