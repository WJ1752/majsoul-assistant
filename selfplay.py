"""Offline self-play. Simulator state is used by the referee only, never by Planner."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextvars import ContextVar
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from riichienv import RiichiEnv, GameRule, ActionType as T
from adaptive import Planner
from autoplay import Settings, decide
import mahjong_engine as eng
import risk_model as model

ROOT = Path('build-next/selfplay')
CODES = [eng.idx34_to_code(t//4) if t not in (16,52,88) else '0'+'mps'[t//36] for t in range(136)]
BUTTONS = {T.CHI:'chi', T.PON:'pon', T.RIICHI:'riichi', T.ANKAN:'kan', T.KAKAN:'kan',
           T.DAIMINKAN:'kan', T.KITA:'kita', T.PASS:'skip'}
ACTION_NAMES = frozenset(name for name in vars(T) if name.isupper())
# Stored after the public, per-opponent feature vector. No target is a model input.
META = ('turn','picked','sh','uk','score','eff','danger','exposure','value','loss','label')
_DUEL_CANDIDATE = ContextVar('duel_candidate', default=False)
_DUEL_STATS = ContextVar('duel_stats', default=None)
_DUEL_BASELINE_PATH = ContextVar('duel_baseline_path', default=None)
_DUEL_CANDIDATE_PATH = ContextVar('duel_candidate_path', default=None)
_NATIVE_LOAD = model.load


def _duel_load(*args, **kwargs):
    stats = _DUEL_STATS.get()
    candidate = _DUEL_CANDIDATE.get()
    players = kwargs.get('players', 4)
    if not candidate:
        path = _DUEL_BASELINE_PATH.get()
        if path is None and players != 3:
            if stats is not None:
                stats['baseline_model_loads'] += 1
            return _NATIVE_LOAD(*args, **kwargs)
        if path is None:
            if stats is not None:
                stats['rule_fallbacks'] += 1
            return None
    else:
        path = _DUEL_CANDIDATE_PATH.get() or (model.SANMA_PATH if players == 3 else model.MODEL_PATH)
    result = _NATIVE_LOAD(path, players=players)
    if result is None:
        raise ValueError(f'Invalid {players}-player model at {path}')
    if stats is not None and result is not None:
        stats['candidate_model_loads' if candidate else 'baseline_model_loads'] += 1
    return result


def uncalled_rivers(o, player_count):
    """Return rivers without only the exact tile IDs claimed into open melds."""
    rivers = [list(r) for r in o.discards]
    for groups in o.melds:
        for meld in groups:
            source = meld.from_who
            if not meld.opened or not 0 <= source < player_count:
                continue
            called = next((tile for tile in meld.tiles if tile in rivers[source]), None)
            if called is not None:
                rivers[source].remove(called)
    return rivers


def dealin_summary(events, seat):
    """Count discard-triggered losses once, combining simultaneous ron payouts."""
    count = points = 0
    index = 0
    while index < len(events):
        if events[index].get('type') != 'hora':
            index += 1
            continue
        end = index + 1
        while end < len(events) and events[end].get('type') == 'hora':
            end += 1
        claims = [event for event in events[index:end]
                  if event.get('target') == seat and event.get('actor') != seat]
        if claims:
            count += 1
            points += sum(-event['deltas'][seat] for event in claims)
        index = end
    return count, points


def board_view(o, kita, remaining):
    actor = o.player_id
    n = len(o.scores)
    order = [(actor+i)%n for i in range(n)]
    groups = o.melds
    rivers = uncalled_rivers(o, n)
    discards = o.discards
    called = [[CODES[t] for t in discards[p] if t not in rivers[p]] for p in order]
    ready = o.riichi_declared
    return eng.BoardState([CODES[t] for t in o.hand], [CODES[t] for t in o.dora_indicators],
        [[CODES[t] for t in rivers[p]] for p in order] + [[] for _ in range(4-n)],
        [[[CODES[t] for t in m.tiles] for m in groups[p]] for p in order] + [[] for _ in range(4-n)],
        [ready[p] for p in order]+[False]*(4-n), player_count=n, kita=[kita[p] for p in order]+[0]*(4-n),
        scores=[o.scores[p] for p in order], self_dealer=actor==o.oya, seat_wind='东南西北'[(actor-o.oya)%n],
        round_label='东南西北'[o.round_wind]+str(o.kyoku_index%n+1)+'局', wall_remaining=remaining,
        concealed_kans=[m.tiles[0]//4 for m in groups[actor] if not m.opened],
        called_discards=called+[[] for _ in range(4-n)], honba=o.honba, riichi_sticks=o.riichi_sticks)


def consequences(env, actor, action, n):
    # Each alternative starts from the same pre-discard state. Only settle
    # immediate legal ron responses, including double ron and furiten checks.
    branch = env.clone()
    claims = branch.step({actor:action})
    amounts = [0]*n
    replies = {}
    for p, obs in claims.items():
        for a in obs.legal_actions():
            if a.action_type == T.RON:
                replies[p] = a
                break
    if replies:
        for p, obs in claims.items():
            if p not in replies:
                replies[p] = next(a for a in obs.legal_actions() if a.action_type == T.PASS)
        branch.step(replies)
        for event in branch.mjai_log[::-1]:
            if event['type']=='dahai':
                break
            if event['type']=='hora' and event['target']==actor:
                amounts[(event['actor']-actor)%n] = -event['deltas'][actor]
        if not any(amounts):
            raise ValueError('Missing ron settlement')
    return amounts


def examples(env, actor, b, advice, legal, chosen, turn):
    n = b.player_count
    make = model.sanma_features if n==3 else model.features
    for c in advice.candidates:
        if c.code not in legal:
            continue
        outcome = consequences(env, actor, legal[c.code], n)
        for r in c.opponent_risks:
            p = r.seat
            pts = eng.estimated_ron_value(b,p,c.idx34,c.code.startswith('0'),advice.dora_tiles34) if r.danger else 0
            row = make(b,p,c.idx34,c.code.startswith('0'),advice.visible34,advice.dora_tiles34,r.danger,pts)
            yield row + (turn, int(c.code==chosen), c.route_shanten, c.route_ukeire, c.adaptive_score,
                         c.eff_score, c.danger, r.exposure, r.ron_points, c.deal_in_points, outcome[p])


def half_seat(n, seed):
    return seed % n


def half_aggression(n, seed, seat):
    return (-6, 0, 6, 10)[(seed//n + seat - half_seat(n, seed)) % 4]


def start_half(n, seed):
    """RiichiEnv initializes the round index from oya. Rotate agents, not oya."""
    env = RiichiEnv(game_mode=f'{n}p-red-half', seed=seed, rule=GameRule.default_mjsoul(),
                    validate_actions=True)
    obs = env.reset(seed=seed, oya=0)
    opening = next(e for e in env.mjai_log if e['type'] == 'start_kyoku')
    if (opening['bakaze'], opening['kyoku'], opening['oya'], opening['honba']) != ('E', 1, 0, 0):
        raise ValueError(f'Invalid opening hand for seed {seed}')
    return env, obs


def _play(job, duel_stats, *, policy=None, collect=None, opponent=None, sessions=None,
          training_hook=None):
    n, seed, out = job[:3]
    candidate_seat = job[3] if len(job) > 3 else None
    duel_seat = job[4] if len(job) > 4 else candidate_seat
    if sessions is not None:
        if policy is None or not set(sessions).issubset(range(n)):
            raise ValueError('External seats require a half game and valid seat numbers')
    if policy is not None:
        env, obs = start_half(n, seed)
    else:
        env = RiichiEnv(game_mode=f'{n}p-red-single', seed=seed, rule=GameRule.default_mjsoul(),
                        validate_actions=True)
        obs = env.reset(seed=seed, oya=seed%n)
    planners = []
    for p in range(n):
        active = policy if p == candidate_seat else opponent
        aggression = half_aggression(n, seed, p) if policy is not None else (-6,0,6,10)[(seed//n+p)%4]
        planners.append(Planner(aggression=aggression, policies={n:active} if active else None))
    hand_key = None
    pending = ['']*n
    previous = [None]*n
    rows = []
    stats = Counter()
    trace = []
    for turn in range(12000 if policy is not None else 240):
        if env.done():
            break
        actions = {}
        for p,o in obs.items():
            if sessions and p in sessions:
                # Send the full personal stream, even when there is just one legal action.
                actions[p] = sessions[p].act(o)
                if training_hook is not None:
                    training_hook(env, p, sessions[p])
                stats[f'session_seat_{p}'] += 1
                continue
            key = o.round_wind, o.kyoku_index, o.honba
            if key != hand_key:
                if hand_key is not None:
                    for planner in planners:
                        planner.reset_round()
                    pending, previous = ['']*n, [None]*n
                hand_key = key
            aa = o.legal_actions()
            win = next((a for a in aa if a.action_type in (T.RON,T.TSUMO)),None)
            if win or len(aa)==1:
                actions[p] = win or aa[0]
                previous[p] = None
                pending[p] = ''
                continue
            legal = {CODES[a.tile]:a for a in aa if a.action_type==T.DISCARD}
            if pending[p]:
                actions[p] = legal[pending[p]]
                pending[p] = ''
                continue
            b = board_view(o, list(map(len,env.kita_tiles)), max(0,len(env.wall)-14))
            if policy is not None:
                b.rounds_to_all_last = max(0, (2-o.round_wind)*n-1-o.kyoku_index%n)
            token = _DUEL_CANDIDATE.set(candidate_seat == p)
            try:
                planner = planners[p]
                planner.observe(b)
                advice = eng.recommend_discards(b)
                planner.apply(b,advice,-1)  # identical static policy, no clock-dependent sampling
                if collect is not None and len(legal) > 1 and not b.riichi[0]:
                    collect(env, p, b, advice, legal)
                if planner.policy_applied and len(legal) > 1:
                    stats['policy_turns' if p == candidate_seat else 'opponent_turns'] += 1
                    stats[f'policy_seat_{p}'] += 1
                prompts = {BUTTONS[a.action_type] for a in aa if a.action_type in BUTTONS}
                offered = CODES[o.last_discard] if not legal and o.last_discard is not None else ''
                d = decide(b,advice,prompts,Settings(),offered,previous[p],planner=planner)
            finally:
                _DUEL_CANDIDATE.reset(token)
            previous[p] = None
            chosen = None
            if d and d.kind not in ('discard','skip'):
                for a in aa:
                    if BUTTONS.get(a.action_type)!=d.kind:
                        continue
                    if d.kind in ('chi','pon') and sorted(CODES[t] for t in a.consume_tiles)!=sorted(d.consume):
                        continue
                    if d.kind=='kan' and a.tile is not None and a.tile//4!=eng.code_to_34(d.consume[0]):
                        continue
                    chosen = a
                    if d.kind=='riichi':
                        pending[p] = d.tile
                    if d.kind in ('chi','pon'):
                        previous[p] = d
                    break
            if legal:
                tile = d.tile if d and d.tile in legal else next(c.code for c in sorted(advice.candidates,
                         key=lambda c:(c.adaptive_score,c.eff_score,-c.danger),reverse=True) if c.code in legal)
                if chosen is None:
                    chosen = legal[tile]
                if out and chosen.action_type in (T.DISCARD,T.RIICHI) and len(legal)>1:
                    rows.extend(examples(env,p,b,advice,legal,tile,turn))
            actions[p] = chosen or next(a for a in aa if a.action_type==T.PASS)
        if duel_seat is not None and duel_seat in actions:
            a = actions[duel_seat]
            trace.append((turn, str(a.action_type).split('.')[-1], a.tile,
                          tuple(a.consume_tiles or ())))
        stats.update(str(a.action_type).split('.')[-1] for a in actions.values())
        obs = env.step(actions)
    if not env.done():
        raise ValueError((seed,env.last_error))
    if out:
        path = Path(out)/f'{seed}.npz'
        with path.with_suffix('.tmp').open('wb') as stream:
            width = len(model.SANMA_FEATURES if n == 3 else model.FEATURES) + len(META)
            data = np.asarray(rows,dtype='float32').reshape(-1, width)
            np.savez_compressed(stream,rows=data,stats=json.dumps(stats))
        path.with_suffix('.tmp').replace(path)
    stats['final_scores'] = env.scores()
    if policy is not None:
        stats['ranks'] = env.ranks()
        stats['hands'] = sum(e.get('type') == 'start_kyoku' for e in env.mjai_log)
        if sessions:
            events = env.mjai_log
            stats['losses'] = [dealin_summary(events, p) for p in range(n)]
            stats['wins'] = [sum(e.get('type') == 'hora' and e['actor'] == p for e in events)
                             for p in range(n)]
            if training_hook is not None:
                stats['starts'] = [e['scores'] for e in events if e['type'] == 'start_kyoku']
    stats['duel_trace'] = trace
    if duel_seat is not None:
        horas = [event for event in env.mjai_log if event.get('type') == 'hora']
        stats['duel_wins'] = sum(event.get('actor') == duel_seat for event in horas)
        stats['duel_dealins'], stats['duel_deal_in_points'] = dealin_summary(
            env.mjai_log, duel_seat)
    return stats


def action_counts(stats):
    return Counter({key: value for key, value in stats.items()
                    if key in ACTION_NAMES and isinstance(value, (int, float))})


def play(job):
    duel_stats = Counter()
    token = _DUEL_STATS.set(duel_stats)
    baseline_path = job[5] if len(job) > 6 else None
    candidate_path = job[6] if len(job) > 6 else None
    baseline_token = _DUEL_BASELINE_PATH.set(Path(baseline_path) if baseline_path else None)
    candidate_token = _DUEL_CANDIDATE_PATH.set(Path(candidate_path) if candidate_path else None)
    native_load = model.load
    model.load = _duel_load
    try:
        result = _play(job, duel_stats)
        result['duel_candidate_model_loads'] = duel_stats['candidate_model_loads']
        result['duel_baseline_model_loads'] = duel_stats['baseline_model_loads']
        result['duel_rule_fallbacks'] = duel_stats['rule_fallbacks']
        return result
    finally:
        model.load = native_load
        _DUEL_BASELINE_PATH.reset(baseline_token)
        _DUEL_CANDIDATE_PATH.reset(candidate_token)
        _DUEL_STATS.reset(token)


def duel(n, start, count, workers=8, baseline_model=None, candidate_model=None, report_path=None):
    if n not in (3, 4):
        raise ValueError('self-play duel supports three or four players')
    if n == 4 and baseline_model is None:
        baseline_model = model.MODEL_PATH
    candidate_model = candidate_model or (model.SANMA_PATH if n == 3 else model.MODEL_PATH)
    if count < 2 or workers < 1:
        raise ValueError('a duel needs at least two seed pairs and one worker')
    for path in (baseline_model, candidate_model):
        if path is not None and _NATIVE_LOAD(Path(path), players=n) is None:
            raise ValueError(f'Invalid {n}-player model at {path}')
    jobs = []
    for seed in range(start, start+count):
        target = (seed + seed//n) % n
        jobs.extend([(n,seed,None,None,target,baseline_model,candidate_model),
                     (n,seed,None,target,target,baseline_model,candidate_model)])
    results = []
    with ProcessPoolExecutor(workers) as pool:
        for i, result in enumerate(pool.map(play,jobs,buffersize=workers*2),1):
            seed, candidate_seat, target = jobs[i-1][1], jobs[i-1][3], jobs[i-1][4]
            score = result['final_scores'][target] - (35000 if n == 3 else 25000)
            results.append({'seed':seed,'target':target,'candidate':candidate_seat is not None,
                            'score':score,'wins':result.get('duel_wins',0),
                            'dealins':result.get('duel_dealins',0),
                            'deal_in_points':result.get('duel_deal_in_points',0),
                            'candidate_model_loads':result['duel_candidate_model_loads'],
                            'baseline_model_loads':result['duel_baseline_model_loads'],
                            'rule_fallbacks':result['duel_rule_fallbacks'],
                            'trace':result['duel_trace']})
            if i%20==0 or i==len(jobs): print(i,len(jobs),flush=True)
    paired = [results[i+1]['score']-results[i]['score'] for i in range(0,len(results),2)]
    base_runs = results[::2]
    candidate_runs = results[1::2]
    if any(r['candidate_model_loads'] for r in base_runs):
        raise RuntimeError('Baseline unexpectedly loaded the candidate model')
    if baseline_model is None and any(r['baseline_model_loads'] for r in candidate_runs):
        raise RuntimeError('Candidate run unexpectedly loaded a baseline model')
    if baseline_model is not None and not any(r['baseline_model_loads'] for r in candidate_runs):
        raise RuntimeError('Candidate run never loaded the baseline model for other seats')
    if not any(r['candidate_model_loads'] for r in candidate_runs):
        raise RuntimeError('Candidate model was never used')
    if baseline_model is None and not any(r['rule_fallbacks'] for r in base_runs):
        raise RuntimeError('Baseline rule fallback was never exercised')
    if baseline_model is not None and not any(r['baseline_model_loads'] for r in base_runs):
        raise RuntimeError('Baseline model was never loaded')
    mean=float(np.mean(paired))
    sd=float(np.std(paired,ddof=1)) if count>1 else 0.
    se=sd/np.sqrt(count) if count else 0.
    trace_diffs=[]
    first_divergences=[]
    for base,candidate in zip(base_runs,candidate_runs):
        a,b=base['trace'],candidate['trace']
        changes=sum(x!=y for x,y in zip(a,b))+abs(len(a)-len(b))
        trace_diffs.append(changes)
        first_divergences.append(next((i for i,(x,y) in enumerate(zip(a,b)) if x!=y),min(len(a),len(b))))
    def mean_metric(runs,key):
        return float(np.mean([r[key] for r in runs])) if runs else 0.
    pair_rows=[{'seed':b['seed'],'target_seat':b['target'],'baseline_score':b['score'],
                'candidate_score':c['score'],'score_delta':c['score']-b['score'],
                'baseline_wins':b['wins'],'candidate_wins':c['wins'],
                'baseline_dealins':b['dealins'],'candidate_dealins':c['dealins'],
                'baseline_deal_in_points':b['deal_in_points'],
                'candidate_deal_in_points':c['deal_in_points'],
                'first_trace_divergence':d,'different_trace_actions':t}
               for b,c,d,t in zip(base_runs,candidate_runs,first_divergences,trace_diffs)]
    report = {'players':n,'seeds':[start,start+count],'pairs':count,
              'candidate_model_sha256':hashlib.sha256(Path(candidate_model).read_bytes()).hexdigest(),
              'baseline_model_sha256':hashlib.sha256(Path(baseline_model).read_bytes()).hexdigest() if baseline_model else None,
              'mean_candidate_score':mean_metric(candidate_runs,'score'),
              'mean_baseline_score':mean_metric(base_runs,'score'),
              'paired_mean':mean,
              'paired_sd':sd,
              'paired_ci95':[float(mean-1.96*se),float(mean+1.96*se)],
              'candidate_win_events_per_game':mean_metric(candidate_runs,'wins'),
              'baseline_win_events_per_game':mean_metric(base_runs,'wins'),
              'candidate_dealins_per_game':mean_metric(candidate_runs,'dealins'),
              'baseline_dealins_per_game':mean_metric(base_runs,'dealins'),
              'candidate_deal_in_points_per_game':mean_metric(candidate_runs,'deal_in_points'),
              'baseline_deal_in_points_per_game':mean_metric(base_runs,'deal_in_points'),
              'candidate_model_loads_per_game':mean_metric(candidate_runs,'candidate_model_loads'),
              'baseline_model_loads_per_game':mean_metric(base_runs,'baseline_model_loads'),
              'baseline_rule_fallbacks_per_game':mean_metric(base_runs,'rule_fallbacks'),
              'mean_different_trace_actions':float(np.mean(trace_diffs)),
              'trace_diverged_pairs':sum(changes > 0 for changes in trace_diffs),
              'wins':sum(x>0 for x in paired),'ties':sum(x==0 for x in paired),
              'losses':sum(x<0 for x in paired),'pair_results':pair_rows,
              'policy':'static scoring with aggression -6, 0, 6, 10 rotated by seed and seat',
              'interpretation':'paired single-hand simulator outcomes; normal-approximation CI over seed pairs; trace changes after first divergence are trajectory-level'}
    out = Path(report_path) if report_path else ROOT/f'duel{n}.json'
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(report,indent=2),encoding='utf8')
    print(json.dumps({k:v for k,v in report.items() if k!='pair_results'}),flush=True)
    return report


def generate(n, start, count, workers, name):
    folder = ROOT/name
    folder.mkdir(parents=True,exist_ok=True)
    jobs = [(n,i,folder) for i in range(start,start+count) if not (folder/f'{i}.npz').exists()]
    action_totals = Counter()
    rows = positive_labels = completed = 0
    start_time = time.monotonic()
    with ProcessPoolExecutor(workers) as pool:
        for i,stats in enumerate(pool.map(play,jobs,buffersize=workers*2),1):
            completed += 1
            action_totals.update(action_counts(stats))
            with np.load(folder/f'{jobs[i-1][1]}.npz') as sample:
                labels = sample['rows'][:, -1]
            rows += len(labels)
            positive_labels += int(np.count_nonzero(labels > 0))
            if i%50==0 or i==len(jobs):
                print({'games':completed,'seconds':round(time.monotonic()-start_time,2),
                       'rows':rows,'ron_labels':positive_labels,
                       'actions':dict(action_totals)}, flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--duel',action='store_true')
    parser.add_argument('--baseline-model',type=Path,help='model used for baseline seats')
    parser.add_argument('--candidate-model',type=Path,help='model used only for the candidate seat')
    parser.add_argument('--report',type=Path,help='write duel report to this path')
    parser.add_argument('players',type=int,choices=(3,4))
    parser.add_argument('seed',type=int)
    parser.add_argument('count',type=int)
    parser.add_argument('folder',nargs='?',default='data3')
    parser.add_argument('--workers',type=int,default=8)
    args=parser.parse_args()
    if args.duel: duel(args.players,args.seed,args.count,args.workers,args.baseline_model,args.candidate_model,args.report)
    else: generate(args.players,args.seed,args.count,args.workers,args.folder)
