"""Audit the registered desktop matches and create a manifest for the two actors."""
import argparse
import csv
import json
from math import isfinite
from pathlib import Path

from arena import actor_files, digest, model_path, parse, write_json
from benchmark_policy import wilson
from league_report import audit, rate_verdict, replay_result, TARGETS
from local_models import validate_evidence
from prepare_arena import MORTAL_HASH, WEIGHTS
from screen_actor import ACTORS, verified_path


# The schedules are fixed before model selection. Each starts with East 1.
SELF_PLAY = {3:(3200000,510), 4:(3100000,512)}
MATCHES = {3:(4200000,1536,'hakugin'), 4:(4100000,1536,'mortal')}
CROSS = (4300000,256,'s42')
VISION_FILES = ('board_recognizer.py', 'action_recognizer.py', 'table_context.py',
                'autoplay_session.py', 'match_state.py', 'main_app.py')


def settlement_files():
    return {name: digest(Path(name)) for name in ('settlement.py', 'assets/settlement.npz', 'dashboard.py',
            'learning_view.py', 'local_coach.py', 'local_models.py', 'atomic_json.py')}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def validate_match(result, n, registered, path, *, installed=False):
    s = result['schedule']
    kind, _, candidate = parse(s['candidate'])
    start, count, rival = registered
    # Grading always requires the exact tested file. A certified directory can
    # later be installed under models/actors, with the same filename and digest.
    require(kind == 'actor' and candidate and (candidate.resolve() == path.resolve()
            or installed and candidate.name == path.name) and s['players'] == n
            and (s['start'],s['count'],s['rivals']) == (start,count,[rival])
            and s['inference'] == 'native-visible' and s['device'] == 'cpu' and not s['explore']
            and s['files'][str(candidate)] == digest(path)
            and s['files'][str(model_path(rival,n))] != digest(path), 'Wrong actor or match schedule')
    require(result['count'] == count and set(result['by_seat']) == set(map(str, range(n)))
            and all(row['count'] == count//n for row in result['by_seat'].values())
            and sum(row['firsts'] for row in result['by_seat'].values()) == result['firsts']
            and sum(result['placements'].values()) == count
            and result['target']['inferences'] > 0 and result['opponents']['inferences'] > 0
            and not result['target'].get('ranked_fallbacks'), 'Incomplete match results')
    firsts = result['firsts']
    placements = {int(k):v for k,v in result['placements'].items()}
    require(0 <= firsts <= count and firsts == placements.get(1,0)
            and result['first_rate'] == firsts/count
            and result['first_rate_ci95'] == wilson(firsts,count), 'Inconsistent first-place rate')
    return rate_verdict(result, n)


def validate_runtime(schedule, vision=None):
    """The simulator supplies BoardState directly, bypassing capture and desktop interaction."""
    recorded = schedule['files']
    current = actor_files()
    if vision is not None:
        # Bind both versions explicitly. Do not let the manifest select which
        # files may differ, or change the evidence for the scheduled matches.
        expected = {name: dict(assessment_sha256=recorded[name], desktop_sha256=current.pop(name))
                    for name in VISION_FILES}
        require(vision == expected, 'Changed desktop vision code or assessment baseline')
    require(current.items() <= recorded.items(), 'Changed desktop inference code')


def validate_release(result, training, n, path, *, vision=None, installed=False):
    checks = validate_match(result, n, MATCHES[n], path, installed=installed)
    validate_runtime(result['schedule'], vision)
    require(all(result[k] == v for k,v in checks.items()) and checks['point_estimate_pass']
            and checks['lower_bound_pass'], f'{n}p below {TARGETS[n]:.0%} offline gate')
    source = training['source']['schedule']
    train, holdout = (training['splits'][k] for k in ('train','validation'))
    heads = {f'actor.readout.{name}.{param}' for name in ('tile','global') for param in ('weight','bias')}
    if 'local_evaluation' in training:
        validate_evidence(n, digest(path), training, training['local_evaluation'])
        stage = training['stage']
        if stage == 3:
            heads.update(f'actor.blocks.5.post_ffn.{name}.weight' for name in ('up','down'))
            require(training['objective'] == 'pair_policy_gradient_with_kl'
                    and all(isfinite(v['train']['policy_gain']) for v in training['history']),
                    'Missing encoder training evidence')
        prior = training['replay']
        require(len(prior) <= int(stage >= 2), 'Unexpected replay data')
        for item in prior:
            replay = item['source']['schedule']
            require(replay['players'] == n and 10_000_000 <= replay['start']
                    and replay['start']+replay['count'] <= source['start']
                    and item['source']['frozen_sha256'] == training['source']['frozen_sha256'],
                    'Overlapping or incompatible replay evidence')
    else:
        require((source['start'],source['count']) == SELF_PLAY[n]
                and source['teacher_sha256'] == WEIGHTS[f'riichi-{n}p-2612.safetensors'],
                'Unexpected reference training schedule')
    history = training['history']
    require(set(training['changed_parameters']) == heads
            and train['games'] + holdout['games'] == source['count']
            and holdout['games'] == len(set(training['validation_seeds'])) == source['count']//8
            and train['records'] + holdout['records'] == training['matches']['records']
            and history and all(isfinite(row['validation']['kl'])
                and row['validation']['decisions'] == holdout['decisions'] > 0 for row in history)
            and training['selected_epoch'] == min(history, key=lambda row:row['validation']['kl'])['epoch'],
            'Incomplete training or validation records')
    require(source['players'] == n
            and source['teacher_sha256'] != digest(path) and training['model_sha256'] == digest(path)
            and result['model_sha256'] == digest(path) and training['matches']['games'] == source['count']
            and all(v > 0 for v in training['changed_parameters'].values())
            and train['explored'] > 0 and train['sampled_second'] > 0
            and result['live_status'] == 'pending', 'Mismatched model, training or evaluation records')
    if n == 4:
        validate_match(result['cross_check'], n, CROSS, path, installed=installed)
        validate_runtime(result['cross_check']['schedule'], vision)
        replay = result['throne_replay']
        require(replay['completed'] == replay['requested'] == 256 and not replay['errors']
                and not replay['illegal'] and not replay['illegal_candidates']
                and replay['metrics']['discard']['count'] > 0, 'Incomplete four-player throne replay')


def entry(n, folder, *, vision=None, installed=False):
    path = folder/f'actor{n}.safetensors'
    train = folder/f'training{n}.json'
    report = folder/f'assessment{n}.json'
    validate_release(json.loads(report.read_bytes()), json.loads(train.read_bytes()), n, path,
                     vision=vision, installed=installed)
    return dict(sha256=digest(path), training_sha256=digest(train), assessment_sha256=digest(report))


def verify_actors(folder=ACTORS):
    manifest = json.loads((folder/'manifest.json').read_bytes())
    require(manifest.get('settlement') == settlement_files(), 'Changed desktop settlement files')
    require(digest(folder/'MODEL-LICENSE.txt') == WEIGHTS['MODEL-LICENSE.txt'],
            'Missing or changed Miai Model License')
    for n in (3,4):
        verified_path(n, folder)
        expected = entry(n, folder, vision=manifest.get('vision'), installed=folder.resolve() == ACTORS.resolve())
        require(manifest['actors'][str(n)] == expected, 'Changed release evidence')


def grade(folder, path, n, registered):
    from hakugin_opponent import SHA256
    from mortal_opponent import S42Opponent
    result, games = audit(folder)
    s = result['schedule']
    expected = {'hakugin':SHA256, 's42':S42Opponent.SHA256, 'mortal':MORTAL_HASH}
    rival = registered[2]
    require(s['files'][str(model_path(rival,n))] == expected[rival], 'Unexpected opponent model')
    validate_runtime(s)
    result.update(validate_match(result, n, registered, path))
    return result, games


def certify(args):
    folder = args.actors
    entries, records = {}, []
    for n in (3,4):
        path = folder/f'actor{n}.safetensors'
        result, matches = grade(args.sanma if n == 3 else args.yonma, path, n, MATCHES[n])
        result.update(model_sha256=digest(path), live_status='pending', throne_replay=None)
        records.append((n,MATCHES[n][2],matches))
        if n == 4:
            result['cross_check'], other = grade(args.cross, path, n, CROSS)
            records.append((n,CROSS[2],other))
            result['throne_replay'] = replay_result(args.replay, 256, n, 'actor', 'A', None, actor_path=path)
        write_json(folder/f'assessment{n}.json', result)
        print(n, result['firsts'], result['count'], result['first_rate'], result['first_rate_ci95'])
        entries[str(n)] = entry(n, folder)
    with args.csv.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['人数','对手','种子','初始座位(0为东)','局数','终局顺位','终局点数',
                         '和牌局数','放铳局数','推理次数','权重SHA256'])
        for n, rival, games in records:
            for seed, g in games.items():
                seat = g['seat']
                writer.writerow([n,rival,seed,seat,g['hands'],g['place'],g['scores'][seat],
                                 g['wins'],g['dealins'],g['stats'][seat]['inferences'],entries[str(n)]['sha256']])
    write_json(folder/'manifest.json', dict(version=1, actors=entries, settlement=settlement_files()))
    verify_actors(folder)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--actors', type=Path, default=ACTORS)
    for arg in ('sanma','yonma','cross','replay','csv'):
        parser.add_argument('--'+arg, type=Path, required=True)
    certify(parser.parse_args())
