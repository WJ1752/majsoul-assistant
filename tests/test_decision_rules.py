"""Offline checks of the distance, scoring, forecast and final action together."""
import re
from random import Random
import unittest
from unittest.mock import patch

from adaptive import Match, Planner, forecast
from autoplay import Action, Settings, counts, decide, offered_tile, valid_hand
from mahjong_engine import BoardState, calc_shanten, code_to_34, is_agari, recommend_discards, winning_tiles


def tiles(text):
    return [digit + suit for digits, suit in re.findall(r'(\d+)([mpsz])', text) for digit in digits]


def position(hand, *groups, **kwargs):
    board = BoardState(tiles(hand), **kwargs)
    board.melds[0] = [tiles(group) for group in groups]
    assert valid_hand(board)
    return board


def candidate(advice, code):
    return next(c for c in advice.candidates if c.code == code)


def check_distance(samples):
    rng = Random(7231)
    ready = 0
    for players in (3, 4):
        kinds = [i for i in range(34) if players == 4 or not 1 <= i <= 7]
        runs = [(i, i+1, i+2) for i in kinds if i < 27 and i % 9 < 7 and i+1 in kinds]
        melds = runs + [(i,)*3 for i in kinds]
        for _ in range(samples):
            fixed = [0]*34
            hand = [0]*34
            num = rng.randrange(5)
            for j in range(4):
                while True:
                    group = rng.choice(melds)
                    if j < num and group[0] == group[2] and rng.randrange(2):
                        group += group[:1]
                    if all(hand[i] + fixed[i] + group.count(i) <= 4 for i in group):
                        break
                for i in group:
                    (fixed if j < num else hand)[i] += 1
            pair = rng.choice([i for i in kinds if hand[i] + fixed[i] <= 2])
            hand[pair] += 2
            assert calc_shanten(hand, num, fixed, players) == -1
            for j in range(rng.randrange(1, 5)):
                if j:
                    hand[rng.choice([i for i in kinds if hand[i]+fixed[i] < 4])] += 1
                hand[rng.choice([i for i in kinds if hand[i]])] -= 1
            # Independently try every physically possible tile, even isolated ones.
            waits = set()
            for i in kinds:
                if hand[i] + fixed[i] < 4:
                    hand[i] += 1
                    if is_agari(hand, num):
                        waits.add(i)
                    hand[i] -= 1
            assert winning_tiles(hand, num, players, fixed) == waits, (hand, fixed)
            assert (calc_shanten(hand, num, fixed, players) == 0) == bool(waits), (hand, fixed)
            ready += bool(waits)
    return ready


class DecisionRules(unittest.TestCase):
    def test_distance_matches_exhaustive_completions(self):
        self.assertTrue(0 < check_distance(150) < 300)

    def test_no_fifth_tile_including_fixed_groups_and_extractions(self):
        for b in (position('123m456p789s5555z'), position('123m456p789s5z', '555z'),
                  position('123p456p789s4z', '111m', player_count=3, kita=[3,0,0,0])):
            self.assertEqual(recommend_discards(b).current_shanten, 1)
            self.assertFalse(winning_tiles(counts(b.hand), len(b.melds[0]), b.player_count, b.fixed_counts()))

    def test_open_waits_score_each_tile_but_furiten_checks_all_shapes(self):
        b = position('345678p2355s1z', '234m', dora_indicators=['9s'], wall_remaining=7)
        b.rivers[0] = ['1s']
        a = recommend_discards(b)
        c = candidate(a, '1z')
        self.assertEqual(c.ukeire_tiles, [(code_to_34('4s'), 4)])
        self.assertTrue(c.furiten)
        self.assertIn('断幺九', c.yaku_tags)
        with patch('adaptive.Random') as rng:
            rng.return_value.sample.side_effect = [[code_to_34(t)] for t in ('1s', '4s')]
            forecast(b, a, float('inf'), samples=2)
        self.assertEqual(c.complete_samples, 1)
        b.hand.pop()
        self.assertEqual(recommend_discards(b).current_ukeire, 4)

    def test_forecast_excludes_last_copy_consumed_by_the_sample(self):
        for copies, expected in [(2, 0), (1, 1)]:
            b = position('456m12z', '555z', '111p', '999s', wall_remaining=7)
            b.rivers[1] = ['1z'] * 3 + ['5m'] * copies
            a = recommend_discards(b)
            with patch('adaptive.Random') as rng:
                rng.return_value.sample.return_value = [code_to_34('5m')]
                forecast(b, a, float('inf'), samples=1)
            self.assertEqual(candidate(a, '2z').tenpai_samples, expected)

    def test_no_possible_pair_keeps_unreachable_distance(self):
        from mahjong_engine import _route_distance
        self.assertEqual(_route_distance([0]*34, [4]*34, 0, ((), (), True, False)), 99)

    def test_half_flush_and_straight_are_valid_open_routes(self):
        b = position('456789p22z34p1s', '123p')
        c = candidate(recommend_discards(b), '1s')
        self.assertGreater(c.ukeire, 0)
        self.assertTrue({'一气通贯', '混一色'}.issubset(c.yaku_tags))

    def test_menzen_depends_on_quad_type(self):
        b = position('123p45623s55z7z', '1111m', concealed_kans=[0])
        a = recommend_discards(b)
        self.assertTrue(a.can_riichi)
        self.assertEqual(decide(b, a, {'riichi', 'skip'}, Settings()), Action('riichi', '7z'))
        b.concealed_kans.clear()
        self.assertFalse(recommend_discards(b).can_riichi)

    def test_defensive_discard_survives_riichi_prompt(self):
        b = position('1235m234p23456s55z', riichi=[False, True, False, False],
                     dora_indicators=['4m'], scores=[49000,21000,17000,12000], rounds_to_all_last=0,
                     seat_wind='北', round_label='南四局', self_dealer=False, wall_remaining=34)
        b.rivers = list(map(tiles, ['9m89p7z4z98s6m', '1m9p67z9m12s9s3z', '1m8p11z9m12s8s3z', '1m89p7z4z73s6m3z']))
        a = recommend_discards(b)
        self.assertTrue(a.can_riichi)
        for aggression in (-10, 0):
            Planner(aggression=aggression).apply(b, a, float('inf'))
            self.assertEqual(decide(b, a, {'riichi', 'skip'}, Settings()), Action('skip'))
            self.assertEqual(decide(b, a, set(), Settings()), Action('discard', '1m'))

    def test_no_kita_or_unnecessary_riichi_on_yakuman(self):
        b = position('19m19p129s1234567z', player_count=3)
        a = recommend_discards(b)
        c = candidate(a, '2s')
        self.assertEqual(c.ukeire, 39)
        self.assertIn('国士无双十三面', c.yaku_tags)
        self.assertGreaterEqual(c.est_points, 32000)
        self.assertEqual(decide(b, a, {'kita', 'riichi', 'skip'}, Settings()), Action('skip'))
        self.assertEqual(decide(b, a, set(), Settings()), Action('discard', '2s'))

    def test_daiminkan_competes_with_existing_wait(self):
        b = position('11123m123p45679s')
        b.rivers[3] = ['1m']
        buttons = {'chi', 'pon', 'kan', 'skip'}
        for b.riichi[1] in (True, False):
            a = recommend_discards(b)
            self.assertEqual((a.current_shanten, a.current_ukeire), (0, 4))
            self.assertEqual(decide(b, a, buttons, Settings(), offered_tile(b, buttons)), Action('skip'))

    def test_passed_tiles_only_count_for_observed_riichi(self):
        b = position('1235m234p23456s55z', round_label='东一局')
        planner = Planner()
        b.riichi[1] = True
        b.rivers[1] = ['7z']
        b.rivers[2] = ['2m']
        planner.observe(b)
        b.rivers[2].append('0m')
        b.riichi[3] = True
        planner.observe(b)
        a = recommend_discards(b)
        self.assertGreater(candidate(a, '2m').opponent_risks[0].danger, 0)
        first, _, third = candidate(a, '5m').opponent_risks
        self.assertEqual(first.loss, 0)
        self.assertGreater(third.loss, 0)
        b.rivers[2].clear()
        planner.observe(b)
        self.assertFalse(any(b.post_riichi_safe))
        b.rivers[2].append('5m')
        planner.observe(b)
        self.assertFalse(any(b.post_riichi_safe))
        b.round_label = '东二局'
        planner.observe(b)
        self.assertFalse(any(b.post_riichi_safe))

    def test_position_pressure_distinguishes_second_from_last(self):
        self.assertGreater(Match((26000, 40000, 25000, 9000), 0).pressure(4)[0], 0)
        self.assertLess(Match((19000, 40000, 21000, 20000), 0).pressure(4)[0], 0)

    def test_dora_kan_requires_a_competitive_yaku_route(self):
        b = position('2589m145p278s333z', dora_indicators=['2z'], seat_wind='北', round_label='东4局',
                     wall_remaining=63, rivers=list(map(tiles, ['26z','1s3z','1z','91m'])))
        b.melds[3] = [tiles('555z')]
        buttons = {'pon', 'kan', 'skip'}
        for wind, action in [('北', 'skip'), ('西', 'kan')]:
            b.seat_wind = wind
            for aggression in (-10, 0, 10):
                a = recommend_discards(b)
                Planner(aggression=aggression).apply(b, a, -1)
                self.assertEqual(decide(b, a, buttons, Settings(), '3z').kind, action)

    def test_dora_only_open_hand_needs_restructuring(self):
        b = position('45789m45p2789s', '3333z', dora_indicators=['2z', '3m'], seat_wind='北',
                     round_label='东4局', wall_remaining=39,
                     rivers=list(map(tiles, ['26z1p2m4z1p2s','1s1z9p3s998p','167z91s2p4z','91m8s1z2m7s4z2s'])))
        b.melds[1], b.melds[3] = [tiles('234p')], [tiles('555z')]
        c = candidate(recommend_discards(b), '2s')
        self.assertEqual((c.shanten, c.ukeire, c.est_points, c.route_shanten, c.route_ukeire), (1,0,0,3,22))
        b.seat_wind = '西'
        self.assertEqual(candidate(recommend_discards(b), '2s').ukeire, 25)

    def test_no_implicit_red_five_in_quad(self):
        for group, reds in [('5555m', 0), ('0555m', 1)]:
            b = position('123p456s77z', group, '666z')
            from hand_rules import Rules
            value = Rules.from_board(b).score(tuple(counts(b.hand[:-1])), code_to_34('7z'))
            self.assertEqual(value.han, 1 + reds)
