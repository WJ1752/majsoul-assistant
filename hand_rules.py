"""Ordinary hand scoring. Situational wins still require the game's prompt."""
from dataclasses import dataclass
from functools import lru_cache

from mahjong.hand_calculating.hand import HandCalculator
from mahjong.hand_calculating.hand_config import HandConfig, OptionalRules
from mahjong.meld import Meld
from mahjong.hand_calculating.scores import ScoresCalculator


_YAKU = {
    'tanyao': '断幺九', 'tsumo': '门前清自摸和', 'riichi': '立直', 'pinfu': '平和',
    'iipeiko': '一杯口', 'ryanpeiko': '二杯口', 'sanshoku': '三色同顺', 'ittsu': '一气通贯',
    'toitoi': '对对和', 'sanankou': '三暗刻', 'sankantsu': '三杠子', 'shosangen': '小三元',
    'chiitoitsu': '七对子', 'honitsu': '混一色', 'chinitsu': '清一色', 'honroto': '混老头',
    'sanshoku_douko': '三色同刻', 'chantai': '混全带幺九', 'junchan': '纯全带幺九',
    'kokushi': '国士无双', 'daburu_kokushi': '国士无双十三面', 'suuankou': '四暗刻',
    'suuankou_tanki': '四暗刻单骑', 'daisangen': '大三元', 'daisuushi': '大四喜',
    'shosuushi': '小四喜', 'tsuisou': '字一色', 'ryuisou': '绿一色', 'suukantsu': '四杠子',
    'chinroto': '清老头', 'chuuren_poutou': '九莲宝灯', 'daburu_chuuren_poutou': '纯正九莲宝灯',
    'aka_dora': '赤宝牌', 'dora': '宝牌', 'haitei': '海底摸月', 'rinshan': '岭上开花',
}


@dataclass(frozen=True)
class Value:
    points: int = 0
    han: int = 0
    fu: int = 0
    tags: tuple = ()


def _wind(label):
    return 27 + '东南西北'.index(label) if label and label in '东南西北' else None


@dataclass(frozen=True)
class Rules:
    groups: tuple
    reds: tuple
    indicators: tuple
    norths: int
    sanma: bool
    seat: int | None
    round_wind: int | None
    riichi: bool = False
    honba: int = 0
    riichi_sticks: int = 0

    @classmethod
    def from_board(cls, board, discard=''):
        from mahjong_engine import code_to_34, is_aka5
        groups = tuple((tuple(sorted(map(code_to_34, g))),
                        len(g) == 4 and code_to_34(g[0]) in board.concealed_kans)
                       for g in board.melds[0])
        tiles = board.hand + [t for g in board.melds[0] for t in g]
        if discard:
            tiles.remove(discard)
        return cls(groups, tuple(code_to_34(t) for t in tiles if is_aka5(t)),
                   tuple(code_to_34(t)*4 for t in board.dora_indicators), board.kita[0],
                   board.player_count == 3, _wind('东' if board.self_dealer else board.seat_wind),
                   _wind(board.round_label[:1]), board.closed and board.riichi[0],
                   board.honba, board.riichi_sticks)

    @lru_cache(maxsize=32768)
    def score(self, before, draw, *, tsumo=True, riichi=False, last=False):
        """before contains only concealed tiles, excluding the winning tile."""
        used = [0] * 34

        def take(i):
            # Allocate distinct copies, including all four tiles of each kan.
            n = used[i]
            used[i] += 1
            return i * 4 + n

        melds = []
        tiles = []
        for group, concealed in self.groups:
            ids = [take(t) for t in group]
            kind = Meld.KAN if len(group) == 4 else Meld.PON if group[0] == group[2] else Meld.CHI
            melds.append(Meld(kind, ids, opened=not concealed))
            tiles.extend(ids)
        tiles.extend(take(i) for i, n in enumerate(before) for _ in range(n))
        win = take(draw)
        tiles.append(win)
        # Only deposits already on the table contribute to the projected gain.
        config = HandConfig(is_tsumo=tsumo, is_riichi=self.riichi or riichi, is_haitei=tsumo and last,
                            tsumi_number=self.honba, kyoutaku_number=self.riichi_sticks,
                            player_wind=self.seat, round_wind=self.round_wind, num_nuki_dora=self.norths,
                            options=OptionalRules(has_open_tanyao=True, has_aka_dora=False,
                                                  is_three_player=self.sanma))
        result = HandCalculator.estimate_hand_value(tiles, win, melds, self.indicators, config)
        if result.error == HandCalculator.ERR_NO_YAKU:
            return Value()
        if result.error:
            raise ValueError(result.error)
        tags = []
        for yaku in result.yaku:
            key = type(yaku).__module__.split('.')[-1]
            tag = '役牌' if key in ('haku', 'hatsu', 'chun') or 'wind_' in key else _YAKU.get(key, yaku.name)
            tags.append(tag)
        # The 136 encoding forces one red copy for any quad of fives.
        # Use only the red tiles actually observed in this hand.
        han, cost = result.han, result.cost
        red = sum(used[t] > 0 for t in self.reds)
        if red and not any(y.is_yakuman for y in result.yaku):
            han += red
            cost = ScoresCalculator.calculate_scores(han, result.fu, config)
            tags.append('赤宝牌')
        return Value(cost['total'], han, result.fu, tuple(tags))
