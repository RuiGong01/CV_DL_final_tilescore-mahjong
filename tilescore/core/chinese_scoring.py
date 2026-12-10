"""Chinese Official (Guobiao / MCR, 81 fan) scoring for a recognised closed hand.

Uses the open-source PyMahjongGB library (github.com/ailab-pku/PyMahjongGB, a binding of the
ChineseOfficialMahjongHelper fan calculator). It is an optional dependency because it builds from C++ source:
    uv sync --extra chinese
`AVAILABLE` is False when it is not installed, and the app then offers riichi scoring only.

Rules applied here:
- A win needs at least 8 fan, not counting flower tiles.
- Each flower tile adds 1 fan to the total.
- Payout: on self-draw each of the 3 other players pays (fan + 8); on a discard the discarder pays (fan + 8) and
  the other two pay 8 each.
- The photo shows no melds, so the hand is treated as fully concealed. When the winning tile is unknown, every
  distinct tile is tried as the winning tile and the best-scoring reading is reported.
"""
from __future__ import annotations

import numpy as np

from . import mahjong_common as mc

try:
    from MahjongGB import MahjongFanCalculator, MahjongShanten
    AVAILABLE = True
except ImportError:   # optional extra not installed
    AVAILABLE = False

MIN_FAN = 8
WIND_IDX = {"East": 0, "South": 1, "West": 2, "North": 3}

# Tenhou code -> PyMahjongGB code. Honors: 1z-4z = E S W N winds (F1-F4); 5z white = J3, 6z green = J2,
# 7z red = J1 (PyMahjongGB orders the dragons red, green, white).
_SUIT = {"m": "W", "p": "B", "s": "T"}
_DRAGON = {5: "J3", 6: "J2", 7: "J1"}


def to_gb(code: str) -> str:
    n, s = int(code[0]), code[1]
    if s in _SUIT:
        return f"{_SUIT[s]}{n}"
    return f"F{n}" if n <= 4 else _DRAGON[n]


# English fan names, taken from the same library's own English name table (fan_calculator.h).
FAN_EN = {
    '大四喜': 'Big Four Winds', '大三元': 'Big Three Dragons', '绿一色': 'All Green', '九莲宝灯': 'Nine Gates',
    '四杠': 'Four Kongs', '连七对': 'Seven Shifted Pairs', '十三幺': 'Thirteen Orphans', '清幺九': 'All Terminals',
    '小四喜': 'Little Four Winds', '小三元': 'Little Three Dragons', '字一色': 'All Honors',
    '四暗刻': 'Four Concealed Pungs', '一色双龙会': 'Pure Terminal Chows', '一色四同顺': 'Quadruple Chow',
    '一色四节高': 'Four Pure Shifted Pungs', '一色四步高': 'Four Pure Shifted Chows', '三杠': 'Three Kongs',
    '混幺九': 'All Terminals and Honors', '七对': 'Seven Pairs', '七星不靠': 'Greater Honors and Knitted Tiles',
    '全双刻': 'All Even Pungs', '清一色': 'Full Flush', '一色三同顺': 'Pure Triple Chow',
    '一色三节高': 'Pure Shifted Pungs', '全大': 'Upper Tiles', '全中': 'Middle Tiles', '全小': 'Lower Tiles',
    '清龙': 'Pure Straight', '三色双龙会': 'Three-Suited Terminal Chows', '一色三步高': 'Pure Shifted Chows',
    '全带五': 'All Five', '三同刻': 'Triple Pung', '三暗刻': 'Three Concealed Pungs',
    '全不靠': 'Lesser Honors and Knitted Tiles', '组合龙': 'Knitted Straight', '大于五': 'Upper Four',
    '小于五': 'Lower Four', '三风刻': 'Big Three Winds', '花龙': 'Mixed Straight', '推不倒': 'Reversible Tiles',
    '三色三同顺': 'Mixed Triple Chow', '三色三节高': 'Mixed Shifted Pungs', '无番和': 'Chicken Hand',
    '妙手回春': 'Last Tile Draw', '海底捞月': 'Last Tile Claim', '杠上开花': 'Out with Replacement Tile',
    '抢杠和': 'Robbing The Kong', '碰碰和': 'All Pungs', '混一色': 'Half Flush', '三色三步高': 'Mixed Shifted Chows',
    '五门齐': 'All Types', '全求人': 'Melded Hand', '双暗杠': 'Two Concealed Kongs', '双箭刻': 'Two Dragons Pungs',
    '全带幺': 'Outside Hand', '不求人': 'Fully Concealed Hand', '双明杠': 'Two Melded Kongs', '和绝张': 'Last Tile',
    '箭刻': 'Dragon Pung', '圈风刻': 'Prevalent Wind', '门风刻': 'Seat Wind', '门前清': 'Concealed Hand',
    '平和': 'All Chows', '四归一': 'Tile Hog', '双同刻': 'Double Pung', '双暗刻': 'Two Concealed Pungs',
    '暗杠': 'Concealed Kong', '断幺': 'All Simples', '一般高': 'Pure Double Chow', '喜相逢': 'Mixed Double Chow',
    '连六': 'Short Straight', '老少副': 'Two Terminal Chows', '幺九刻': 'Pung of Terminals or Honors',
    '明杠': 'Melded Kong', '缺一门': 'One Voided Suit', '无字': 'No Honors', '独听・边张': 'Unique Wait (Edge)',
    '独听・嵌张': 'Unique Wait (Closed)', '独听・单钓': 'Unique Wait (Single)', '自摸': 'Self-Drawn',
    '花牌': 'Flower Tiles',
}


def _expand(counts):
    return [to_gb(mc.TENHOU_CODES[i]) for i in range(len(counts)) for _ in range(int(counts[i]))]


def fan_of(counts, win_idx, seat, rnd, tsumo, flowers):
    """Fan list [(fan, english name)] for 14 tiles with tile `win_idx` as the winning tile, or None if no win."""
    rest = counts.copy(); rest[win_idx] -= 1
    try:
        r = MahjongFanCalculator(pack=(), hand=tuple(_expand(rest)), winTile=to_gb(mc.TENHOU_CODES[win_idx]),
                                 flowerCount=int(flowers), isSelfDrawn=bool(tsumo), is4thTile=False,
                                 isAboutKong=False, isWallLast=False, seatWind=WIND_IDX[seat],
                                 prevalentWind=WIND_IDX[rnd])
    except TypeError:   # ERROR_NOT_WIN and friends
        return None
    return [(int(f), FAN_EN.get(n, n)) for f, n in r]


def best_win(counts, seat, rnd, tsumo, flowers):
    """Best reading over all possible winning tiles: dict(fan, base_fan, fans, win_tile) or None."""
    best = None
    for idx in np.flatnonzero(counts):
        fans = fan_of(counts, int(idx), seat, rnd, tsumo, flowers)
        if fans is None:
            continue
        total = sum(f for f, _ in fans)
        base = total - sum(f for f, n in fans if n == "Flower Tiles")
        if best is None or (base >= MIN_FAN, total) > (best["base_fan"] >= MIN_FAN, best["fan"]):
            best = {"fan": total, "base_fan": base, "fans": fans, "win_tile": mc.TENHOU_CODES[int(idx)]}
    return best


def payout(fan, tsumo):
    return 3 * (fan + 8) if tsumo else fan + 8 + 2 * 8


def shanten(counts):
    """Tiles away from ready (0 = ready). The library takes 13 tiles; a 14-tile hand uses its best discard."""
    if counts.sum() == 13:
        return int(MahjongShanten(pack=(), hand=tuple(_expand(counts))))
    out = []
    for i in np.flatnonzero(counts):
        c2 = counts.copy(); c2[i] -= 1
        out.append(int(MahjongShanten(pack=(), hand=tuple(_expand(c2)))))
    return min(out)


def waits(counts, seat, rnd, tsumo, flowers):
    """Tiles that complete a 13-tile hand into a legal (>= 8 fan) win, and tiles that only complete the shape."""
    legal, shape = [], []
    for i in range(mc.NUM_CLASSES):
        if counts[i] >= 4:
            continue
        c2 = counts.copy(); c2[i] += 1
        fans = fan_of(c2, i, seat, rnd, tsumo, flowers)
        if fans is None:
            continue
        base = sum(f for f, n in fans if n != "Flower Tiles")
        (legal if base >= MIN_FAN else shape).append(mc.TENHOU_CODES[i])
    return legal, shape
