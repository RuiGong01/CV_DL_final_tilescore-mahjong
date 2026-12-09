"""Turn recognised tiles into a game decision: is this a winning hand, what is it worth, what is it waiting on?

Scoring uses Japanese riichi rules via the open-source `mahjong` library (github.com/MahjongRepository/mahjong).
The photo does not show how the hand was won, so the scorer assumes a closed hand and lets the user set seat
wind, round wind, self-draw (tsumo) vs. discard (ron) and riichi. When the winning tile is unknown, every
distinct tile in the hand is tried as the winning tile and the best-scoring reading is reported.

The physical check is rule-independent: a mahjong set has exactly 4 copies of each tile, so 5+ copies of one
tile in a photo means at least one tile was misread. The same counts give a full-set inventory (136 tiles),
the check an automatic table needs after shuffling.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from mahjong.constants import EAST, NORTH, SOUTH, WEST
from mahjong.hand_calculating.hand import HandCalculator
from mahjong.hand_calculating.hand_config import HandConfig
from mahjong.shanten import Shanten
from mahjong.tile import TilesConverter

from . import mahjong_common as mc

WINDS = {"East": EAST, "South": SOUTH, "West": WEST, "North": NORTH}
COPIES = 4


@dataclass
class HandReport:
    n_tiles: int
    counts: np.ndarray                         # [34] copies of each tile, Tenhou order
    over_limit: list = field(default_factory=list)   # [(code, count)] tiles seen more than 4 times
    status: str = "unknown"                    # invalid | wrong_size | win | win_no_yaku | ready | not_ready
    shanten: int | None = None                 # -1 = complete, 0 = ready (tenpai), n = n tiles from ready
    waits: list = field(default_factory=list)  # codes that would complete a 13-tile ready hand
    han: int | None = None
    fu: int | None = None
    points: int | None = None
    yaku: list = field(default_factory=list)
    win_tile: str | None = None
    headline: str = ""
    detail: str = ""

    @property
    def missing_for_full_set(self):
        """{code: missing copies} for a complete 136-tile set (automatic-table check)."""
        return {mc.TENHOU_CODES[i]: COPIES - int(c) for i, c in enumerate(self.counts) if c < COPIES}


def _counts(codes):
    return np.bincount([mc.CODE_TO_IDX[c] for c in codes], minlength=mc.NUM_CLASSES)


def _to_136(counts):
    """34-count vector -> 136-tile ids (requires every count <= 4)."""
    return TilesConverter.to_136_array([int(c) for c in counts])


def _score(counts, seat, rnd, tsumo, riichi):
    """Best riichi score over all possible winning tiles. Returns None if no reading has a yaku."""
    calc = HandCalculator()
    cfg = HandConfig(is_tsumo=tsumo, is_riichi=riichi, player_wind=WINDS[seat], round_wind=WINDS[rnd])
    tiles = _to_136(counts)
    best = None
    for idx in np.flatnonzero(counts):
        win = TilesConverter.find_34_tile_in_136_array(int(idx), tiles)
        r = calc.estimate_hand_value(tiles, win, config=cfg)
        if r.error or not r.cost:
            continue
        total = int(r.cost["total"])
        if best is None or total > best["points"]:
            best = {"points": total, "han": r.han, "fu": r.fu, "yaku": [str(y) for y in r.yaku],
                    "win_tile": mc.TENHOU_CODES[int(idx)]}
    return best


def analyse(codes, seat="East", rnd="East", tsumo=True, riichi=False) -> HandReport:
    counts = _counts(codes)
    rep = HandReport(n_tiles=len(codes), counts=counts)
    rep.over_limit = [(mc.TENHOU_CODES[i], int(c)) for i, c in enumerate(counts) if c > COPIES]
    if rep.over_limit:
        rep.status = "invalid"
        lst = ", ".join(f"{c}× {code}" for code, c in rep.over_limit)
        rep.headline = "Impossible tile count: check the photo"
        rep.detail = (f"A set has only 4 of each tile, but we read {lst}. At least one tile is misread; "
                      "the flagged (dashed) tiles are the likely culprits.")
        return rep
    if rep.n_tiles not in (13, 14):
        rep.status = "wrong_size"
        rep.headline = f"{rep.n_tiles} tiles read"
        rep.detail = ("Scoring needs one player's closed hand: 13 tiles (waiting) or 14 tiles (complete). "
                      "Photograph just the hand to get a score.")
        return rep
    sh = Shanten().calculate_shanten([int(c) for c in counts])
    rep.shanten = sh
    if rep.n_tiles == 14 and sh == -1:
        best = _score(counts, seat, rnd, tsumo, riichi)
        if best is None:
            rep.status = "win_no_yaku"
            rep.headline = "Complete shape, but no scoring pattern (yaku)"
            rep.detail = "Under riichi rules a hand needs at least one yaku. Try self-draw or riichi in the sidebar."
            return rep
        rep.status = "win"
        rep.han, rep.fu, rep.points, rep.yaku, rep.win_tile = best["han"], best["fu"], best["points"], best["yaku"], best["win_tile"]
        rep.headline = f"Winning hand · {rep.points:,} points"
        rep.detail = (f"{rep.han} han {rep.fu} fu: {', '.join(rep.yaku)}. Best reading with {rep.win_tile} as the "
                      f"winning tile ({'self-draw' if tsumo else 'won on a discard'}, seat {seat}, round {rnd}).")
        return rep
    if rep.n_tiles == 13 and sh == 0:
        for i in range(mc.NUM_CLASSES):
            if counts[i] < COPIES:
                c2 = counts.copy(); c2[i] += 1
                if Shanten().calculate_shanten([int(c) for c in c2]) == -1:
                    rep.waits.append(mc.TENHOU_CODES[i])
        rep.status = "ready"
        rep.headline = "Ready (tenpai)"
        rep.detail = f"Waiting on {', '.join(rep.waits)}."
        return rep
    rep.status = "not_ready"
    if rep.n_tiles == 14 and sh == 0:
        rep.headline = "One discard from ready"
        rep.detail = "Discard the right tile and the hand is waiting to win."
    else:
        rep.headline = f"{sh} tile{'s' if sh != 1 else ''} from ready"
        rep.detail = "Shanten number: how many tile swaps are needed before the hand is waiting to win."
    return rep
