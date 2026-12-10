"""Turn recognised tiles into a game decision: is this a winning hand, what is it worth, what is it waiting on?

Two rule sets:
- Japanese riichi, via the open-source `mahjong` library (github.com/MahjongRepository/mahjong).
- Chinese Official (Guobiao / MCR, 8-fan minimum), via PyMahjongGB; see `core/chinese_scoring.py`.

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

from . import chinese_scoring as cn
from . import mahjong_common as mc

WINDS = {"East": EAST, "South": SOUTH, "West": WEST, "North": NORTH}
RULES = {"riichi": "Japanese riichi", "chinese": "Chinese Official"}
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
    rules: str = "riichi"
    fan: int | None = None                     # Chinese Official: total fan (flowers included)
    fans: list = field(default_factory=list)   # Chinese Official: [(fan, name)]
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


def analyse(codes, seat="East", rnd="East", tsumo=True, riichi=False, rules="riichi", flowers=0) -> HandReport:
    counts = _counts(codes)
    rep = HandReport(n_tiles=len(codes), counts=counts, rules=rules)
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
        rep.headline = "No hand to score"
        rep.detail = (f"A hand has 13 or 14 tiles; this photo has {rep.n_tiles}. "
                      "Photograph just the hand to get a score.")
        return rep
    if rules == "chinese":
        return _analyse_chinese(rep, seat, rnd, tsumo, flowers)
    sh = Shanten().calculate_shanten([int(c) for c in counts])
    rep.shanten = sh
    if rep.n_tiles == 14 and sh == -1:
        best = _score(counts, seat, rnd, tsumo, riichi)
        if best is None:
            rep.status = "win_no_yaku"
            rep.headline = "Complete shape, but no scoring pattern (yaku)"
            rep.detail = "Under riichi rules a hand needs at least one yaku. Try self-draw or riichi in the settings."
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
        rep.headline = "Not ready to win"
        rep.detail = f"Not a winning hand: {sh} more useful tile{'s' if sh != 1 else ''} needed before it can win."
    return rep


def _analyse_chinese(rep: HandReport, seat, rnd, tsumo, flowers) -> HandReport:
    if not cn.AVAILABLE:
        rep.status = "wrong_size"
        rep.headline = "Chinese Official scoring is not installed"
        rep.detail = "Run `uv sync --extra chinese` in the tilescore folder, then restart the app."
        return rep
    counts = rep.counts
    how = f"{'self-draw' if tsumo else 'won on a discard'}, seat {seat}, round {rnd}"
    flw = f", {flowers} flower tile{'s' if flowers != 1 else ''}" if flowers else ""
    if rep.n_tiles == 14:
        best = cn.best_win(counts, seat, rnd, tsumo, flowers)
        if best is not None:
            rep.fan, rep.fans, rep.win_tile = best["fan"], best["fans"], best["win_tile"]
            rep.yaku = [f"{n} {f}" for f, n in best["fans"]]
            if best["base_fan"] >= cn.MIN_FAN:
                rep.status = "win"
                rep.points = cn.payout(best["fan"], tsumo)
                rep.headline = f"Winning hand · {rep.fan} fan"
                rep.detail = (f"Worth {rep.points} points in total ({'3 × ' + str(rep.fan + 8) if tsumo else f'{rep.fan + 8} + 8 + 8'}). "
                              f"Best reading with {rep.win_tile} as the winning tile ({how}{flw}).")
            else:
                rep.status = "win_no_yaku"
                rep.headline = f"Complete shape, but only {best['base_fan']} fan"
                rep.detail = (f"Chinese Official rules need at least {cn.MIN_FAN} fan, not counting flowers. "
                              "Try self-draw, or check the winds in the settings.")
            return rep
    sh = cn.shanten(counts)
    rep.shanten = sh
    if rep.n_tiles == 13 and sh == 0:
        legal, shape = cn.waits(counts, seat, rnd, tsumo, flowers)
        rep.waits = legal
        if legal:
            rep.status = "ready"
            rep.headline = "Ready (waiting to win)"
            rep.detail = f"Waiting on {', '.join(legal)}, each worth at least {cn.MIN_FAN} fan."
        else:
            rep.status = "not_ready"
            rep.headline = f"Ready shape, but under {cn.MIN_FAN} fan"
            rep.detail = f"{', '.join(shape)} would complete the shape but not reach {cn.MIN_FAN} fan."
        return rep
    rep.status = "not_ready"
    if rep.n_tiles == 14 and sh <= 0:
        rep.headline = "One discard from ready"
        rep.detail = "Discard the right tile and the hand is waiting to win."
    else:
        rep.headline = "Not ready to win"
        rep.detail = f"Not a winning hand: {sh} more useful tile{'s' if sh != 1 else ''} needed before it can win."
    return rep


def score_tiles(tiles, low_thr=0.6, seat="East", rnd="East", tsumo=True, riichi=False, rules="riichi",
                flowers=None):
    """Step 6 (build hand): score the recognised tiles (objects with .code and .prob). Extra tiles in the photo
    (e.g. flower tiles, which are not among the 34 trained classes) come out low-confidence: if leaving the
    tiles below `low_thr` out gives a scoreable 13/14-tile hand, score that and report the flagged tiles as set
    aside, instead of refusing to score. `flowers=None` means "count the set-aside tiles as flowers" (Chinese
    rules). Returns (report, set-aside tiles)."""
    kw = dict(seat=seat, rnd=rnd, tsumo=tsumo, riichi=riichi, rules=rules)
    auto_flowers = flowers is None
    rep = analyse([t.code for t in tiles], **kw, flowers=0 if auto_flowers else flowers)
    low = [t for t in tiles if t.prob < low_thr]
    if rep.status in ("wrong_size", "invalid") and low and len(low) < len(tiles):
        sure = [t.code for t in tiles if t.prob >= low_thr]
        alt_rep = analyse(sure, **kw, flowers=len(low) if auto_flowers else flowers)
        if alt_rep.status in ("win", "ready", "win_no_yaku"):
            alt_rep.detail += (f" {len(low)} uncertain tile{'s' if len(low) > 1 else ''} set aside"
                               + (" and counted as flowers" if rules == "chinese" and auto_flowers else "")
                               + ": check them.")
            return alt_rep, low
    return rep, []
