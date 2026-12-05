from __future__ import annotations

import random
from typing import List, Sequence, Tuple

from app.engine.cards import card_rank, card_suit, evaluate_hand
from app.engine.game import LegalActions, PokerTable, Street

ABSTRACT_ACTIONS = ("fold", "call", "bet_half", "bet_pot", "all_in")


def preflop_strength(hole_cards: Sequence[int]) -> float:
    r1 = card_rank(hole_cards[0])
    r2 = card_rank(hole_cards[1])
    s1 = card_suit(hole_cards[0])
    s2 = card_suit(hole_cards[1])
    high, low = (r1, r2) if r1 >= r2 else (r2, r1)
    suited = s1 == s2

    if high == low:
        return 0.52 + (high - 2) * (0.33 / 12.0)

    high_val = (high - 2) / 12.0
    low_val = (low - 2) / 12.0
    gap = high - low - 1
    connected_bonus = 0.055 if gap == 0 else (0.03 if gap == 1 else (0.01 if gap == 2 else 0.0))
    suited_bonus = 0.045 if suited else 0.0
    raw = 0.30 + 0.25 * high_val + 0.12 * low_val + connected_bonus + suited_bonus
    return max(0.28, min(0.76, raw))


def estimate_equity(
    hole_cards: Sequence[int],
    community_cards: Sequence[int],
    num_opponents: int,
    rollouts: int = 60,
    rng: random.Random | None = None,
) -> float:
    if not community_cards:
        hu_eq = preflop_strength(hole_cards)
        opp = max(1, num_opponents)
        if opp == 1:
            return hu_eq
        return max(0.12, min(0.82, hu_eq ** (1.0 + 0.28 * (opp - 1))))

    r = rng or random.Random()
    dead = set(hole_cards) | set(community_cards)
    remaining = [c for c in range(52) if c not in dead]
    board_needed = 5 - len(community_cards)
    opp_count = max(1, num_opponents)
    need = board_needed + 2 * opp_count

    wins = 0.0
    for _ in range(rollouts):
        drawn = r.sample(remaining, need)
        board = list(community_cards) + drawn[:board_needed]
        hero_score = evaluate_hand(list(hole_cards) + board)

        best_opp = -1
        idx = board_needed
        for _ in range(opp_count):
            opp_score = evaluate_hand([drawn[idx], drawn[idx + 1]] + board)
            idx += 2
            if opp_score > best_opp:
                best_opp = opp_score

        if hero_score > best_opp:
            wins += 1.0
        elif hero_score == best_opp:
            wins += 0.5

    return wins / rollouts


def strength_bucket(equity: float, num_buckets: int = 7) -> int:
    idx = int(equity * num_buckets)
    return max(0, min(num_buckets - 1, idx))


def preflop_bucket(hole_cards: Sequence[int], num_buckets: int = 7) -> int:
    hu = preflop_strength(hole_cards)
    scaled = (hu - 0.30) / (0.82 - 0.30)
    idx = int(scaled * num_buckets)
    return max(0, min(num_buckets - 1, idx))


def position_bucket(table: PokerTable, seat_idx: int) -> int:
    active = [s.seat_idx for s in table.seats if s is not None and s.in_hand and not s.folded]
    if len(active) <= 2:
        return 2 if seat_idx == table.dealer_seat else 0
    order = sorted(active, key=lambda i: (i - table.dealer_seat - 1) % table.max_seats)
    pos = order.index(seat_idx)
    ratio = pos / max(1, len(order) - 1)
    if ratio < 0.34:
        return 0
    if ratio < 0.67:
        return 1
    return 2


def facing_bet_bucket(to_call: int, pot: int) -> int:
    if to_call <= 0:
        return 0
    odds = to_call / max(1, pot + to_call)
    if odds < 0.26:
        return 1
    return 2


def spr_bucket(stack: int, pot: int) -> int:
    spr = stack / max(1, pot)
    return 0 if spr < 4.0 else 1


def build_infoset_key(
    table: PokerTable,
    seat_idx: int,
    rollouts: int = 40,
    rng: random.Random | None = None,
) -> Tuple[str, float]:
    seat = table.seats[seat_idx]
    assert seat is not None
    opponents = sum(
        1
        for s in table.seats
        if s is not None and s.seat_idx != seat_idx and s.in_hand and not s.folded
    )
    if table.street == Street.PREFLOP:
        eq = preflop_strength(seat.hole_cards)
        s_bkt = preflop_bucket(seat.hole_cards)
    else:
        eq = estimate_equity(seat.hole_cards, table.community_cards, opponents, rollouts=rollouts, rng=rng)
        s_bkt = strength_bucket(eq)

    pos_bkt = position_bucket(table, seat_idx)
    to_call = max(0, table.current_bet - seat.bet_this_street)
    fb_bkt = facing_bet_bucket(to_call, table.pot)
    spr_bkt = spr_bucket(seat.stack, table.pot)
    raises_cap = min(2, table.raises_this_street)

    key = f"{table.street.value[0]}|{s_bkt}|{pos_bkt}|{fb_bkt}|{spr_bkt}|{raises_cap}"
    return key, eq


def legal_abstract_indices(legal: LegalActions) -> List[int]:
    indices: List[int] = []
    if legal.can_fold and not legal.can_check:
        indices.append(0)
    if legal.can_check or legal.call_amount > 0:
        indices.append(1)
    if legal.can_raise:
        indices.append(2)
        indices.append(3)
        indices.append(4)
    if not indices:
        indices.append(1)
    return indices


def abstract_to_concrete(
    abstract_idx: int,
    table: PokerTable,
    seat_idx: int,
    legal: LegalActions,
) -> Tuple[str, int]:
    seat = table.seats[seat_idx]
    assert seat is not None

    if abstract_idx == 0:
        if legal.can_check:
            return ("check", 0)
        return ("fold", 0)

    if abstract_idx == 1:
        if legal.can_check:
            return ("check", 0)
        return ("call", 0)

    if not legal.can_raise:
        return ("check", 0) if legal.can_check else ("call", 0)

    pot_after_call = table.pot + legal.call_amount
    if abstract_idx == 2:
        if table.street == Street.PREFLOP and table.raises_this_street == 0:
            desired = int(table.big_blind * 2.5)
        else:
            desired = table.current_bet + max(table.big_blind, int(pot_after_call * 0.55))
    elif abstract_idx == 3:
        if table.street == Street.PREFLOP and table.raises_this_street == 0:
            desired = int(table.big_blind * 3.5)
        else:
            desired = table.current_bet + max(table.big_blind, pot_after_call)
    else:
        desired = legal.max_raise_to

    clamped = max(legal.min_raise_to, min(legal.max_raise_to, desired))
    return ("raise", clamped)
