from __future__ import annotations

import random
from typing import Iterable, List, Sequence, Tuple

RANKS = "23456789TJQKA"
SUITS = "cdhs"

RANK_TO_INT = {r: i + 2 for i, r in enumerate(RANKS)}
INT_TO_RANK = {i + 2: r for i, r in enumerate(RANKS)}
SUIT_TO_INT = {s: i for i, s in enumerate(SUITS)}
INT_TO_SUIT = {i: s for i, s in enumerate(SUITS)}

HAND_CATEGORY_NAMES = (
    "High Card",
    "One Pair",
    "Two Pair",
    "Three of a Kind",
    "Straight",
    "Flush",
    "Full House",
    "Four of a Kind",
    "Straight Flush",
)


def card_from_str(code: str) -> int:
    rank = RANK_TO_INT[code[0].upper()]
    suit = SUIT_TO_INT[code[1].lower()]
    return (rank - 2) * 4 + suit


def card_to_str(card: int) -> str:
    rank = (card // 4) + 2
    suit = card % 4
    return f"{INT_TO_RANK[rank]}{INT_TO_SUIT[suit]}"


def card_rank(card: int) -> int:
    return (card // 4) + 2


def card_suit(card: int) -> int:
    return card % 4


class Deck:
    def __init__(self, rng: random.Random | None = None) -> None:
        self._rng = rng or random.Random()
        self.cards: List[int] = list(range(52))
        self.shuffle()

    def shuffle(self) -> None:
        self.cards = list(range(52))
        self._rng.shuffle(self.cards)

    def deal(self, n: int = 1) -> List[int]:
        dealt = self.cards[-n:]
        del self.cards[-n:]
        return dealt

    def deal_one(self) -> int:
        return self.cards.pop()


def _find_straight_high(rank_mask: int) -> int:
    for high in range(14, 4, -1):
        if high == 5:
            wheel = (1 << 14) | (1 << 2) | (1 << 3) | (1 << 4) | (1 << 5)
            if (rank_mask & wheel) == wheel:
                return 5
        else:
            seq = 0b11111 << (high - 4)
            if (rank_mask & seq) == seq:
                return high
    return 0


def _pack_score(category: int, kickers: Sequence[int]) -> int:
    score = category << 20
    shift = 16
    for k in kickers[:5]:
        score |= (k & 0xF) << shift
        shift -= 4
    return score


def evaluate_hand(cards: Iterable[int]) -> int:
    card_list = list(cards)
    if len(card_list) < 5:
        raise ValueError("At least 5 cards are required to evaluate a hand.")

    rank_counts = [0] * 15
    suit_masks = [0, 0, 0, 0]
    suit_counts = [0, 0, 0, 0]
    all_rank_mask = 0

    for c in card_list:
        r = (c // 4) + 2
        s = c % 4
        rank_counts[r] += 1
        suit_counts[s] += 1
        suit_masks[s] |= 1 << r
        all_rank_mask |= 1 << r

    flush_suit = -1
    for s in range(4):
        if suit_counts[s] >= 5:
            flush_suit = s
            break

    if flush_suit != -1:
        sf_high = _find_straight_high(suit_masks[flush_suit])
        if sf_high:
            return _pack_score(8, (sf_high,))

    quads = 0
    trips: List[int] = []
    pairs: List[int] = []
    singles: List[int] = []

    for r in range(14, 1, -1):
        cnt = rank_counts[r]
        if cnt == 4:
            quads = r
        elif cnt == 3:
            trips.append(r)
        elif cnt == 2:
            pairs.append(r)
        elif cnt == 1:
            singles.append(r)

    if quads:
        kicker = 0
        for r in range(14, 1, -1):
            if r != quads and rank_counts[r] > 0:
                kicker = r
                break
        return _pack_score(7, (quads, kicker))

    if trips and (len(trips) >= 2 or pairs):
        top_trip = trips[0]
        top_pair = trips[1] if len(trips) >= 2 and (not pairs or trips[1] > pairs[0]) else pairs[0]
        return _pack_score(6, (top_trip, top_pair))

    if flush_suit != -1:
        f_mask = suit_masks[flush_suit]
        flush_ranks: List[int] = []
        for r in range(14, 1, -1):
            if f_mask & (1 << r):
                flush_ranks.append(r)
                if len(flush_ranks) == 5:
                    break
        return _pack_score(5, flush_ranks)

    st_high = _find_straight_high(all_rank_mask)
    if st_high:
        return _pack_score(4, (st_high,))

    if trips:
        top_trip = trips[0]
        kickers = [r for r in range(14, 1, -1) if r != top_trip and rank_counts[r] > 0][:2]
        return _pack_score(3, [top_trip] + kickers)

    if len(pairs) >= 2:
        p1, p2 = pairs[0], pairs[1]
        kicker = 0
        for r in range(14, 1, -1):
            if r != p1 and r != p2 and rank_counts[r] > 0:
                kicker = r
                break
        return _pack_score(2, (p1, p2, kicker))

    if len(pairs) == 1:
        p1 = pairs[0]
        kickers = [r for r in range(14, 1, -1) if r != p1 and rank_counts[r] > 0][:3]
        return _pack_score(1, [p1] + kickers)

    return _pack_score(0, singles[:5])


def hand_category_name(score: int) -> str:
    category = score >> 20
    return HAND_CATEGORY_NAMES[category]


def describe_hand(cards: Sequence[int]) -> Tuple[int, str]:
    score = evaluate_hand(cards)
    return score, hand_category_name(score)
