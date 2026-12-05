from __future__ import annotations

import random
from typing import Tuple

from app.engine.game import PokerTable, Street
from bot.abstraction import estimate_equity, position_bucket, preflop_strength
from bot.interface import BaseBot


class TAGBot(BaseBot):
    name = "TAGBot"

    def __init__(self, rollouts: int = 80, seed: int | None = None) -> None:
        self.rollouts = rollouts
        self.rng = random.Random(seed)

    def act(self, table: PokerTable, seat_idx: int) -> Tuple[str, int]:
        seat = table.seats[seat_idx]
        assert seat is not None
        legal = table.get_legal_actions(seat_idx)
        opponents = sum(
            1
            for s in table.seats
            if s is not None and s.seat_idx != seat_idx and s.in_hand and not s.folded
        )
        pos = position_bucket(table, seat_idx)
        to_call = legal.call_amount
        pot_odds = to_call / max(1, table.pot + to_call)

        if table.street == Street.PREFLOP:
            hu = preflop_strength(seat.hole_cards)
            open_threshold = 0.61 - 0.045 * pos
            threebet_threshold = 0.72 - 0.02 * pos

            if legal.can_raise:
                if hu >= threebet_threshold and table.raises_this_street < 3:
                    size = int(table.big_blind * (3.0 + table.raises_this_street * 2.5))
                    return ("raise", max(legal.min_raise_to, min(legal.max_raise_to, size)))
                if hu >= open_threshold and table.raises_this_street == 0:
                    size = int(table.big_blind * (2.5 if pos == 2 else 3.0))
                    return ("raise", max(legal.min_raise_to, min(legal.max_raise_to, size)))

            if legal.can_check:
                return ("check", 0)
            if hu >= open_threshold - 0.04 and to_call <= table.big_blind * 4:
                return ("call", 0)
            if hu >= 0.66 and to_call <= table.big_blind * 12:
                return ("call", 0)
            return ("fold", 0)

        eq = estimate_equity(
            seat.hole_cards,
            table.community_cards,
            opponents,
            rollouts=self.rollouts,
            rng=self.rng,
        )
        eff_eq = eq + 0.03 * pos

        if legal.can_check:
            if legal.can_raise:
                if eff_eq >= 0.64:
                    bet = int(table.pot * (0.65 if self.rng.random() < 0.7 else 0.9))
                    return ("raise", max(legal.min_raise_to, min(legal.max_raise_to, bet)))
                if eff_eq < 0.28 and pos == 2 and self.rng.random() < 0.14:
                    bet = int(table.pot * 0.5)
                    return ("raise", max(legal.min_raise_to, min(legal.max_raise_to, bet)))
            return ("check", 0)

        if legal.can_raise and eff_eq >= 0.76 and table.raises_this_street < 2:
            raise_to = table.current_bet + int((table.pot + to_call) * 0.75)
            return ("raise", max(legal.min_raise_to, min(legal.max_raise_to, raise_to)))

        if eff_eq >= pot_odds + 0.05:
            return ("call", 0)

        if legal.can_raise and eff_eq >= 0.34 and pos == 2 and table.raises_this_street == 1 and self.rng.random() < 0.08:
            raise_to = table.current_bet + int((table.pot + to_call) * 0.6)
            return ("raise", max(legal.min_raise_to, min(legal.max_raise_to, raise_to)))

        return ("fold", 0)


class LAGBot(BaseBot):
    name = "LAGBot"

    def __init__(self, rollouts: int = 50, seed: int | None = None) -> None:
        self.rollouts = rollouts
        self.rng = random.Random(seed)

    def act(self, table: PokerTable, seat_idx: int) -> Tuple[str, int]:
        seat = table.seats[seat_idx]
        assert seat is not None
        legal = table.get_legal_actions(seat_idx)
        opponents = sum(
            1
            for s in table.seats
            if s is not None and s.seat_idx != seat_idx and s.in_hand and not s.folded
        )
        eq = estimate_equity(
            seat.hole_cards,
            table.community_cards,
            opponents,
            rollouts=self.rollouts,
            rng=self.rng,
        )
        to_call = legal.call_amount
        pot_odds = to_call / max(1, table.pot + to_call)

        if legal.can_raise and table.raises_this_street < 2:
            if eq >= 0.52 or (self.rng.random() < 0.22 and table.raises_this_street == 0):
                mult = 0.75 if table.street != Street.PREFLOP else 1.0
                target = max(table.big_blind * 3, table.current_bet + int((table.pot + to_call) * mult))
                return ("raise", max(legal.min_raise_to, min(legal.max_raise_to, target)))

        if legal.can_check:
            return ("check", 0)
        if eq >= pot_odds - 0.03:
            return ("call", 0)
        return ("fold", 0)


class RandomBot(BaseBot):
    name = "RandomBot"

    def __init__(self, seed: int | None = None) -> None:
        self.rng = random.Random(seed)

    def act(self, table: PokerTable, seat_idx: int) -> Tuple[str, int]:
        legal = table.get_legal_actions(seat_idx)
        choices = []
        if legal.can_fold and not legal.can_check:
            choices.append(("fold", 0))
        if legal.can_check:
            choices.append(("check", 0))
        elif legal.call_amount > 0:
            choices.append(("call", 0))
        if legal.can_raise:
            amt = self.rng.randint(legal.min_raise_to, min(legal.max_raise_to, legal.min_raise_to + table.pot + table.big_blind))
            choices.append(("raise", amt))
        return self.rng.choice(choices) if choices else ("fold", 0)
