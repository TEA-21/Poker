from __future__ import annotations

import random
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple

from app.engine.cards import Deck, card_to_str, describe_hand


class Street(str, Enum):
    WAITING = "WAITING"
    PREFLOP = "PREFLOP"
    FLOP = "FLOP"
    TURN = "TURN"
    RIVER = "RIVER"
    SHOWDOWN = "SHOWDOWN"


@dataclass
class Seat:
    seat_idx: int
    player_id: str
    name: str
    stack: int
    is_bot: bool = False
    bot_type: str = "cfr"
    in_hand: bool = False
    folded: bool = False
    all_in: bool = False
    sitting_out: bool = False
    waiting_for_next_hand: bool = False
    connected: bool = True
    hole_cards: List[int] = field(default_factory=list)
    bet_this_street: int = 0
    total_contributed: int = 0
    has_acted: bool = False
    last_action: str = ""


@dataclass
class LegalActions:
    can_fold: bool
    can_check: bool
    call_amount: int
    can_raise: bool
    min_raise_to: int
    max_raise_to: int


@dataclass
class PotAward:
    pot_amount: int
    winner_seats: List[int]
    hand_name: str
    amounts: Dict[int, int]


class PokerTable:
    def __init__(
        self,
        max_seats: int = 6,
        small_blind: int = 10,
        big_blind: int = 20,
        starting_stack: int = 2000,
        rng: Optional[random.Random] = None,
    ) -> None:
        self.max_seats = max_seats
        self.small_blind = small_blind
        self.big_blind = big_blind
        self.starting_stack = starting_stack
        self.rng = rng or random.Random()
        self.deck = Deck(self.rng)

        self.seats: List[Optional[Seat]] = [None] * max_seats
        self.street: Street = Street.WAITING
        self.hand_number: int = 0
        self.dealer_seat: int = -1
        self.sb_seat: int = -1
        self.bb_seat: int = -1
        self.action_seat: int = -1

        self.community_cards: List[int] = []
        self.pot: int = 0
        self.current_bet: int = 0
        self.min_raise: int = big_blind
        self.raises_this_street: int = 0
        self.action_history: List[Tuple[str, int, str, int]] = []
        self.last_awards: List[PotAward] = []
        self.showdown_revealed: bool = False

    def seat_player(
        self,
        player_id: str,
        name: str,
        stack: Optional[int] = None,
        is_bot: bool = False,
        bot_type: str = "cfr",
        preferred_seat: Optional[int] = None,
    ) -> int:
        for seat in self.seats:
            if seat and seat.player_id == player_id:
                return seat.seat_idx

        target_idx = -1
        if preferred_seat is not None and 0 <= preferred_seat < self.max_seats and self.seats[preferred_seat] is None:
            target_idx = preferred_seat
        else:
            for idx, seat in enumerate(self.seats):
                if seat is None:
                    target_idx = idx
                    break

        if target_idx == -1:
            raise ValueError("Table is full.")

        hand_running = self.street not in (Street.WAITING, Street.SHOWDOWN)
        self.seats[target_idx] = Seat(
            seat_idx=target_idx,
            player_id=player_id,
            name=name,
            stack=self.starting_stack if stack is None else stack,
            is_bot=is_bot,
            bot_type=bot_type,
            waiting_for_next_hand=hand_running,
        )
        return target_idx

    def remove_player(self, player_id: str) -> Optional[int]:
        seat = self.get_seat_by_player(player_id)
        if seat is None:
            return None
        idx = seat.seat_idx
        if seat.in_hand and not seat.folded and self.street not in (Street.WAITING, Street.SHOWDOWN):
            if self.action_seat == idx:
                self.apply_action(idx, "fold")
            else:
                seat.folded = True
                seat.in_hand = False
                self._check_hand_or_street_progress()
        self.seats[idx] = None
        return idx

    def get_seat_by_player(self, player_id: str) -> Optional[Seat]:
        for seat in self.seats:
            if seat and seat.player_id == player_id:
                return seat
        return None

    def rebuy_player(self, player_id: str, amount: Optional[int] = None) -> int:
        seat = self.get_seat_by_player(player_id)
        if seat is None:
            raise ValueError("Player not seated.")
        if seat.in_hand and self.street not in (Street.WAITING, Street.SHOWDOWN):
            raise ValueError("Cannot rebuy while active in a hand.")
        target = self.starting_stack if amount is None else amount
        if seat.stack < target:
            seat.stack = target
        elif amount is not None and amount > 0:
            seat.stack += amount
        seat.sitting_out = False
        return seat.stack

    def eligible_seats(self) -> List[int]:
        result: List[int] = []
        for s in self.seats:
            if s is not None and not s.sitting_out and s.stack > 0:
                result.append(s.seat_idx)
        return result

    def can_start_hand(self) -> bool:
        return len(self.eligible_seats()) >= 2

    def _next_occupied_from(self, start_idx: int, eligible: set[int]) -> int:
        for offset in range(1, self.max_seats + 1):
            idx = (start_idx + offset) % self.max_seats
            if idx in eligible:
                return idx
        return -1

    def start_hand(self) -> bool:
        eligible = self.eligible_seats()
        if len(eligible) < 2:
            self.street = Street.WAITING
            self.action_seat = -1
            return False

        self.hand_number += 1
        self.deck.shuffle()
        self.community_cards = []
        self.pot = 0
        self.current_bet = 0
        self.min_raise = self.big_blind
        self.raises_this_street = 0
        self.action_history = []
        self.last_awards = []
        self.showdown_revealed = False

        eligible_set = set(eligible)
        for s in self.seats:
            if s is None:
                continue
            s.hole_cards = []
            s.bet_this_street = 0
            s.total_contributed = 0
            s.has_acted = False
            s.last_action = ""
            s.folded = False
            s.all_in = False
            s.waiting_for_next_hand = False
            s.in_hand = s.seat_idx in eligible_set

        if self.dealer_seat == -1:
            self.dealer_seat = eligible[0]
        else:
            self.dealer_seat = self._next_occupied_from(self.dealer_seat, eligible_set)

        if len(eligible) == 2:
            self.sb_seat = self.dealer_seat
            self.bb_seat = self._next_occupied_from(self.sb_seat, eligible_set)
        else:
            self.sb_seat = self._next_occupied_from(self.dealer_seat, eligible_set)
            self.bb_seat = self._next_occupied_from(self.sb_seat, eligible_set)

        for idx in eligible:
            seat = self.seats[idx]
            assert seat is not None
            seat.hole_cards = self.deck.deal(2)

        self.street = Street.PREFLOP
        self._post_blind(self.sb_seat, self.small_blind, "SB")
        self._post_blind(self.bb_seat, self.big_blind, "BB")
        self.current_bet = max(
            self.seats[self.sb_seat].bet_this_street,
            self.seats[self.bb_seat].bet_this_street,
        )
        self.min_raise = self.big_blind

        if self._count_can_act() <= 1 and self._all_bets_settled():
            self._run_out_board()
            return True

        start_after = self.sb_seat if len(eligible) == 2 else self.bb_seat
        self.action_seat = self._next_to_act(start_after)
        if self.action_seat == -1:
            self._run_out_board()
        return True

    def _post_blind(self, seat_idx: int, blind_amount: int, label: str) -> None:
        seat = self.seats[seat_idx]
        assert seat is not None
        actual = min(seat.stack, blind_amount)
        seat.stack -= actual
        seat.bet_this_street += actual
        seat.total_contributed += actual
        self.pot += actual
        seat.last_action = f"{label} {actual}"
        if seat.stack == 0:
            seat.all_in = True

    def _active_non_folded(self) -> List[Seat]:
        return [s for s in self.seats if s is not None and s.in_hand and not s.folded]

    def _count_can_act(self) -> int:
        return sum(1 for s in self.seats if s is not None and s.in_hand and not s.folded and not s.all_in)

    def _all_bets_settled(self) -> bool:
        for s in self.seats:
            if s is not None and s.in_hand and not s.folded and not s.all_in:
                if s.bet_this_street != self.current_bet:
                    return False
        return True

    def _next_to_act(self, from_idx: int) -> int:
        for offset in range(1, self.max_seats + 1):
            idx = (from_idx + offset) % self.max_seats
            s = self.seats[idx]
            if s is not None and s.in_hand and not s.folded and not s.all_in:
                if not s.has_acted or s.bet_this_street < self.current_bet:
                    return idx
        return -1

    def get_legal_actions(self, seat_idx: int) -> LegalActions:
        seat = self.seats[seat_idx]
        if seat is None or self.action_seat != seat_idx or not seat.in_hand or seat.folded or seat.all_in:
            return LegalActions(False, False, 0, False, 0, 0)

        to_call = max(0, self.current_bet - seat.bet_this_street)
        call_amount = min(to_call, seat.stack)
        can_check = to_call == 0
        can_fold = True

        max_raise_to = seat.bet_this_street + seat.stack
        if self.current_bet == 0:
            min_raise_to = min(max_raise_to, self.big_blind)
        else:
            min_raise_to = min(max_raise_to, self.current_bet + self.min_raise)

        other_can_act = any(
            s is not None and s.seat_idx != seat_idx and s.in_hand and not s.folded and not s.all_in
            for s in self.seats
        )
        can_raise = seat.stack > to_call and other_can_act and max_raise_to > self.current_bet

        return LegalActions(
            can_fold=can_fold,
            can_check=can_check,
            call_amount=call_amount,
            can_raise=can_raise,
            min_raise_to=min_raise_to if can_raise else 0,
            max_raise_to=max_raise_to if can_raise else 0,
        )

    def apply_action(self, seat_idx: int, action: str, amount: int = 0) -> None:
        if self.street in (Street.WAITING, Street.SHOWDOWN):
            raise ValueError("No active hand.")
        if seat_idx != self.action_seat:
            raise ValueError(f"Not seat {seat_idx}'s turn.")

        seat = self.seats[seat_idx]
        assert seat is not None
        legal = self.get_legal_actions(seat_idx)
        act = action.lower().strip()

        if act == "fold":
            seat.folded = True
            seat.has_acted = True
            seat.last_action = "Fold"
            self.action_history.append((self.street.value, seat_idx, "fold", 0))

        elif act == "check":
            if not legal.can_check:
                raise ValueError("Cannot check when facing a bet.")
            seat.has_acted = True
            seat.last_action = "Check"
            self.action_history.append((self.street.value, seat_idx, "check", 0))

        elif act == "call":
            if legal.call_amount == 0:
                seat.has_acted = True
                seat.last_action = "Check"
                self.action_history.append((self.street.value, seat_idx, "check", 0))
            else:
                paid = min(legal.call_amount, seat.stack)
                seat.stack -= paid
                seat.bet_this_street += paid
                seat.total_contributed += paid
                self.pot += paid
                seat.has_acted = True
                if seat.stack == 0:
                    seat.all_in = True
                    seat.last_action = f"All-In {seat.bet_this_street}"
                else:
                    seat.last_action = f"Call {paid}"
                self.action_history.append((self.street.value, seat_idx, "call", paid))

        elif act in ("bet", "raise"):
            if not legal.can_raise:
                raise ValueError("Raising is not allowed here.")
            target_bet = int(amount)
            if target_bet < legal.min_raise_to:
                target_bet = legal.min_raise_to
            if target_bet > legal.max_raise_to:
                target_bet = legal.max_raise_to

            added = target_bet - seat.bet_this_street
            if added <= 0 or added > seat.stack:
                raise ValueError("Invalid raise amount.")

            prev_bet = self.current_bet
            raise_delta = target_bet - prev_bet
            is_full_raise = raise_delta >= self.min_raise or prev_bet == 0

            seat.stack -= added
            seat.bet_this_street = target_bet
            seat.total_contributed += added
            self.pot += added
            self.current_bet = target_bet
            self.raises_this_street += 1

            if is_full_raise:
                self.min_raise = max(self.min_raise, raise_delta)
                for s in self.seats:
                    if s is not None and s.in_hand and not s.folded and not s.all_in:
                        s.has_acted = False

            seat.has_acted = True
            if seat.stack == 0:
                seat.all_in = True
                seat.last_action = f"All-In {target_bet}"
            else:
                verb = "Bet" if prev_bet == 0 else "Raise"
                seat.last_action = f"{verb} {target_bet}"
            self.action_history.append((self.street.value, seat_idx, "raise", target_bet))

        else:
            raise ValueError(f"Unknown action: {action}")

        self._check_hand_or_street_progress()

    def _check_hand_or_street_progress(self) -> None:
        contenders = self._active_non_folded()
        if len(contenders) == 1:
            winner = contenders[0]
            winner.stack += self.pot
            self.last_awards = [
                PotAward(
                    pot_amount=self.pot,
                    winner_seats=[winner.seat_idx],
                    hand_name="Uncontested",
                    amounts={winner.seat_idx: self.pot},
                )
            ]
            self.street = Street.SHOWDOWN
            self.action_seat = -1
            self.showdown_revealed = False
            return

        next_seat = self._next_to_act(self.action_seat)
        if next_seat != -1:
            self.action_seat = next_seat
            return

        if self._count_can_act() <= 1:
            self._run_out_board()
            return

        self._advance_street()

    def _reset_street_state(self) -> None:
        self.current_bet = 0
        self.min_raise = self.big_blind
        self.raises_this_street = 0
        for s in self.seats:
            if s is not None and s.in_hand:
                s.bet_this_street = 0
                s.has_acted = False
                if not s.folded and not s.all_in:
                    s.last_action = ""

    def _advance_street(self) -> None:
        self._reset_street_state()
        if self.street == Street.PREFLOP:
            self.community_cards.extend(self.deck.deal(3))
            self.street = Street.FLOP
        elif self.street == Street.FLOP:
            self.community_cards.extend(self.deck.deal(1))
            self.street = Street.TURN
        elif self.street == Street.TURN:
            self.community_cards.extend(self.deck.deal(1))
            self.street = Street.RIVER
        elif self.street == Street.RIVER:
            self._resolve_showdown()
            return

        self.action_seat = self._next_to_act(self.dealer_seat)
        if self.action_seat == -1:
            self._run_out_board()

    def _run_out_board(self) -> None:
        while len(self.community_cards) < 5:
            self.community_cards.append(self.deck.deal_one())
        self._resolve_showdown()

    def _build_side_pots(self) -> List[Tuple[int, List[int]]]:
        contributors = [s for s in self.seats if s is not None and s.total_contributed > 0]
        levels = sorted({s.total_contributed for s in contributors})
        pots: List[Tuple[int, List[int]]] = []
        prev_level = 0
        for level in levels:
            slice_size = level - prev_level
            if slice_size <= 0:
                continue
            involved = [s for s in contributors if s.total_contributed >= level]
            pot_amount = slice_size * len(involved)
            eligible = [s.seat_idx for s in involved if s.in_hand and not s.folded]
            if pots and pots[-1][1] == eligible:
                prev_amt, prev_elig = pots[-1]
                pots[-1] = (prev_amt + pot_amount, prev_elig)
            else:
                pots.append((pot_amount, eligible))
            prev_level = level
        return pots

    def _resolve_showdown(self) -> None:
        self.street = Street.SHOWDOWN
        self.action_seat = -1
        self.showdown_revealed = True

        contenders = self._active_non_folded()
        scores: Dict[int, Tuple[int, str]] = {}
        for s in contenders:
            scores[s.seat_idx] = describe_hand(s.hole_cards + self.community_cards)

        pots = self._build_side_pots()
        awards: List[PotAward] = []

        for pot_amount, eligible in pots:
            if not eligible:
                continue
            best_score = max(scores[idx][0] for idx in eligible)
            winners = [idx for idx in eligible if scores[idx][0] == best_score]
            winners_ordered = sorted(
                winners,
                key=lambda idx: (idx - self.dealer_seat - 1) % self.max_seats,
            )
            share = pot_amount // len(winners_ordered)
            remainder = pot_amount % len(winners_ordered)

            payouts: Dict[int, int] = {}
            for i, w_idx in enumerate(winners_ordered):
                won = share + (1 if i < remainder else 0)
                seat = self.seats[w_idx]
                assert seat is not None
                seat.stack += won
                payouts[w_idx] = won

            awards.append(
                PotAward(
                    pot_amount=pot_amount,
                    winner_seats=winners_ordered,
                    hand_name=scores[winners_ordered[0]][1],
                    amounts=payouts,
                )
            )

        self.last_awards = awards

    def get_observation(self, viewer_seat: Optional[int] = None) -> dict:
        seats_payload = []
        for idx in range(self.max_seats):
            s = self.seats[idx]
            if s is None:
                seats_payload.append(None)
                continue

            reveal_cards = (
                viewer_seat == idx
                or (self.showdown_revealed and s.in_hand and not s.folded)
            )
            cards = [card_to_str(c) for c in s.hole_cards] if (reveal_cards and s.hole_cards) else []
            seats_payload.append(
                {
                    "seat_idx": s.seat_idx,
                    "player_id": s.player_id,
                    "name": s.name,
                    "stack": s.stack,
                    "is_bot": s.is_bot,
                    "bot_type": s.bot_type,
                    "in_hand": s.in_hand,
                    "folded": s.folded,
                    "all_in": s.all_in,
                    "sitting_out": s.sitting_out,
                    "waiting_for_next_hand": s.waiting_for_next_hand,
                    "connected": s.connected,
                    "bet_this_street": s.bet_this_street,
                    "total_contributed": s.total_contributed,
                    "last_action": s.last_action,
                    "hole_cards": cards,
                    "has_cards": len(s.hole_cards) == 2 and not s.folded,
                }
            )

        legal_payload = None
        if viewer_seat is not None and viewer_seat == self.action_seat:
            legal = self.get_legal_actions(viewer_seat)
            legal_payload = {
                "can_fold": legal.can_fold,
                "can_check": legal.can_check,
                "call_amount": legal.call_amount,
                "can_raise": legal.can_raise,
                "min_raise_to": legal.min_raise_to,
                "max_raise_to": legal.max_raise_to,
            }

        return {
            "street": self.street.value,
            "hand_number": self.hand_number,
            "small_blind": self.small_blind,
            "big_blind": self.big_blind,
            "starting_stack": self.starting_stack,
            "max_seats": self.max_seats,
            "dealer_seat": self.dealer_seat,
            "sb_seat": self.sb_seat,
            "bb_seat": self.bb_seat,
            "action_seat": self.action_seat,
            "pot": self.pot,
            "current_bet": self.current_bet,
            "min_raise": self.min_raise,
            "raises_this_street": self.raises_this_street,
            "community_cards": [card_to_str(c) for c in self.community_cards],
            "seats": seats_payload,
            "viewer_seat": viewer_seat,
            "legal_actions": legal_payload,
            "last_awards": [
                {
                    "pot_amount": a.pot_amount,
                    "winner_seats": a.winner_seats,
                    "hand_name": a.hand_name,
                    "amounts": {str(k): v for k, v in a.amounts.items()},
                }
                for a in self.last_awards
            ],
        }
