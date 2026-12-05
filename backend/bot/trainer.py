from __future__ import annotations

import argparse
import copy
import json
import os
import random
import time
from typing import Dict, List

from app.engine.game import PokerTable, Street
from bot.abstraction import (
    ABSTRACT_ACTIONS,
    abstract_to_concrete,
    build_infoset_key,
    legal_abstract_indices,
)


class MCCFRTrainer:
    def __init__(
        self,
        num_players: int = 6,
        small_blind: int = 10,
        big_blind: int = 20,
        starting_stack: int = 2000,
        equity_rollouts: int = 20,
        max_raises_per_street: int = 2,
        burn_in: int = 250,
        seed: int = 42,
    ) -> None:
        self.num_players = num_players
        self.small_blind = small_blind
        self.big_blind = big_blind
        self.starting_stack = starting_stack
        self.equity_rollouts = equity_rollouts
        self.max_raises_per_street = max_raises_per_street
        self.burn_in = burn_in
        self.rng = random.Random(seed)

        self.regret_sum: Dict[str, List[float]] = {}
        self.strategy_sum: Dict[str, List[float]] = {}
        self.iterations: int = 0
        self.n_actions = len(ABSTRACT_ACTIONS)

    def _get_strategy(self, key: str, valid_indices: List[int]) -> List[float]:
        regrets = self.regret_sum.get(key)
        if regrets is None:
            regrets = [0.0] * self.n_actions
            self.regret_sum[key] = regrets
            self.strategy_sum[key] = [0.0] * self.n_actions

        positive = [0.0] * self.n_actions
        norm = 0.0
        for idx in valid_indices:
            val = regrets[idx] if regrets[idx] > 0.0 else 0.0
            positive[idx] = val
            norm += val

        strategy = [0.0] * self.n_actions
        if norm > 0.0:
            for idx in valid_indices:
                strategy[idx] = positive[idx] / norm
        else:
            uniform = 1.0 / len(valid_indices)
            for idx in valid_indices:
                strategy[idx] = uniform
        return strategy

    def _sample_action(self, strategy: List[float], valid_indices: List[int]) -> int:
        r = self.rng.random()
        acc = 0.0
        for idx in valid_indices:
            acc += strategy[idx]
            if r <= acc:
                return idx
        return valid_indices[-1]

    def _cfr(self, table: PokerTable, traverser: int, depth: int = 0) -> float:
        if table.street == Street.SHOWDOWN:
            seat = table.seats[traverser]
            assert seat is not None
            return float(seat.stack - self.starting_stack) / float(self.big_blind)

        current_seat = table.action_seat
        if current_seat == -1 or depth > 36:
            seat = table.seats[traverser]
            assert seat is not None
            return float(seat.stack - self.starting_stack) / float(self.big_blind)

        legal = table.get_legal_actions(current_seat)
        valid_indices = legal_abstract_indices(legal)
        if table.raises_this_street >= self.max_raises_per_street:
            filtered = [i for i in valid_indices if i <= 1]
            if filtered:
                valid_indices = filtered

        key, _ = build_infoset_key(
            table,
            current_seat,
            rollouts=self.equity_rollouts,
            rng=self.rng,
        )
        strategy = self._get_strategy(key, valid_indices)

        if current_seat == traverser:
            util = [0.0] * self.n_actions
            node_util = 0.0
            for idx in valid_indices:
                next_table = copy.deepcopy(table)
                act, amt = abstract_to_concrete(idx, next_table, current_seat, legal)
                next_table.apply_action(current_seat, act, amt)
                util[idx] = self._cfr(next_table, traverser, depth + 1)
                node_util += strategy[idx] * util[idx]

            regrets = self.regret_sum[key]
            for idx in valid_indices:
                regrets[idx] = max(0.0, regrets[idx] + (util[idx] - node_util))
            return node_util

        if self.iterations > self.burn_in:
            strat_sum = self.strategy_sum[key]
            weight = float(self.iterations - self.burn_in)
            for idx in valid_indices:
                strat_sum[idx] += weight * strategy[idx]

        chosen = self._sample_action(strategy, valid_indices)
        act, amt = abstract_to_concrete(chosen, table, current_seat, legal)
        table.apply_action(current_seat, act, amt)
        return self._cfr(table, traverser, depth + 1)

    def _new_table(self) -> PokerTable:
        table = PokerTable(
            max_seats=self.num_players,
            small_blind=self.small_blind,
            big_blind=self.big_blind,
            starting_stack=self.starting_stack,
            rng=random.Random(self.rng.randint(0, 10**9)),
        )
        for i in range(self.num_players):
            table.seat_player(f"p{i}", f"P{i}", stack=self.starting_stack, is_bot=True)
        table.dealer_seat = self.rng.randrange(self.num_players)
        table.start_hand()
        return table

    def train(self, iterations: int, log_every: int = 200) -> None:
        start = time.perf_counter()
        for step in range(1, iterations + 1):
            self.iterations += 1
            traverser = step % self.num_players
            table = self._new_table()
            self._cfr(table, traverser)
            if log_every > 0 and step % log_every == 0:
                elapsed = time.perf_counter() - start
                rate = step / max(1e-6, elapsed)
                print(
                    f"iter={self.iterations} infosets={len(self.strategy_sum)} "
                    f"speed={rate:.1f} it/s elapsed={elapsed:.1f}s"
                )

    def export_average_policy(self) -> Dict[str, List[float]]:
        policy: Dict[str, List[float]] = {}
        for key, sums in self.strategy_sum.items():
            total = sum(sums)
            if total > 1e-9:
                policy[key] = [round(v / total, 5) for v in sums]
            else:
                regrets = self.regret_sum.get(key, [0.0] * self.n_actions)
                pos = [max(0.0, r) for r in regrets]
                p_tot = sum(pos)
                if p_tot > 1e-9:
                    policy[key] = [round(v / p_tot, 5) for v in pos]
        return policy

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        payload = {
            "iterations": self.iterations,
            "num_players": self.num_players,
            "small_blind": self.small_blind,
            "big_blind": self.big_blind,
            "infoset_count": len(self.strategy_sum),
            "policy": self.export_average_policy(),
            "regret_sum": self.regret_sum,
            "strategy_sum": self.strategy_sum,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f)

    def load(self, path: str) -> None:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.iterations = int(data.get("iterations", 0))
        self.regret_sum = data.get("regret_sum", {})
        self.strategy_sum = data.get("strategy_sum", {})


def main() -> None:
    parser = argparse.ArgumentParser(description="Train local-CPU 6-max MCCFR poker bot")
    parser.add_argument("--iterations", type=int, default=5000)
    parser.add_argument("--players", type=int, default=6)
    parser.add_argument("--rollouts", type=int, default=16)
    parser.add_argument("--burn-in", type=int, default=500)
    parser.add_argument("--output", type=str, default="checkpoints/cfr_policy.json")
    parser.add_argument("--resume", type=str, default="")
    parser.add_argument("--log-every", type=int, default=500)
    args = parser.parse_args()

    trainer = MCCFRTrainer(
        num_players=args.players,
        equity_rollouts=args.rollouts,
        burn_in=args.burn_in,
    )
    if args.resume and os.path.exists(args.resume):
        trainer.load(args.resume)
        print(f"Resumed from {args.resume} at iteration {trainer.iterations}")

    trainer.train(iterations=args.iterations, log_every=args.log_every)
    trainer.save(args.output)
    print(f"Saved checkpoint to {args.output} ({len(trainer.strategy_sum)} infosets)")


if __name__ == "__main__":
    main()
