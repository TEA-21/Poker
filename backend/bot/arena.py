from __future__ import annotations

import argparse
import random
import time
from typing import Dict, List

from app.engine.game import PokerTable, Street
from bot.cfr_bot import CFRBot
from bot.heuristic_bot import LAGBot, RandomBot, TAGBot
from bot.interface import BaseBot


def make_bot(kind: str, checkpoint: str, seed: int) -> BaseBot:
    k = kind.lower().strip()
    if k == "cfr":
        return CFRBot(checkpoint_path=checkpoint, rollouts=40, seed=seed)
    if k == "tag":
        return TAGBot(rollouts=40, seed=seed)
    if k == "lag":
        return LAGBot(rollouts=30, seed=seed)
    if k == "random":
        return RandomBot(seed=seed)
    raise ValueError(f"Unknown bot type: {kind}")


def run_benchmark(
    lineup: List[str],
    hands: int = 500,
    checkpoint: str = "checkpoints/cfr_policy.json",
    small_blind: int = 10,
    big_blind: int = 20,
    starting_stack: int = 2000,
    seed: int = 123,
) -> Dict[str, dict]:
    n = len(lineup)
    rng = random.Random(seed)
    bots = [make_bot(kind, checkpoint, seed + i * 17) for i, kind in enumerate(lineup)]
    labels = [f"{kind}_{i}" for i, kind in enumerate(lineup)]

    net_chips = {label: 0 for label in labels}
    vpip_hands = {label: 0 for label in labels}
    pfr_hands = {label: 0 for label in labels}

    table = PokerTable(
        max_seats=n,
        small_blind=small_blind,
        big_blind=big_blind,
        starting_stack=starting_stack,
        rng=rng,
    )
    for i, label in enumerate(labels):
        table.seat_player(label, label, stack=starting_stack, is_bot=True, bot_type=lineup[i])

    t0 = time.perf_counter()
    for _ in range(hands):
        for s in table.seats:
            assert s is not None
            s.stack = starting_stack

        table.start_hand()
        preflop_vpip = set()
        preflop_pfr = set()

        while table.street != Street.SHOWDOWN and table.action_seat != -1:
            seat_idx = table.action_seat
            seat = table.seats[seat_idx]
            assert seat is not None
            act, amt = bots[seat_idx].act(table, seat_idx)
            if table.street == Street.PREFLOP:
                if act in ("call", "raise", "bet"):
                    preflop_vpip.add(seat.player_id)
                if act in ("raise", "bet"):
                    preflop_pfr.add(seat.player_id)
            table.apply_action(seat_idx, act, amt)

        for s in table.seats:
            assert s is not None
            net_chips[s.player_id] += s.stack - starting_stack
            if s.player_id in preflop_vpip:
                vpip_hands[s.player_id] += 1
            if s.player_id in preflop_pfr:
                pfr_hands[s.player_id] += 1

    elapsed = time.perf_counter() - t0
    results: Dict[str, dict] = {}
    for label in labels:
        bb_won = net_chips[label] / float(big_blind)
        bb_per_100 = (bb_won / max(1, hands)) * 100.0
        results[label] = {
            "net_chips": net_chips[label],
            "bb_per_100": round(bb_per_100, 2),
            "vpip_pct": round((vpip_hands[label] / max(1, hands)) * 100.0, 1),
            "pfr_pct": round((pfr_hands[label] / max(1, hands)) * 100.0, 1),
        }

    results["_meta"] = {
        "hands": hands,
        "elapsed_sec": round(elapsed, 2),
        "hands_per_sec": round(hands / max(1e-6, elapsed), 1),
    }
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark 6-max poker bots headlessly")
    parser.add_argument("--hands", type=int, default=500)
    parser.add_argument("--lineup", type=str, default="cfr,tag,tag,lag,lag,random")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/cfr_policy.json")
    parser.add_argument("--seed", type=int, default=123)
    args = parser.parse_args()

    lineup = [x.strip() for x in args.lineup.split(",") if x.strip()]
    stats = run_benchmark(lineup=lineup, hands=args.hands, checkpoint=args.checkpoint, seed=args.seed)
    meta = stats.pop("_meta")
    print(f"Completed {meta['hands']} hands in {meta['elapsed_sec']}s ({meta['hands_per_sec']} hands/s)")
    print(f"{'Seat/Bot':<14} {'Net Chips':>10} {'bb/100':>10} {'VPIP%':>8} {'PFR%':>8}")
    print("-" * 54)
    for label, row in stats.items():
        print(
            f"{label:<14} {row['net_chips']:>10} {row['bb_per_100']:>10.2f} "
            f"{row['vpip_pct']:>8.1f} {row['pfr_pct']:>8.1f}"
        )


if __name__ == "__main__":
    main()
