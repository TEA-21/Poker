import random

from app.engine.cards import card_from_str, describe_hand, evaluate_hand
from app.engine.game import PokerTable, Street
from bot.arena import run_benchmark
from bot.heuristic_bot import TAGBot
from bot.trainer import MCCFRTrainer


def parse_cards(codes):
    return [card_from_str(c) for c in codes]


def test_hand_rankings_order():
    hands = [
        parse_cards(["2c", "5d", "7h", "9s", "Jc", "Kd", "3h"]),
        parse_cards(["Ah", "Ad", "3c", "7s", "9d", "2c", "5h"]),
        parse_cards(["Kh", "Kd", "9c", "9s", "2d", "4c", "6h"]),
        parse_cards(["Qh", "Qd", "Qc", "4s", "8d", "2c", "6h"]),
        parse_cards(["Ah", "2d", "3c", "4s", "5d", "Kc", "9h"]),
        parse_cards(["2h", "5h", "8h", "Jh", "Kh", "3c", "9d"]),
        parse_cards(["Jh", "Jd", "Jc", "8s", "8d", "2c", "Ah"]),
        parse_cards(["Th", "Td", "Tc", "Ts", "2d", "Ac", "9h"]),
        parse_cards(["9s", "Ts", "Js", "Qs", "Ks", "2c", "3d"]),
    ]
    scores = [evaluate_hand(h) for h in hands]
    for i in range(len(scores) - 1):
        assert scores[i] < scores[i + 1], f"Ranking failed between {i} and {i + 1}"


def test_wheel_straight_and_two_trips_full_house():
    score, name = describe_hand(parse_cards(["As", "2d", "3c", "4h", "5s", "Kd", "9c"]))
    assert name == "Straight"
    assert score > evaluate_hand(parse_cards(["Ac", "Ad", "Ah", "Ks", "Qd", "2c", "3h"]))

    fh_score, fh_name = describe_hand(parse_cards(["Ks", "Kd", "Kc", "Qs", "Qd", "Qc", "2h"]))
    assert fh_name == "Full House"
    lower_fh = evaluate_hand(parse_cards(["Ks", "Kd", "Kc", "Js", "Jd", "2c", "3h"]))
    assert fh_score > lower_fh


def test_side_pots_and_chip_conservation():
    table = PokerTable(max_seats=3, small_blind=10, big_blind=20, starting_stack=1000, rng=random.Random(7))
    table.seat_player("a", "A", stack=100)
    table.seat_player("b", "B", stack=500)
    table.seat_player("c", "C", stack=1000)
    initial_total = sum(s.stack for s in table.seats if s)

    table.start_hand()
    while table.street != Street.SHOWDOWN:
        idx = table.action_seat
        legal = table.get_legal_actions(idx)
        if legal.can_raise:
            table.apply_action(idx, "raise", legal.max_raise_to)
        elif legal.can_check:
            table.apply_action(idx, "check")
        else:
            table.apply_action(idx, "call")

    final_total = sum(s.stack for s in table.seats if s)
    assert final_total == initial_total


def test_mid_game_join_and_rebuy():
    table = PokerTable(max_seats=6, small_blind=10, big_blind=20, starting_stack=2000, rng=random.Random(11))
    table.seat_player("p1", "Alice")
    table.seat_player("p2", "Bob")
    assert table.start_hand()

    seat_c = table.seat_player("p3", "Charlie")
    assert table.seats[seat_c].waiting_for_next_hand is True
    assert table.seats[seat_c].in_hand is False

    table.apply_action(table.action_seat, "fold")
    assert table.street == Street.SHOWDOWN

    table.seats[0].stack = 0
    new_stack = table.rebuy_player("p1")
    assert new_stack == 2000

    assert table.start_hand()
    assert table.seats[seat_c].in_hand is True


def test_trainer_and_arena_smoke(tmp_path):
    trainer = MCCFRTrainer(num_players=6, equity_rollouts=6, seed=1)
    trainer.train(iterations=25, log_every=0)
    ckpt = tmp_path / "test_policy.json"
    trainer.save(str(ckpt))

    stats = run_benchmark(
        lineup=["cfr", "tag", "lag", "random", "tag", "cfr"],
        hands=40,
        checkpoint=str(ckpt),
        seed=5,
    )
    assert stats["_meta"]["hands"] == 40
    total_net = sum(v["net_chips"] for k, v in stats.items() if k != "_meta")
    assert total_net == 0
