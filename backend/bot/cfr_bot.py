from __future__ import annotations

import json
import os
import random
from typing import Dict, List, Optional, Tuple

from app.engine.game import PokerTable
from bot.abstraction import (
    ABSTRACT_ACTIONS,
    abstract_to_concrete,
    build_infoset_key,
    legal_abstract_indices,
)
from bot.heuristic_bot import TAGBot
from bot.interface import BaseBot


class CFRBot(BaseBot):
    name = "CFRBot"

    def __init__(
        self,
        checkpoint_path: Optional[str] = None,
        rollouts: int = 80,
        seed: Optional[int] = None,
    ) -> None:
        self.rollouts = rollouts
        self.rng = random.Random(seed)
        self.policy: Dict[str, List[float]] = {}
        self.fallback = TAGBot(rollouts=rollouts, seed=seed)
        if checkpoint_path and os.path.exists(checkpoint_path):
            self.load(checkpoint_path)

    def load(self, checkpoint_path: str) -> None:
        with open(checkpoint_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.policy = data.get("policy", {})

    def act(self, table: PokerTable, seat_idx: int) -> Tuple[str, int]:
        legal = table.get_legal_actions(seat_idx)
        key, _ = build_infoset_key(table, seat_idx, rollouts=self.rollouts, rng=self.rng)
        probs = self.policy.get(key)
        if not probs or len(probs) != len(ABSTRACT_ACTIONS):
            return self.fallback.act(table, seat_idx)

        valid_indices = legal_abstract_indices(legal)
        weights = [max(0.0, probs[i]) for i in valid_indices]
        total = sum(weights)
        if total <= 1e-9:
            return self.fallback.act(table, seat_idx)

        pick = self.rng.random() * total
        acc = 0.0
        chosen_idx = valid_indices[-1]
        for idx, w in zip(valid_indices, weights):
            acc += w
            if pick <= acc:
                chosen_idx = idx
                break

        return abstract_to_concrete(chosen_idx, table, seat_idx, legal)
