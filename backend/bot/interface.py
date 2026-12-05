from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Tuple

from app.engine.game import PokerTable


@dataclass(frozen=True)
class ActionDecision:
    action: str
    amount: int = 0


class BaseBot(ABC):
    name: str = "BaseBot"

    @abstractmethod
    def act(self, table: PokerTable, seat_idx: int) -> Tuple[str, int]:
        raise NotImplementedError
