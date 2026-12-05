from dataclasses import dataclass


@dataclass(frozen=True)
class GameConfig:
    max_seats: int = 6
    default_small_blind: int = 10
    default_big_blind: int = 20
    default_starting_stack: int = 2000
    turn_timeout_seconds: int = 30
    bot_delay_min_seconds: float = 0.45
    bot_delay_max_seconds: float = 0.90
    hand_end_delay_seconds: float = 4.0
    default_checkpoint_path: str = "checkpoints/cfr_policy.json"


CONFIG = GameConfig()
