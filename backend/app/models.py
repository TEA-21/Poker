from __future__ import annotations

from typing import Literal, Optional
from pydantic import BaseModel, Field


class CreateRoomRequest(BaseModel):
    nickname: str = Field(..., min_length=1, max_length=20)
    small_blind: int = Field(default=10, ge=1, le=10000)
    big_blind: int = Field(default=20, ge=2, le=20000)
    starting_stack: int = Field(default=2000, ge=100, le=1000000)


class JoinRoomRequest(BaseModel):
    nickname: str = Field(..., min_length=1, max_length=20)


class RoomSessionResponse(BaseModel):
    room_code: str
    player_id: str
    token: str
    seat_idx: int
    is_host: bool


class ClientActionPayload(BaseModel):
    type: Literal[
        "action",
        "start_game",
        "add_bot",
        "remove_bot",
        "rebuy",
        "sit_out",
        "leave",
        "update_settings",
        "ping",
    ]
    action: Optional[str] = None
    amount: Optional[int] = 0
    bot_type: Optional[str] = "cfr"
    bot_name: Optional[str] = None
    player_id: Optional[str] = None
    small_blind: Optional[int] = None
    big_blind: Optional[int] = None
    starting_stack: Optional[int] = None
