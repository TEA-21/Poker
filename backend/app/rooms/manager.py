from __future__ import annotations

import asyncio
import os
import random
import secrets
import string
import time
from dataclasses import dataclass, field
from typing import Dict, Optional, Set

from fastapi import WebSocket

from app.config import CONFIG
from app.engine.game import PokerTable, Street
from bot.cfr_bot import CFRBot
from bot.heuristic_bot import LAGBot, TAGBot
from bot.interface import BaseBot

BOT_NAMES = ("Kestrel", "Vektor", "Mantis", "Cobalt", "Rook", "Viper", "Onyx", "Atlas")


def _generate_room_code(existing: Set[str]) -> str:
    alphabet = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
    while True:
        code = "".join(secrets.choice(alphabet) for _ in range(6))
        if code not in existing:
            return code


@dataclass
class Room:
    code: str
    host_player_id: str
    table: PokerTable
    tokens: Dict[str, str] = field(default_factory=dict)
    player_to_token: Dict[str, str] = field(default_factory=dict)
    sockets: Dict[str, WebSocket] = field(default_factory=dict)
    bots: Dict[str, BaseBot] = field(default_factory=dict)
    turn_deadline: Optional[float] = None
    turn_task: Optional[asyncio.Task] = None
    bot_task: Optional[asyncio.Task] = None
    next_hand_task: Optional[asyncio.Task] = None
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    auto_deal: bool = False
    bot_counter: int = 0

    def cancel_timers(self) -> None:
        for attr in ("turn_task", "bot_task", "next_hand_task"):
            task = getattr(self, attr)
            if task and not task.done():
                task.cancel()
            setattr(self, attr, None)
        self.turn_deadline = None


class RoomManager:
    def __init__(self, checkpoint_path: Optional[str] = None) -> None:
        self.rooms: Dict[str, Room] = {}
        self.checkpoint_path = checkpoint_path or CONFIG.default_checkpoint_path
        self._shared_cfr_policy_path = (
            self.checkpoint_path if os.path.exists(self.checkpoint_path) else None
        )

    def _create_bot_instance(self, bot_type: str) -> BaseBot:
        kind = (bot_type or "cfr").lower().strip()
        if kind == "tag":
            return TAGBot(rollouts=80)
        if kind == "lag":
            return LAGBot(rollouts=60)
        return CFRBot(checkpoint_path=self._shared_cfr_policy_path, rollouts=80)

    def create_room(
        self,
        nickname: str,
        small_blind: int,
        big_blind: int,
        starting_stack: int,
    ) -> tuple[Room, str, str, int]:
        if big_blind < small_blind:
            big_blind = small_blind * 2
        code = _generate_room_code(set(self.rooms.keys()))
        table = PokerTable(
            max_seats=CONFIG.max_seats,
            small_blind=small_blind,
            big_blind=big_blind,
            starting_stack=starting_stack,
        )
        player_id = f"p_{secrets.token_hex(6)}"
        token = secrets.token_urlsafe(24)
        seat_idx = table.seat_player(player_id, nickname.strip(), stack=starting_stack)

        room = Room(code=code, host_player_id=player_id, table=table)
        room.tokens[token] = player_id
        room.player_to_token[player_id] = token
        self.rooms[code] = room
        return room, player_id, token, seat_idx

    def join_room(self, room_code: str, nickname: str) -> tuple[Room, str, str, int]:
        room = self.rooms.get(room_code.upper().strip())
        if room is None:
            raise KeyError("Room not found.")
        player_id = f"p_{secrets.token_hex(6)}"
        token = secrets.token_urlsafe(24)
        seat_idx = room.table.seat_player(player_id, nickname.strip(), stack=room.table.starting_stack)
        room.tokens[token] = player_id
        room.player_to_token[player_id] = token
        return room, player_id, token, seat_idx

    def get_room(self, room_code: str) -> Optional[Room]:
        return self.rooms.get(room_code.upper().strip())

    def resolve_token(self, room: Room, token: str) -> Optional[str]:
        return room.tokens.get(token)

    async def connect(self, room: Room, player_id: str, websocket: WebSocket) -> None:
        await websocket.accept()
        async with room.lock:
            old_ws = room.sockets.get(player_id)
            if old_ws and old_ws is not websocket:
                try:
                    await old_ws.close(code=4000)
                except Exception:
                    pass
            room.sockets[player_id] = websocket
            seat = room.table.get_seat_by_player(player_id)
            if seat is not None:
                seat.connected = True
        await self.broadcast_state(room)

    async def disconnect(self, room: Room, player_id: str, websocket: WebSocket) -> None:
        async with room.lock:
            if room.sockets.get(player_id) is websocket:
                del room.sockets[player_id]
                seat = room.table.get_seat_by_player(player_id)
                if seat is not None:
                    seat.connected = False
            human_connected = any(
                s is not None and not s.is_bot and s.connected for s in room.table.seats
            )
            human_seated = any(s is not None and not s.is_bot for s in room.table.seats)
            if not human_seated:
                room.cancel_timers()
                self.rooms.pop(room.code, None)
                return
            if not human_connected:
                room.auto_deal = False
        await self.broadcast_state(room)

    def _build_state_payload(self, room: Room, viewer_player_id: str) -> dict:
        seat = room.table.get_seat_by_player(viewer_player_id)
        viewer_seat = seat.seat_idx if seat else None
        obs = room.table.get_observation(viewer_seat=viewer_seat)
        remaining = 0.0
        if room.turn_deadline is not None:
            remaining = max(0.0, round(room.turn_deadline - time.time(), 1))
        return {
            "type": "state",
            "room_code": room.code,
            "host_player_id": room.host_player_id,
            "you_player_id": viewer_player_id,
            "is_host": viewer_player_id == room.host_player_id,
            "turn_timeout_seconds": CONFIG.turn_timeout_seconds,
            "turn_remaining_seconds": remaining,
            "auto_deal": room.auto_deal,
            "can_start": room.table.can_start_hand(),
            "table": obs,
        }

    async def broadcast_state(self, room: Room, notice: Optional[str] = None) -> None:
        dead: list[str] = []
        for pid, ws in list(room.sockets.items()):
            payload = self._build_state_payload(room, pid)
            if notice:
                payload["notice"] = notice
            try:
                await ws.send_json(payload)
            except Exception:
                dead.append(pid)
        for pid in dead:
            room.sockets.pop(pid, None)

    async def send_error(self, room: Room, player_id: str, message: str) -> None:
        ws = room.sockets.get(player_id)
        if ws:
            try:
                await ws.send_json({"type": "error", "message": message})
            except Exception:
                pass

    async def handle_message(self, room: Room, player_id: str, data: dict) -> None:
        msg_type = data.get("type")
        if msg_type == "ping":
            ws = room.sockets.get(player_id)
            if ws:
                await ws.send_json({"type": "pong"})
            return

        notice: Optional[str] = None
        async with room.lock:
            try:
                if msg_type == "add_bot":
                    if player_id != room.host_player_id:
                        raise PermissionError("Only the host can add bots.")
                    bot_type = str(data.get("bot_type") or "cfr").lower()
                    bot_id = f"bot_{secrets.token_hex(4)}"
                    room.bot_counter += 1
                    used_names = {s.name for s in room.table.seats if s is not None}
                    default_name = next((n for n in BOT_NAMES if n not in used_names), f"Bot {room.bot_counter}")
                    bot_name = (data.get("bot_name") or default_name).strip()[:20]
                    room.table.seat_player(
                        bot_id,
                        bot_name,
                        stack=room.table.starting_stack,
                        is_bot=True,
                        bot_type=bot_type,
                    )
                    room.bots[bot_id] = self._create_bot_instance(bot_type)
                    notice = f"{bot_name} ({bot_type.upper()}) joined the table."

                elif msg_type == "remove_bot":
                    if player_id != room.host_player_id:
                        raise PermissionError("Only the host can remove bots.")
                    target_id = str(data.get("player_id") or "")
                    seat = room.table.get_seat_by_player(target_id)
                    if seat is None or not seat.is_bot:
                        raise ValueError("Bot not found.")
                    removed_name = seat.name
                    room.table.remove_player(target_id)
                    room.bots.pop(target_id, None)
                    notice = f"{removed_name} left the table."
                    self._schedule_after_state_change(room)

                elif msg_type == "update_settings":
                    if player_id != room.host_player_id:
                        raise PermissionError("Only the host can update table settings.")
                    if room.table.street not in (Street.WAITING, Street.SHOWDOWN):
                        raise ValueError("Finish the current hand before changing blinds.")
                    sb = int(data.get("small_blind") or room.table.small_blind)
                    bb = int(data.get("big_blind") or room.table.big_blind)
                    stack = int(data.get("starting_stack") or room.table.starting_stack)
                    if sb < 1 or bb < sb or stack < bb * 5:
                        raise ValueError("Invalid blinds or starting stack.")
                    room.table.small_blind = sb
                    room.table.big_blind = bb
                    room.table.starting_stack = stack
                    notice = f"Blinds updated to {sb}/{bb} (stack {stack})."

                elif msg_type == "start_game":
                    if player_id != room.host_player_id:
                        raise PermissionError("Only the host can start the table.")
                    if room.table.street not in (Street.WAITING, Street.SHOWDOWN):
                        raise ValueError("Hand already in progress.")
                    room.auto_deal = True
                    self._start_next_hand_locked(room)

                elif msg_type == "action":
                    seat = room.table.get_seat_by_player(player_id)
                    if seat is None:
                        raise ValueError("You are not seated.")
                    act = str(data.get("action") or "")
                    amt = int(data.get("amount") or 0)
                    room.table.apply_action(seat.seat_idx, act, amt)
                    self._schedule_after_state_change(room)

                elif msg_type == "rebuy":
                    new_stack = room.table.rebuy_player(player_id)
                    seat = room.table.get_seat_by_player(player_id)
                    notice = f"{seat.name if seat else 'Player'} topped up to {new_stack}."
                    if room.auto_deal and room.table.street in (Street.WAITING, Street.SHOWDOWN):
                        if room.table.can_start_hand() and (room.next_hand_task is None or room.next_hand_task.done()):
                            room.next_hand_task = asyncio.create_task(self._delayed_next_hand(room, 1.5))

                elif msg_type == "sit_out":
                    seat = room.table.get_seat_by_player(player_id)
                    if seat is not None:
                        seat.sitting_out = not seat.sitting_out
                        notice = f"{seat.name} is {'sitting out' if seat.sitting_out else 'back in'}."

                elif msg_type == "leave":
                    seat = room.table.get_seat_by_player(player_id)
                    name = seat.name if seat else "Player"
                    room.table.remove_player(player_id)
                    tok = room.player_to_token.pop(player_id, None)
                    if tok:
                        room.tokens.pop(tok, None)
                    if player_id == room.host_player_id:
                        next_human = next((s for s in room.table.seats if s is not None and not s.is_bot), None)
                        if next_human:
                            room.host_player_id = next_human.player_id
                        else:
                            room.cancel_timers()
                            self.rooms.pop(room.code, None)
                            return
                    notice = f"{name} left the table."
                    self._schedule_after_state_change(room)

                else:
                    raise ValueError(f"Unsupported message type: {msg_type}")

            except Exception as exc:
                await self.send_error(room, player_id, str(exc))
                return

        await self.broadcast_state(room, notice=notice)

    def _start_next_hand_locked(self, room: Room) -> None:
        room.cancel_timers()
        for s in room.table.seats:
            if s is not None and s.is_bot and s.stack == 0:
                s.stack = room.table.starting_stack
        started = room.table.start_hand()
        if started:
            self._schedule_after_state_change(room)

    def _schedule_after_state_change(self, room: Room) -> None:
        if room.turn_task and not room.turn_task.done():
            room.turn_task.cancel()
        if room.bot_task and not room.bot_task.done():
            room.bot_task.cancel()
        room.turn_deadline = None

        if room.table.street == Street.SHOWDOWN:
            if room.auto_deal:
                if room.next_hand_task and not room.next_hand_task.done():
                    room.next_hand_task.cancel()
                room.next_hand_task = asyncio.create_task(
                    self._delayed_next_hand(room, CONFIG.hand_end_delay_seconds)
                )
            return

        if room.table.street == Street.WAITING or room.table.action_seat == -1:
            return

        active_seat = room.table.seats[room.table.action_seat]
        if active_seat is None:
            return

        if active_seat.is_bot:
            room.bot_task = asyncio.create_task(
                self._run_bot_turn(room, room.table.hand_number, active_seat.seat_idx, active_seat.player_id)
            )
        else:
            room.turn_deadline = time.time() + CONFIG.turn_timeout_seconds
            room.turn_task = asyncio.create_task(
                self._run_turn_timer(room, room.table.hand_number, active_seat.seat_idx, CONFIG.turn_timeout_seconds)
            )

    async def _run_turn_timer(self, room: Room, hand_number: int, seat_idx: int, timeout: int) -> None:
        try:
            await asyncio.sleep(timeout)
        except asyncio.CancelledError:
            return

        async with room.lock:
            if (
                room.code not in self.rooms
                or room.table.hand_number != hand_number
                or room.table.action_seat != seat_idx
                or room.table.street in (Street.WAITING, Street.SHOWDOWN)
            ):
                return
            legal = room.table.get_legal_actions(seat_idx)
            auto_action = "check" if legal.can_check else "fold"
            room.table.apply_action(seat_idx, auto_action, 0)
            self._schedule_after_state_change(room)

        await self.broadcast_state(room, notice="Turn timer expired.")

    async def _run_bot_turn(self, room: Room, hand_number: int, seat_idx: int, bot_id: str) -> None:
        delay = random.uniform(CONFIG.bot_delay_min_seconds, CONFIG.bot_delay_max_seconds)
        try:
            await asyncio.sleep(delay)
        except asyncio.CancelledError:
            return

        async with room.lock:
            if (
                room.code not in self.rooms
                or room.table.hand_number != hand_number
                or room.table.action_seat != seat_idx
                or room.table.street in (Street.WAITING, Street.SHOWDOWN)
            ):
                return
            bot = room.bots.get(bot_id)
            if bot is None:
                bot = self._create_bot_instance("cfr")
                room.bots[bot_id] = bot
            act, amt = await asyncio.to_thread(bot.act, room.table, seat_idx)
            room.table.apply_action(seat_idx, act, amt)
            self._schedule_after_state_change(room)

        await self.broadcast_state(room)

    async def _delayed_next_hand(self, room: Room, delay: float) -> None:
        try:
            await asyncio.sleep(delay)
        except asyncio.CancelledError:
            return

        async with room.lock:
            if room.code not in self.rooms or not room.auto_deal:
                return
            if room.table.street not in (Street.WAITING, Street.SHOWDOWN):
                return
            self._start_next_hand_locked(room)

        await self.broadcast_state(room)
