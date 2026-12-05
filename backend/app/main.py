from __future__ import annotations

from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

from app.models import CreateRoomRequest, JoinRoomRequest, RoomSessionResponse
from app.rooms.manager import RoomManager

app = FastAPI(title="Poker Arena API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

manager = RoomManager()


@app.get("/health")
async def health() -> dict:
    return {"status": "ok", "active_rooms": len(manager.rooms)}


@app.post("/api/rooms", response_model=RoomSessionResponse)
async def create_room(payload: CreateRoomRequest) -> RoomSessionResponse:
    room, player_id, token, seat_idx = manager.create_room(
        nickname=payload.nickname,
        small_blind=payload.small_blind,
        big_blind=payload.big_blind,
        starting_stack=payload.starting_stack,
    )
    return RoomSessionResponse(
        room_code=room.code,
        player_id=player_id,
        token=token,
        seat_idx=seat_idx,
        is_host=True,
    )


@app.post("/api/rooms/{room_code}/join", response_model=RoomSessionResponse)
async def join_room(room_code: str, payload: JoinRoomRequest) -> RoomSessionResponse:
    try:
        room, player_id, token, seat_idx = manager.join_room(room_code, payload.nickname)
    except KeyError:
        raise HTTPException(status_code=404, detail="Room not found.")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    await manager.broadcast_state(room, notice=f"{payload.nickname.strip()} joined the table.")
    return RoomSessionResponse(
        room_code=room.code,
        player_id=player_id,
        token=token,
        seat_idx=seat_idx,
        is_host=False,
    )


@app.websocket("/ws/{room_code}")
async def room_websocket(
    websocket: WebSocket,
    room_code: str,
    token: str = Query(...),
) -> None:
    room = manager.get_room(room_code)
    if room is None:
        await websocket.close(code=4404)
        return

    player_id = manager.resolve_token(room, token)
    if player_id is None:
        await websocket.close(code=4401)
        return

    await manager.connect(room, player_id, websocket)
    try:
        while True:
            data = await websocket.receive_json()
            await manager.handle_message(room, player_id, data)
    except WebSocketDisconnect:
        await manager.disconnect(room, player_id, websocket)
    except Exception:
        await manager.disconnect(room, player_id, websocket)
