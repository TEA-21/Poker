import crypto from "node:crypto";
import fs from "node:fs";
import { WebSocket } from "ws";
import { CONFIG } from "../config";
import { CFRBot } from "../bot/cfrBot";
import { LAGBot, TAGBot } from "../bot/heuristicBot";
import { BaseBot } from "../bot/interface";
import { NeuralBot } from "../bot/neuralBot";
import { OpponentTracker } from "../bot/opponentModel";
import { PokerTable, Street } from "../engine/game";

const BOT_NAMES = ["Kestrel", "Vektor", "Mantis", "Cobalt", "Rook", "Viper", "Onyx", "Atlas"];

function generateRoomCode(existing: Set<string>): string {
  const alphabet = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789";
  for (;;) {
    let code = "";
    const bytes = crypto.randomBytes(6);
    for (let i = 0; i < 6; i++) {
      code += alphabet[bytes[i] % alphabet.length];
    }
    if (!existing.has(code)) {
      return code;
    }
  }
}

export class Room {
  public readonly code: string;
  public hostPlayerId: string;
  public readonly table: PokerTable;
  public readonly tracker = new OpponentTracker();
  public readonly tokens = new Map<string, string>();
  public readonly playerToToken = new Map<string, string>();
  public readonly sockets = new Map<string, WebSocket>();
  public readonly bots = new Map<string, BaseBot>();
  public turnDeadlineMs: number | null = null;
  public turnTimer: ReturnType<typeof setTimeout> | null = null;
  public botTimer: ReturnType<typeof setTimeout> | null = null;
  public nextHandTimer: ReturnType<typeof setTimeout> | null = null;
  public autoDeal = false;
  public botCounter = 0;

  constructor(code: string, hostPlayerId: string, table: PokerTable) {
    this.code = code;
    this.hostPlayerId = hostPlayerId;
    this.table = table;
  }

  cancelTimers(): void {
    if (this.turnTimer !== null) {
      clearTimeout(this.turnTimer);
      this.turnTimer = null;
    }
    if (this.botTimer !== null) {
      clearTimeout(this.botTimer);
      this.botTimer = null;
    }
    if (this.nextHandTimer !== null) {
      clearTimeout(this.nextHandTimer);
      this.nextHandTimer = null;
    }
    this.turnDeadlineMs = null;
  }
}

export class RoomManager {
  public readonly rooms = new Map<string, Room>();
  private readonly checkpointPath: string | null;
  private readonly neuralCheckpointPath: string | null;

  constructor(checkpointPath?: string, neuralCheckpointPath?: string) {
    const resolved = checkpointPath ?? CONFIG.defaultCheckpointPath;
    this.checkpointPath = fs.existsSync(resolved) ? resolved : null;
    const resolvedNeural = neuralCheckpointPath ?? CONFIG.defaultNeuralCheckpointPath;
    this.neuralCheckpointPath = fs.existsSync(resolvedNeural) ? resolvedNeural : null;
  }

  private createBotInstance(botType: string): BaseBot {
    const kind = (botType || "cfr").toLowerCase().trim();
    if (kind === "neural" || kind === "nn") {
      return new NeuralBot(this.neuralCheckpointPath, 48);
    }
    if (kind === "tag") {
      return new TAGBot(80);
    }
    if (kind === "lag") {
      return new LAGBot(60);
    }
    return new CFRBot(this.checkpointPath, 80);
  }

  createRoom(
    nickname: string,
    smallBlind: number,
    bigBlind: number,
    startingStack: number
  ): { room: Room; playerId: string; token: string; seatIdx: number } {
    const cleanName = nickname.trim().slice(0, 20);
    if (!cleanName) {
      throw new Error("Nickname is required.");
    }
    const sb = Math.trunc(smallBlind);
    let bb = Math.trunc(bigBlind);
    const stack = Math.trunc(startingStack);
    if (!Number.isFinite(sb) || sb < 1 || sb > 10000) {
      throw new Error("Small blind must be between 1 and 10,000.");
    }
    if (!Number.isFinite(bb) || bb < 2 || bb > 20000) {
      throw new Error("Big blind must be between 2 and 20,000.");
    }
    if (bb < sb) {
      bb = sb * 2;
    }
    if (!Number.isFinite(stack) || stack < Math.max(100, bb * 5) || stack > 1000000) {
      throw new Error(`Starting stack must be at least ${Math.max(100, bb * 5)}.`);
    }

    const code = generateRoomCode(new Set(this.rooms.keys()));
    const table = new PokerTable({
      maxSeats: CONFIG.maxSeats,
      smallBlind: sb,
      bigBlind: bb,
      startingStack: stack
    });
    const playerId = `p_${crypto.randomBytes(6).toString("hex")}`;
    const token = crypto.randomBytes(24).toString("base64url");
    const seatIdx = table.seatPlayer(playerId, cleanName, { stack, balanced: true });

    const room = new Room(code, playerId, table);
    room.tokens.set(token, playerId);
    room.playerToToken.set(playerId, token);
    this.rooms.set(code, room);
    return { room, playerId, token, seatIdx };
  }

  joinRoom(
    roomCode: string,
    nickname: string
  ): { room: Room; playerId: string; token: string; seatIdx: number } {
    const cleanName = nickname.trim().slice(0, 20);
    if (!cleanName) {
      throw new Error("Nickname is required.");
    }
    const room = this.rooms.get(roomCode.toUpperCase().trim());
    if (!room) {
      const err = new Error("Room not found.");
      (err as Error & { statusCode?: number }).statusCode = 404;
      throw err;
    }
    const playerId = `p_${crypto.randomBytes(6).toString("hex")}`;
    const token = crypto.randomBytes(24).toString("base64url");
    const seatIdx = room.table.seatPlayer(playerId, cleanName, {
      stack: room.table.startingStack,
      balanced: true
    });
    room.tokens.set(token, playerId);
    room.playerToToken.set(playerId, token);
    return { room, playerId, token, seatIdx };
  }

  getRoom(roomCode: string): Room | null {
    return this.rooms.get(roomCode.toUpperCase().trim()) ?? null;
  }

  resolveToken(room: Room, token: string): string | null {
    return room.tokens.get(token) ?? null;
  }

  connect(room: Room, playerId: string, ws: WebSocket): void {
    const oldWs = room.sockets.get(playerId);
    if (oldWs && oldWs !== ws) {
      try {
        oldWs.close(4000, "Superseded by newer session");
      } catch {
        // ignore close failure on stale socket
      }
    }
    room.sockets.set(playerId, ws);
    const seat = room.table.getSeatByPlayer(playerId);
    if (seat) {
      seat.connected = true;
    }

    if (
      room.autoDeal &&
      room.table.street === Street.SHOWDOWN &&
      room.nextHandTimer === null &&
      room.table.canStartHand()
    ) {
      this.scheduleNextHand(room, 1500);
    }

    this.broadcastState(room);
  }

  disconnect(room: Room, playerId: string, ws: WebSocket): void {
    if (room.sockets.get(playerId) === ws) {
      room.sockets.delete(playerId);
      const seat = room.table.getSeatByPlayer(playerId);
      if (seat) {
        seat.connected = false;
      }
    }

    const humanSeated = room.table.seats.some((s) => s !== null && !s.isBot);
    if (!humanSeated) {
      room.cancelTimers();
      this.rooms.delete(room.code);
      return;
    }

    this.broadcastState(room);
  }

  private buildStatePayload(room: Room, viewerPlayerId: string) {
    const seat = room.table.getSeatByPlayer(viewerPlayerId);
    const viewerSeat = seat ? seat.seatIdx : null;
    const obs = room.table.getObservation(viewerSeat);
    const remaining =
      room.turnDeadlineMs !== null
        ? Math.max(0, Math.round(((room.turnDeadlineMs - Date.now()) / 1000) * 10) / 10)
        : 0;
    const playerStats: Record<string, { hands: number; vpip: number; pfr: number; af: number }> = {};
    for (const s of room.table.seats) {
      if (s) {
        playerStats[s.playerId] = room.tracker.getPlayerHud(s.playerId);
      }
    }
    return {
      type: "state",
      room_code: room.code,
      host_player_id: room.hostPlayerId,
      you_player_id: viewerPlayerId,
      is_host: viewerPlayerId === room.hostPlayerId,
      turn_timeout_seconds: CONFIG.turnTimeoutSeconds,
      turn_remaining_seconds: remaining,
      auto_deal: room.autoDeal,
      can_start: room.table.canStartHand(),
      player_stats: playerStats,
      table: obs
    };
  }

  broadcastState(room: Room, notice?: string): void {
    const dead: string[] = [];
    for (const [pid, ws] of room.sockets.entries()) {
      if (ws.readyState !== WebSocket.OPEN) {
        dead.push(pid);
        continue;
      }
      const payload: Record<string, unknown> = this.buildStatePayload(room, pid);
      if (notice) {
        payload.notice = notice;
      }
      try {
        ws.send(JSON.stringify(payload));
      } catch {
        dead.push(pid);
      }
    }
    for (const pid of dead) {
      room.sockets.delete(pid);
    }
  }

  sendError(room: Room, playerId: string, message: string): void {
    const ws = room.sockets.get(playerId);
    if (ws && ws.readyState === WebSocket.OPEN) {
      try {
        ws.send(JSON.stringify({ type: "error", message }));
      } catch {
        // ignore send error
      }
    }
  }

  handleMessage(room: Room, playerId: string, data: Record<string, unknown>): void {
    const msgType = typeof data.type === "string" ? data.type : "";
    if (msgType === "ping") {
      const ws = room.sockets.get(playerId);
      if (ws && ws.readyState === WebSocket.OPEN) {
        ws.send(JSON.stringify({ type: "pong" }));
      }
      return;
    }

    let notice: string | undefined;
    try {
      if (msgType === "add_bot") {
        if (playerId !== room.hostPlayerId) {
          throw new Error("Only the host can add bots.");
        }
        const botType = String(data.bot_type || "cfr").toLowerCase();
        const botId = `bot_${crypto.randomBytes(4).toString("hex")}`;
        room.botCounter += 1;
        const usedNames = new Set(
          room.table.seats.filter((s) => s !== null).map((s) => s!.name)
        );
        const defaultName =
          BOT_NAMES.find((n) => !usedNames.has(n)) ?? `Bot ${room.botCounter}`;
        const botName = String(data.bot_name || defaultName).trim().slice(0, 20) || defaultName;
        const preferredSeat =
          typeof data.seat_idx === "number" && Number.isInteger(data.seat_idx)
            ? data.seat_idx
            : undefined;
        room.table.seatPlayer(botId, botName, {
          stack: room.table.startingStack,
          isBot: true,
          botType,
          preferredSeat,
          balanced: preferredSeat === undefined
        });
        room.bots.set(botId, this.createBotInstance(botType));
        const label = botType === "neural" ? "NN" : botType.toUpperCase();
        notice = `${botName} (${label}) joined the table.`;
      } else if (msgType === "remove_bot") {
        if (playerId !== room.hostPlayerId) {
          throw new Error("Only the host can remove bots.");
        }
        const targetId = String(data.player_id || "");
        const seat = room.table.getSeatByPlayer(targetId);
        if (!seat || !seat.isBot) {
          throw new Error("Bot not found.");
        }
        const removedName = seat.name;
        const wasActionSeat = room.table.actionSeat === seat.seatIdx;
        room.table.removePlayer(targetId);
        room.bots.delete(targetId);
        notice = `${removedName} left the table.`;
        if (wasActionSeat || room.table.street === Street.SHOWDOWN || room.table.actionSeat === -1) {
          this.scheduleAfterStateChange(room);
        }
      } else if (msgType === "update_settings") {
        if (playerId !== room.hostPlayerId) {
          throw new Error("Only the host can update table settings.");
        }
        if (room.table.street !== Street.WAITING && room.table.street !== Street.SHOWDOWN) {
          throw new Error("Finish the current hand before changing blinds.");
        }
        const sb = Math.trunc(Number(data.small_blind ?? room.table.smallBlind));
        const bb = Math.trunc(Number(data.big_blind ?? room.table.bigBlind));
        const stack = Math.trunc(Number(data.starting_stack ?? room.table.startingStack));
        if (!Number.isFinite(sb) || !Number.isFinite(bb) || !Number.isFinite(stack)) {
          throw new Error("Invalid blinds or starting stack.");
        }
        if (sb < 1 || bb < sb || stack < bb * 5) {
          throw new Error("Invalid blinds or starting stack.");
        }
        room.table.smallBlind = sb;
        room.table.bigBlind = bb;
        room.table.startingStack = stack;
        notice = `Blinds updated to ${sb}/${bb} (stack ${stack}).`;
      } else if (msgType === "start_game") {
        if (playerId !== room.hostPlayerId) {
          throw new Error("Only the host can start the table.");
        }
        if (room.table.street !== Street.WAITING && room.table.street !== Street.SHOWDOWN) {
          throw new Error("Hand already in progress.");
        }
        room.autoDeal = true;
        this.startNextHand(room);
      } else if (msgType === "action") {
        const seat = room.table.getSeatByPlayer(playerId);
        if (!seat) {
          throw new Error("You are not seated.");
        }
        const act = String(data.action || "");
        const amt = Number(data.amount || 0);
        const streetBefore = room.table.street;
        const trackCtx = room.tracker.captureContext(room.table, seat.seatIdx);
        room.table.applyAction(seat.seatIdx, act, amt);
        room.tracker.recordAction(playerId, streetBefore, act, trackCtx);
        this.scheduleAfterStateChange(room);
      } else if (msgType === "rebuy") {
        const newStack = room.table.rebuyPlayer(playerId);
        const seat = room.table.getSeatByPlayer(playerId);
        notice = `${seat?.name ?? "Player"} topped up to ${newStack}.`;
        if (
          room.autoDeal &&
          (room.table.street === Street.WAITING || room.table.street === Street.SHOWDOWN) &&
          room.table.canStartHand() &&
          room.nextHandTimer === null
        ) {
          this.scheduleNextHand(room, 1500);
        }
      } else if (msgType === "sit_out") {
        const seat = room.table.getSeatByPlayer(playerId);
        if (seat) {
          seat.sittingOut = !seat.sittingOut;
          notice = `${seat.name} is ${seat.sittingOut ? "sitting out" : "back in"}.`;
        }
      } else if (msgType === "leave") {
        const seat = room.table.getSeatByPlayer(playerId);
        const name = seat?.name ?? "Player";
        const wasActionSeat = seat !== null && room.table.actionSeat === seat.seatIdx;
        room.table.removePlayer(playerId);
        const tok = room.playerToToken.get(playerId);
        room.playerToToken.delete(playerId);
        if (tok) {
          room.tokens.delete(tok);
        }
        if (playerId === room.hostPlayerId) {
          const nextHuman = room.table.seats.find((s) => s !== null && !s.isBot);
          if (nextHuman) {
            room.hostPlayerId = nextHuman.playerId;
          } else {
            room.cancelTimers();
            this.rooms.delete(room.code);
            return;
          }
        }
        notice = `${name} left the table.`;
        if (wasActionSeat || room.table.street === Street.SHOWDOWN || room.table.actionSeat === -1) {
          this.scheduleAfterStateChange(room);
        }
      } else {
        throw new Error(`Unsupported message type: ${msgType}`);
      }
    } catch (err) {
      this.sendError(room, playerId, err instanceof Error ? err.message : "Action failed.");
      return;
    }

    this.broadcastState(room, notice);
  }

  private startNextHand(room: Room): void {
    room.cancelTimers();
    for (const s of room.table.seats) {
      if (s !== null && s.isBot && s.stack === 0) {
        s.totalBuyIn += room.table.startingStack;
        s.stack = room.table.startingStack;
      }
    }
    const started = room.table.startHand();
    if (started) {
      room.tracker.onHandStart(room.table);
      this.scheduleAfterStateChange(room);
    }
  }

  private scheduleNextHand(room: Room, delayMs: number): void {
    if (room.nextHandTimer !== null) {
      clearTimeout(room.nextHandTimer);
      room.nextHandTimer = null;
    }
    room.nextHandTimer = setTimeout(() => {
      room.nextHandTimer = null;
      if (!this.rooms.has(room.code) || !room.autoDeal) return;
      if (room.table.street !== Street.WAITING && room.table.street !== Street.SHOWDOWN) return;
      const anyHumanConnected = room.table.seats.some(
        (s) => s !== null && !s.isBot && s.connected
      );
      if (!anyHumanConnected) {
        room.autoDeal = false;
        this.broadcastState(room);
        return;
      }
      this.startNextHand(room);
      this.broadcastState(room);
    }, delayMs);
  }

  private scheduleAfterStateChange(room: Room): void {
    if (room.turnTimer !== null) {
      clearTimeout(room.turnTimer);
      room.turnTimer = null;
    }
    if (room.botTimer !== null) {
      clearTimeout(room.botTimer);
      room.botTimer = null;
    }
    room.turnDeadlineMs = null;

    if (room.table.street === Street.SHOWDOWN) {
      if (room.autoDeal) {
        const humanBusted = room.table.seats.some(
          (s) => s !== null && !s.isBot && s.connected && s.stack === 0
        );
        const delayMs = humanBusted ? CONFIG.handEndDelayMs + 2500 : CONFIG.handEndDelayMs;
        this.scheduleNextHand(room, delayMs);
      }
      return;
    }

    if (room.table.street === Street.WAITING || room.table.actionSeat === -1) {
      return;
    }

    const activeSeat = room.table.seats[room.table.actionSeat];
    if (!activeSeat) return;

    const handNumber = room.table.handNumber;
    const seatIdx = activeSeat.seatIdx;

    if (activeSeat.isBot) {
      const botId = activeSeat.playerId;
      const toCall = Math.max(0, room.table.currentBet - activeSeat.betThisStreet);
      const isLateStreet =
        room.table.street === Street.TURN || room.table.street === Street.RIVER;
      const bigDecisionBonus =
        (isLateStreet ? 140 : 0) + (toCall > room.table.bigBlind * 4 ? 180 : 0);
      const delayMs =
        CONFIG.botDelayMinMs +
        bigDecisionBonus +
        Math.random() * (CONFIG.botDelayMaxMs - CONFIG.botDelayMinMs);
      room.botTimer = setTimeout(() => {
        room.botTimer = null;
        if (
          !this.rooms.has(room.code) ||
          room.table.handNumber !== handNumber ||
          room.table.actionSeat !== seatIdx ||
          room.table.street === Street.WAITING ||
          room.table.street === Street.SHOWDOWN
        ) {
          return;
        }
        let bot = room.bots.get(botId);
        if (!bot) {
          bot = this.createBotInstance("cfr");
          room.bots.set(botId, bot);
        }
        const streetBefore = room.table.street;
        const [act, amt] = bot.act(room.table, seatIdx, room.tracker);
        const trackCtx = room.tracker.captureContext(room.table, seatIdx);
        room.table.applyAction(seatIdx, act, amt);
        room.tracker.recordAction(botId, streetBefore, act, trackCtx);
        this.scheduleAfterStateChange(room);
        this.broadcastState(room);
      }, delayMs);
    } else {
      room.turnDeadlineMs = Date.now() + CONFIG.turnTimeoutSeconds * 1000;
      room.turnTimer = setTimeout(() => {
        room.turnTimer = null;
        if (
          !this.rooms.has(room.code) ||
          room.table.handNumber !== handNumber ||
          room.table.actionSeat !== seatIdx ||
          room.table.street === Street.WAITING ||
          room.table.street === Street.SHOWDOWN
        ) {
          return;
        }
        const legal = room.table.getLegalActions(seatIdx);
        const autoAction = legal.canCheck ? "check" : "fold";
        const streetBefore = room.table.street;
        const trackCtx = room.tracker.captureContext(room.table, seatIdx);
        room.table.applyAction(seatIdx, autoAction, 0);
        room.tracker.recordAction(activeSeat.playerId, streetBefore, autoAction, trackCtx);
        this.scheduleAfterStateChange(room);
        this.broadcastState(room, "Turn timer expired.");
      }, CONFIG.turnTimeoutSeconds * 1000);
    }
  }
}
