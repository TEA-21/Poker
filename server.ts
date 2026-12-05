import express from "express";
import http from "node:http";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { WebSocketServer } from "ws";
import { RoomManager } from "./server/rooms/manager";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const PORT = Number(process.env.PORT || 3000);
const isProduction = process.env.NODE_ENV === "production";

async function startServer() {
  const app = express();
  const manager = new RoomManager();

  app.use(express.json());

  app.get("/health", (_req, res) => {
    res.json({ status: "ok", active_rooms: manager.rooms.size });
  });

  app.post("/api/rooms", (req, res) => {
    try {
      const body = req.body ?? {};
      const nickname = typeof body.nickname === "string" ? body.nickname : "";
      const smallBlind = body.small_blind !== undefined ? Number(body.small_blind) : 10;
      const bigBlind = body.big_blind !== undefined ? Number(body.big_blind) : 20;
      const startingStack = body.starting_stack !== undefined ? Number(body.starting_stack) : 2000;

      const { room, playerId, token, seatIdx } = manager.createRoom(
        nickname,
        smallBlind,
        bigBlind,
        startingStack
      );

      res.json({
        room_code: room.code,
        player_id: playerId,
        token,
        seat_idx: seatIdx,
        is_host: true
      });
    } catch (err) {
      res.status(400).json({ detail: err instanceof Error ? err.message : "Could not create room." });
    }
  });

  app.post("/api/rooms/:roomCode/join", (req, res) => {
    try {
      const body = req.body ?? {};
      const nickname = typeof body.nickname === "string" ? body.nickname : "";
      const { room, playerId, token, seatIdx } = manager.joinRoom(req.params.roomCode, nickname);
      manager.broadcastState(room, `${nickname.trim()} joined the table.`);
      res.json({
        room_code: room.code,
        player_id: playerId,
        token,
        seat_idx: seatIdx,
        is_host: false
      });
    } catch (err) {
      const status = (err as Error & { statusCode?: number }).statusCode ?? 400;
      res.status(status).json({ detail: err instanceof Error ? err.message : "Could not join room." });
    }
  });

  if (!isProduction) {
    const { createServer: createViteServer } = await import("vite");
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: "spa"
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.join(__dirname, "dist");
    app.use(express.static(distDir));
    app.get("*", (_req, res) => {
      res.sendFile(path.join(distDir, "index.html"));
    });
  }

  const httpServer = http.createServer(app);
  const wss = new WebSocketServer({ noServer: true });

  httpServer.on("upgrade", (req, socket, head) => {
    const url = new URL(req.url || "/", `http://${req.headers.host || "localhost"}`);
    const match = url.pathname.match(/^\/ws\/([^/]+)$/);
    if (!match) {
      socket.destroy();
      return;
    }

    const roomCode = decodeURIComponent(match[1]);
    const token = url.searchParams.get("token") || "";

    wss.handleUpgrade(req, socket, head, (ws) => {
      const room = manager.getRoom(roomCode);
      if (!room) {
        ws.close(4404, "Room not found");
        return;
      }

      const playerId = manager.resolveToken(room, token);
      if (!playerId) {
        ws.close(4401, "Invalid session token");
        return;
      }

      manager.connect(room, playerId, ws);

      ws.on("message", (raw) => {
        try {
          const parsed = JSON.parse(raw.toString()) as Record<string, unknown>;
          manager.handleMessage(room, playerId, parsed);
        } catch {
          manager.sendError(room, playerId, "Malformed message payload.");
        }
      });

      ws.on("close", () => {
        manager.disconnect(room, playerId, ws);
      });

      ws.on("error", () => {
        manager.disconnect(room, playerId, ws);
      });
    });
  });

  httpServer.listen(PORT, "0.0.0.0", () => {
    console.log(`Poker Arena server listening on http://0.0.0.0:${PORT}`);
  });
}

startServer();
