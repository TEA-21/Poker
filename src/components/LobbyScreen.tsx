import React, { useState } from "react";
import { SavedSession } from "../types";

interface LobbyScreenProps {
  savedSession: SavedSession | null;
  onResumeSession: () => void;
  onDiscardSession: () => void;
  onEnterRoom: (session: SavedSession) => void;
}

function resolveApiBase(): string {
  const envBase = import.meta.env.VITE_API_URL as string | undefined;
  return envBase ? envBase.replace(/\/$/, "") : "";
}

export const LobbyScreen: React.FC<LobbyScreenProps> = ({
  savedSession,
  onResumeSession,
  onDiscardSession,
  onEnterRoom
}) => {
  const [mode, setMode] = useState<"create" | "join">("create");
  const [nickname, setNickname] = useState("");
  const [roomCode, setRoomCode] = useState("");
  const [smallBlind, setSmallBlind] = useState(10);
  const [bigBlind, setBigBlind] = useState(20);
  const [startingStack, setStartingStack] = useState(2000);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const switchMode = (nextMode: "create" | "join") => {
    setMode(nextMode);
    setError(null);
  };

  const handleCreate = async (e: React.FormEvent) => {
    e.preventDefault();
    const cleanName = nickname.trim();
    if (!cleanName) {
      setError("Please enter a nickname.");
      return;
    }
    if (!Number.isFinite(smallBlind) || smallBlind < 1) {
      setError("Small blind must be at least 1.");
      return;
    }
    if (!Number.isFinite(bigBlind) || bigBlind < Math.max(2, smallBlind)) {
      setError("Big blind must be at least equal to the small blind (min 2).");
      return;
    }
    const minStack = Math.max(100, bigBlind * 5);
    if (!Number.isFinite(startingStack) || startingStack < minStack) {
      setError(`Starting stack must be at least ${minStack.toLocaleString()}.`);
      return;
    }

    setLoading(true);
    setError(null);
    try {
      const res = await fetch(`${resolveApiBase()}/api/rooms`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          nickname: cleanName,
          small_blind: Math.trunc(smallBlind),
          big_blind: Math.trunc(bigBlind),
          starting_stack: Math.trunc(startingStack)
        })
      });
      if (!res.ok) {
        const body = await res.json().catch(() => ({}));
        throw new Error(body.detail || "Could not create room.");
      }
      const data = await res.json();
      onEnterRoom({
        room_code: data.room_code,
        player_id: data.player_id,
        token: data.token,
        nickname: cleanName
      });
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to create room.");
    } finally {
      setLoading(false);
    }
  };

  const handleJoin = async (e: React.FormEvent) => {
    e.preventDefault();
    const cleanName = nickname.trim();
    const code = roomCode.trim().toUpperCase();
    if (!cleanName || !code) {
      setError("Please enter both room code and nickname.");
      return;
    }

    setLoading(true);
    setError(null);
    try {
      const res = await fetch(`${resolveApiBase()}/api/rooms/${encodeURIComponent(code)}/join`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ nickname: cleanName })
      });
      if (!res.ok) {
        const body = await res.json().catch(() => ({}));
        throw new Error(body.detail || "Could not join room.");
      }
      const data = await res.json();
      onEnterRoom({
        room_code: data.room_code,
        player_id: data.player_id,
        token: data.token,
        nickname: cleanName
      });
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to join room.");
    } finally {
      setLoading(false);
    }
  };

  return (
    <main className="lobby-shell">
      <div className="lobby-card">
        <div className="brand-header">
          <div className="brand-mark">6-MAX NLHE</div>
          <h1>Poker Arena</h1>
          <p className="brand-sub">Private cash tables with optional local-CPU AI bots.</p>
        </div>

        {savedSession && (
          <div className="resume-banner">
            <div>
              <strong>Room {savedSession.room_code}</strong>
              <span> as {savedSession.nickname}</span>
            </div>
            <div className="resume-actions">
              <button type="button" className="btn btn-primary btn-sm" onClick={onResumeSession}>
                Rejoin
              </button>
              <button type="button" className="btn btn-ghost btn-sm" onClick={onDiscardSession}>
                Dismiss
              </button>
            </div>
          </div>
        )}

        <div className="tab-switch" role="tablist" aria-label="Room mode">
          <button
            type="button"
            role="tab"
            aria-selected={mode === "create"}
            className={mode === "create" ? "tab active" : "tab"}
            onClick={() => switchMode("create")}
          >
            Create Room
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={mode === "join"}
            className={mode === "join" ? "tab active" : "tab"}
            onClick={() => switchMode("join")}
          >
            Join Room
          </button>
        </div>

        {mode === "create" ? (
          <form className="lobby-form" onSubmit={handleCreate}>
            <label>
              Nickname
              <input
                type="text"
                maxLength={20}
                placeholder="Your table name"
                value={nickname}
                onChange={(e) => setNickname(e.target.value)}
                required
              />
            </label>

            <div className="field-grid">
              <label>
                Small Blind
                <input
                  type="number"
                  min={1}
                  value={smallBlind}
                  onChange={(e) => setSmallBlind(Number(e.target.value))}
                />
              </label>
              <label>
                Big Blind
                <input
                  type="number"
                  min={2}
                  value={bigBlind}
                  onChange={(e) => setBigBlind(Number(e.target.value))}
                />
              </label>
            </div>

            <label>
              Starting Stack
              <input
                type="number"
                min={100}
                step={100}
                value={startingStack}
                onChange={(e) => setStartingStack(Number(e.target.value))}
              />
            </label>

            {error && (
              <div className="form-error" role="alert">
                {error}
              </div>
            )}

            <button type="submit" className="btn btn-primary btn-full" disabled={loading}>
              {loading ? "Creating..." : "Open Private Table"}
            </button>
          </form>
        ) : (
          <form className="lobby-form" onSubmit={handleJoin}>
            <label>
              Room Code
              <input
                type="text"
                maxLength={8}
                placeholder="e.g. K7M4P2"
                value={roomCode}
                onChange={(e) => setRoomCode(e.target.value.toUpperCase())}
                required
              />
            </label>

            <label>
              Nickname
              <input
                type="text"
                maxLength={20}
                placeholder="Your table name"
                value={nickname}
                onChange={(e) => setNickname(e.target.value)}
                required
              />
            </label>

            {error && (
              <div className="form-error" role="alert">
                {error}
              </div>
            )}

            <button type="submit" className="btn btn-primary btn-full" disabled={loading}>
              {loading ? "Joining..." : "Sit at Table"}
            </button>
          </form>
        )}
      </div>
    </main>
  );
};
