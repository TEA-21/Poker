import React, { useState } from "react";
import { SavedSession } from "../types";
import lobbyCardroomArt from "../assets/images/lobby_cardroom_art_1796472379162.jpg";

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
  const [imgFailed, setImgFailed] = useState(false);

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
      <section className="lobby-visual" aria-label="Private cardroom showcase">
        {!imgFailed ? (
          <img
            src={lobbyCardroomArt}
            alt="Private poker table under a warm brass pendant lamp with forest green baize felt, playing cards, and clay chips"
            className="lobby-visual-img"
            referrerPolicy="no-referrer"
            onError={() => setImgFailed(true)}
          />
        ) : (
          <div className="lobby-visual-fallback" aria-hidden="true" />
        )}
        <div className="lobby-visual-scrim" aria-hidden="true" />
        <div className="lobby-visual-copy">
          <div className="lobby-crest-lockup">
            <svg className="lobby-crest-svg" viewBox="0 0 28 28" fill="none" aria-hidden="true">
              <path
                d="M14 3.5C14 3.5 6.5 11.2 6.5 16.2C6.5 19.2 8.8 21.1 11.3 21.1C12.5 21.1 13.4 20.6 14 19.8C14.6 20.6 15.5 21.1 16.7 21.1C19.2 21.1 21.5 19.2 21.5 16.2C21.5 11.2 14 3.5 14 3.5Z"
                fill="currentColor"
              />
              <path d="M12.6 20.5L10.8 24.5H17.2L15.4 20.5H12.6Z" fill="currentColor" />
            </svg>
            <span className="lobby-club-meta">6-Max No-Limit Hold'em · Private Cash Room</span>
          </div>
          <h2 className="lobby-editorial-heading">
            Pull up a chair. Deal friends or spar with trained AI.
          </h2>
          <div className="lobby-house-rules">
            <span>Static Blinds</span>
            <span aria-hidden="true">·</span>
            <span>Shareable Room Codes</span>
            <span aria-hidden="true">·</span>
            <span>Neural, CFR, TAG &amp; LAG Bots</span>
          </div>
        </div>
      </section>

      <section className="lobby-panel">
        <div className="lobby-panel-inner">
          <div className="brand-header">
            <h1>Poker Arena</h1>
            <p className="brand-sub">
              Open a private 6-max cash table or enter a room code to take an open seat.
            </p>
          </div>

          {savedSession && (
            <div className="resume-banner">
              <div className="resume-copy">
                <span className="resume-kicker">Active seat</span>
                <div className="resume-detail">
                  <strong className="mono">{savedSession.room_code}</strong>
                  <span aria-hidden="true">·</span>
                  <span>{savedSession.nickname}</span>
                </div>
              </div>
              <div className="resume-actions">
                <button type="button" className="btn btn-primary btn-sm" onClick={onResumeSession}>
                  Rejoin
                </button>
                <button type="button" className="btn btn-quiet btn-sm" onClick={onDiscardSession}>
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
                <span>Nickname</span>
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
                  <span>Small Blind</span>
                  <input
                    type="number"
                    className="mono"
                    min={1}
                    value={smallBlind}
                    onChange={(e) => setSmallBlind(Number(e.target.value))}
                  />
                </label>
                <label>
                  <span>Big Blind</span>
                  <input
                    type="number"
                    className="mono"
                    min={2}
                    value={bigBlind}
                    onChange={(e) => setBigBlind(Number(e.target.value))}
                  />
                </label>
              </div>

              <label>
                <span>Starting Stack</span>
                <input
                  type="number"
                  className="mono"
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

              <button
                type="submit"
                className="btn btn-primary btn-full btn-lg"
                data-start="true"
                disabled={loading}
              >
                {loading ? "Opening Table..." : "Open Private Table"}
              </button>
            </form>
          ) : (
            <form className="lobby-form" onSubmit={handleJoin}>
              <label>
                <span>Room Code</span>
                <input
                  type="text"
                  className="mono code-input"
                  maxLength={8}
                  placeholder="K7M4P2"
                  value={roomCode}
                  onChange={(e) => setRoomCode(e.target.value.toUpperCase())}
                  required
                />
              </label>

              <label>
                <span>Nickname</span>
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

              <button
                type="submit"
                className="btn btn-primary btn-full btn-lg"
                data-start="true"
                disabled={loading}
              >
                {loading ? "Joining Table..." : "Sit at Table"}
              </button>
            </form>
          )}
        </div>
      </section>
    </main>
  );
};
