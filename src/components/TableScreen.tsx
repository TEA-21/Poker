import React, { useEffect, useRef, useState } from "react";
import { RoomStateMessage } from "../types";
import { playTableSound } from "../utils/sound";
import { ActionBar } from "./ActionBar";
import { HandRankingsPanel } from "./HandRankingsPanel";
import { PlayingCard } from "./PlayingCard";
import { SeatNode } from "./SeatNode";

interface TableScreenProps {
  roomState: RoomStateMessage;
  connected: boolean;
  errorMsg: string | null;
  noticeMsg: string | null;
  sendMessage: (payload: Record<string, unknown>) => void;
  onLeave: () => void;
}

const SUIT_SYMBOL: Record<string, string> = {
  s: "♠",
  h: "♥",
  d: "♦",
  c: "♣"
};

function formatStreetLabel(street: string): string {
  if (!street) return "";
  return street.charAt(0).toUpperCase() + street.slice(1).toLowerCase();
}

function renderLogText(text: string): React.ReactNode {
  const match = text.match(/^(Flop:|Turn:|River:)\s+(.+)$/);
  if (!match) return text;
  const prefix = match[1];
  const cards = match[2].trim().split(/\s+/);
  return (
    <>
      <span className="log-deal-prefix">{prefix}</span>{" "}
      {cards.map((code, idx) => {
        if (code.length !== 2) return <span key={idx}>{code} </span>;
        const rank = code[0] === "T" ? "10" : code[0];
        const suitChar = code[1].toLowerCase();
        const symbol = SUIT_SYMBOL[suitChar] ?? suitChar;
        const isRed = suitChar === "h" || suitChar === "d";
        return (
          <span
            key={idx}
            className={`log-card-token mono ${isRed ? "log-card-red" : "log-card-ink"}`}
          >
            {rank}
            {symbol}
          </span>
        );
      })}
    </>
  );
}

export const TableScreen: React.FC<TableScreenProps> = ({
  roomState,
  connected,
  errorMsg,
  noticeMsg,
  sendMessage,
  onLeave
}) => {
  const { table } = roomState;
  const [botType, setBotType] = useState<"neural" | "cfr" | "tag" | "lag">("neural");
  const [copied, setCopied] = useState(false);
  const [remaining, setRemaining] = useState(roomState.turn_remaining_seconds);
  const [logOpen, setLogOpen] = useState(false);
  const [statsOpen, setStatsOpen] = useState(false);
  const [handsOpen, setHandsOpen] = useState(false);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [sfxEnabled, setSfxEnabled] = useState<boolean>(() => {
    try {
      return window.localStorage.getItem("poker_arena_sfx") !== "0";
    } catch {
      return true;
    }
  });
  const [sbInput, setSbInput] = useState(String(table.small_blind));
  const [bbInput, setBbInput] = useState(String(table.big_blind));
  const [stackInput, setStackInput] = useState(String(table.starting_stack));

  const logListRef = useRef<HTMLDivElement | null>(null);
  const prevLogLenRef = useRef<number>(table.action_log.length);
  const prevStreetRef = useRef<string>(table.street);

  useEffect(() => {
    setRemaining(roomState.turn_remaining_seconds);
  }, [
    roomState.turn_remaining_seconds,
    table.action_seat,
    table.hand_number,
    table.street,
    table.pot,
    table.current_bet,
    table.action_log.length
  ]);

  const isCounting = remaining > 0;
  useEffect(() => {
    if (!isCounting) return;
    const id = window.setInterval(() => {
      setRemaining((prev) => Math.max(0, prev - 1));
    }, 1000);
    return () => clearInterval(id);
  }, [isCounting]);

  useEffect(() => {
    if (logOpen && logListRef.current) {
      logListRef.current.scrollTop = logListRef.current.scrollHeight;
    }
  }, [logOpen, table.action_log.length, table.hand_number]);

  useEffect(() => {
    const prevLen = prevLogLenRef.current;
    const prevStreet = prevStreetRef.current;
    prevLogLenRef.current = table.action_log.length;
    prevStreetRef.current = table.street;

    if (table.street === "SHOWDOWN" && prevStreet !== "SHOWDOWN") {
      playTableSound("win", sfxEnabled);
      return;
    }
    if (table.street !== prevStreet && table.street !== "WAITING") {
      playTableSound("deal", sfxEnabled);
      return;
    }
    if (table.action_log.length > prevLen && table.action_log.length > 0) {
      const latest = table.action_log[table.action_log.length - 1].text.toLowerCase();
      if (latest.includes("folded")) {
        playTableSound("fold", sfxEnabled);
      } else if (latest.includes("checked")) {
        playTableSound("check", sfxEnabled);
      } else if (
        latest.includes("bet") ||
        latest.includes("raised") ||
        latest.includes("called") ||
        latest.includes("all-in")
      ) {
        playTableSound("chip", sfxEnabled);
      }
    }
  }, [table.street, table.action_log, sfxEnabled]);

  const yourSeat = table.viewer_seat !== null ? table.seats[table.viewer_seat] : null;

  const winnerSeats = new Set<number>();
  for (const award of table.last_awards) {
    for (const idx of award.winner_seats) {
      winnerSeats.add(idx);
    }
  }

  const occupiedCount = table.seats.filter(Boolean).length;
  const seatsRotated = Array.from({ length: table.max_seats }, (_, visualPos) => {
    const anchor = table.viewer_seat ?? 0;
    const actualIdx = (anchor + visualPos) % table.max_seats;
    return { visualPos, actualIdx, seat: table.seats[actualIdx] };
  });

  const canEditSettings = table.street === "WAITING" || table.street === "SHOWDOWN";
  const showDealButton = table.street === "WAITING" || table.street === "SHOWDOWN";

  useEffect(() => {
    if (!roomState.is_host || !showDealButton || !roomState.can_start || settingsOpen) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.code !== "Space") return;
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || tag === "BUTTON") return;
      e.preventDefault();
      sendMessage({ type: "start_game" });
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [roomState.is_host, showDealButton, roomState.can_start, settingsOpen, sendMessage]);

  const handleToggleSfx = () => {
    setSfxEnabled((prev) => {
      const next = !prev;
      try {
        window.localStorage.setItem("poker_arena_sfx", next ? "1" : "0");
      } catch {
        return next;
      }
      return next;
    });
  };

  const handleCopyCode = async () => {
    try {
      await navigator.clipboard.writeText(roomState.room_code);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1800);
    } catch {
      setCopied(false);
    }
  };

  const openSettings = () => {
    setSbInput(String(table.small_blind));
    setBbInput(String(table.big_blind));
    setStackInput(String(table.starting_stack));
    setSettingsOpen(true);
  };

  const handleSaveSettings = (e: React.FormEvent) => {
    e.preventDefault();
    const sb = Number(sbInput);
    const bb = Number(bbInput);
    const stack = Number(stackInput);
    if (!Number.isFinite(sb) || !Number.isFinite(bb) || !Number.isFinite(stack)) return;
    sendMessage({
      type: "update_settings",
      small_blind: Math.max(1, Math.trunc(sb)),
      big_blind: Math.max(2, Math.trunc(bb)),
      starting_stack: Math.max(20, Math.trunc(stack))
    });
    setSettingsOpen(false);
  };

  const seatedPlayers = table.seats.filter((s): s is NonNullable<typeof s> => s !== null);

  return (
    <div className="table-shell">
      <header className="top-bar">
        <div className="top-left">
          <button
            type="button"
            className="room-code-trigger"
            onClick={handleCopyCode}
            title="Copy room code"
          >
            <span className="code-label">Table</span>
            <strong className="mono">{roomState.room_code}</strong>
            <span className="copy-hint">{copied ? "Copied" : "Copy"}</span>
          </button>

          <span className="meta-sep" aria-hidden="true">
            ·
          </span>

          <span className="meta-item mono">
            {table.small_blind}/{table.big_blind}
          </span>

          {table.hand_number > 0 && (
            <>
              <span className="meta-sep" aria-hidden="true">
                ·
              </span>
              <span className="meta-item meta-street">
                <span className="mono">#{table.hand_number}</span> {formatStreetLabel(table.street)}
              </span>
            </>
          )}

          {!connected && (
            <>
              <span className="meta-sep" aria-hidden="true">
                ·
              </span>
              <span className="conn-warning" role="status">
                Reconnecting
              </span>
            </>
          )}
        </div>

        <div className="top-right">
          {roomState.is_host && (
            <div className="host-controls">
              <div className="bot-adder">
                <select
                  value={botType}
                  onChange={(e) => setBotType(e.target.value as "neural" | "cfr" | "tag" | "lag")}
                  aria-label="Bot style"
                >
                  <option value="neural">Neural Bot</option>
                  <option value="cfr">CFR Bot</option>
                  <option value="tag">TAG Bot</option>
                  <option value="lag">LAG Bot</option>
                </select>
                <button
                  type="button"
                  className="btn btn-secondary btn-sm"
                  disabled={occupiedCount >= table.max_seats}
                  onClick={() => sendMessage({ type: "add_bot", bot_type: botType })}
                >
                  + Bot
                </button>
              </div>
              {showDealButton && (
                <button
                  type="button"
                  className="btn btn-primary btn-sm"
                  disabled={!roomState.can_start}
                  onClick={() => sendMessage({ type: "start_game" })}
                  title="Deal next hand (Space)"
                >
                  {table.street === "SHOWDOWN" ? "Next Hand" : "Deal"}
                </button>
              )}
              <button
                type="button"
                className="btn btn-quiet btn-sm"
                disabled={!canEditSettings}
                title={canEditSettings ? "Table blinds & buy-in" : "Available between hands"}
                onClick={openSettings}
              >
                Stakes
              </button>
            </div>
          )}

          <div className="toolbar-divider" aria-hidden="true" />

          <div className="utility-controls">
            {yourSeat && (
              <button
                type="button"
                className={`btn btn-sm ${yourSeat.sitting_out ? "btn-primary" : "btn-quiet"}`}
                onClick={() => sendMessage({ type: "sit_out" })}
              >
                {yourSeat.sitting_out ? "Sit In" : "Sit Out"}
              </button>
            )}
            <button
              type="button"
              className={`btn btn-sm ${handsOpen ? "btn-quiet-active" : "btn-quiet"}`}
              aria-expanded={handsOpen}
              onClick={() => {
                setHandsOpen((v) => !v);
                setStatsOpen(false);
                setLogOpen(false);
              }}
            >
              Hands
            </button>
            <button
              type="button"
              className={`btn btn-sm ${statsOpen ? "btn-quiet-active" : "btn-quiet"}`}
              aria-expanded={statsOpen}
              onClick={() => {
                setStatsOpen((v) => !v);
                setLogOpen(false);
                setHandsOpen(false);
              }}
            >
              Stats
            </button>
            <button
              type="button"
              className={`btn btn-sm ${logOpen ? "btn-quiet-active" : "btn-quiet"}`}
              aria-expanded={logOpen}
              onClick={() => {
                setLogOpen((v) => !v);
                setStatsOpen(false);
                setHandsOpen(false);
              }}
            >
              Log
            </button>
            <button
              type="button"
              className={`btn btn-sm ${sfxEnabled ? "btn-quiet" : "btn-quiet-active"}`}
              onClick={handleToggleSfx}
              aria-label={sfxEnabled ? "Mute table sounds" : "Enable table sounds"}
              title={sfxEnabled ? "Sound on" : "Sound muted"}
            >
              {sfxEnabled ? "SFX" : "Muted"}
            </button>
            <button type="button" className="btn btn-quiet btn-sm btn-leave" onClick={onLeave}>
              Leave
            </button>
          </div>
        </div>
      </header>

      {(errorMsg || noticeMsg) && (
        <div className={`toast ${errorMsg ? "toast-error" : "toast-info"}`} role="status">
          {errorMsg || noticeMsg}
        </div>
      )}

      <main className="felt-stage">
        <div className="poker-table-outer">
          <div className="poker-felt">
            <div className="felt-betting-line" aria-hidden="true" />
            <div className="felt-center">
              <div className="pot-readout">
                <svg className="pot-chips-svg" viewBox="0 0 22 20" fill="none" aria-hidden="true">
                  <ellipse cx="11" cy="14.5" rx="8" ry="3.5" fill="#9c6c18" stroke="#181410" strokeWidth="1" />
                  <ellipse cx="11" cy="11" rx="8" ry="3.5" fill="#c78d24" stroke="#181410" strokeWidth="1" />
                  <ellipse cx="11" cy="7.5" rx="8" ry="3.5" fill="#e2ad42" stroke="#181410" strokeWidth="1" />
                  <ellipse cx="11" cy="7.5" rx="4.5" ry="1.8" stroke="#181410" strokeWidth="0.9" strokeDasharray="2 1.8" />
                </svg>
                <span className="pot-label">Pot</span>
                <strong className="pot-amount mono">{table.pot.toLocaleString()}</strong>
              </div>

              <div className="community-row" aria-label="Community cards">
                {table.community_cards.length > 0 ? (
                  table.community_cards.map((code, i) => (
                    <PlayingCard key={`${code}-${i}`} code={code} index={i} />
                  ))
                ) : (
                  <div className="community-slots" aria-hidden="true">
                    <span className="board-slot" />
                    <span className="board-slot" />
                    <span className="board-slot" />
                    <span className="board-slot" />
                    <span className="board-slot" />
                  </div>
                )}
              </div>

              {table.street === "SHOWDOWN" && table.last_awards.length > 0 && (
                <div className="award-banner">
                  {table.last_awards.map((a, idx) => {
                    const names = a.winner_seats
                      .map((sIdx) => table.seats[sIdx]?.name ?? `Seat ${sIdx + 1}`)
                      .join(", ");
                    return (
                      <div key={idx} className="award-line">
                        <strong>{names}</strong>
                        <span> won </span>
                        <span className="mono award-amount">{a.pot_amount.toLocaleString()}</span>
                        <span className="award-hand"> · {a.hand_name}</span>
                      </div>
                    );
                  })}
                </div>
              )}
            </div>

            {seatsRotated.map(({ visualPos, actualIdx, seat }) => (
              <SeatNode
                key={actualIdx}
                seat={seat}
                seatIdx={visualPos}
                actualIdx={actualIdx}
                isDealer={table.dealer_seat === actualIdx}
                isActionSeat={table.action_seat === actualIdx}
                isYou={table.viewer_seat === actualIdx}
                isWinner={winnerSeats.has(actualIdx)}
                isHostViewer={roomState.is_host}
                showBet={table.street !== "SHOWDOWN"}
                viewerHandName={table.viewer_hand_name}
                remainingSeconds={remaining}
                turnTimeoutSeconds={roomState.turn_timeout_seconds}
                onRemoveBot={(pid) => sendMessage({ type: "remove_bot", player_id: pid })}
                onSeatBot={(idx) =>
                  sendMessage({ type: "add_bot", bot_type: botType, seat_idx: idx })
                }
              />
            ))}
          </div>
        </div>

        {(logOpen || statsOpen || handsOpen) && (
          <div
            className="drawer-backdrop"
            onClick={() => {
              setLogOpen(false);
              setStatsOpen(false);
              setHandsOpen(false);
            }}
          />
        )}

        {handsOpen && (
          <HandRankingsPanel
            holeCards={yourSeat?.hole_cards}
            communityCards={table.community_cards}
            viewerHandName={table.viewer_hand_name}
            folded={Boolean(yourSeat?.folded)}
            onClose={() => setHandsOpen(false)}
          />
        )}

        {logOpen && (
          <aside className="log-drawer" aria-label="Hand action log">
            <div className="log-header">
              <span>Hand Log</span>
              <button
                type="button"
                className="btn-remove-bot"
                onClick={() => setLogOpen(false)}
                aria-label="Close hand log"
              >
                ×
              </button>
            </div>
            <div className="log-list" ref={logListRef}>
              {table.action_log.length === 0 ? (
                <div className="log-empty">No actions recorded yet.</div>
              ) : (
                table.action_log.map((entry, idx) => (
                  <div key={idx} className="log-entry">
                    <span className="log-street mono">{entry.street.slice(0, 3)}</span>
                    <span className="log-text">{renderLogText(entry.text)}</span>
                  </div>
                ))
              )}
            </div>
          </aside>
        )}

        {statsOpen && (
          <aside className="log-drawer stats-drawer" aria-label="Session table stats">
            <div className="log-header">
              <span>Table HUD &amp; Session P/L</span>
              <button
                type="button"
                className="btn-remove-bot"
                onClick={() => setStatsOpen(false)}
                aria-label="Close stats"
              >
                ×
              </button>
            </div>
            <div className="stats-body">
              <table className="stats-table">
                <thead>
                  <tr>
                    <th>Player</th>
                    <th>VPIP</th>
                    <th>PFR</th>
                    <th>Net</th>
                  </tr>
                </thead>
                <tbody>
                  {seatedPlayers.map((s) => {
                    const st = roomState.player_stats?.[s.player_id];
                    const net = s.net_chips ?? 0;
                    const netClass = net > 0 ? "net-pos" : net < 0 ? "net-neg" : "";
                    return (
                      <tr key={s.player_id}>
                        <td>
                          <span className="stats-name">{s.name}</span>
                          {s.is_bot && (
                            <span className="stats-role mono">
                              {s.bot_type === "neural" ? "NN" : s.bot_type.toUpperCase()}
                            </span>
                          )}
                        </td>
                        <td className="mono">{st && st.hands > 0 ? `${st.vpip}%` : "—"}</td>
                        <td className="mono">{st && st.hands > 0 ? `${st.pfr}%` : "—"}</td>
                        <td className={`mono ${netClass}`}>
                          {net > 0 ? `+${net.toLocaleString()}` : net.toLocaleString()}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </aside>
        )}
      </main>

      <ActionBar
        table={table}
        yourSeat={yourSeat}
        legal={table.legal_actions}
        shortcutsDisabled={settingsOpen}
        onAction={(action, amount = 0) => sendMessage({ type: "action", action, amount })}
        onRebuy={() => sendMessage({ type: "rebuy" })}
      />

      {settingsOpen && (
        <div
          className="settings-backdrop"
          role="dialog"
          aria-modal="true"
          aria-label="Table stakes settings"
        >
          <form className="settings-modal" onSubmit={handleSaveSettings}>
            <div className="log-header">
              <strong>Table Stakes</strong>
              <button
                type="button"
                className="btn-remove-bot"
                onClick={() => setSettingsOpen(false)}
                aria-label="Close settings"
              >
                ×
              </button>
            </div>
            <div className="settings-body lobby-form">
              <div className="field-grid">
                <label>
                  <span>Small Blind</span>
                  <input
                    type="number"
                    className="mono"
                    min={1}
                    value={sbInput}
                    onChange={(e) => setSbInput(e.target.value)}
                    required
                  />
                </label>
                <label>
                  <span>Big Blind</span>
                  <input
                    type="number"
                    className="mono"
                    min={2}
                    value={bbInput}
                    onChange={(e) => setBbInput(e.target.value)}
                    required
                  />
                </label>
              </div>
              <label>
                <span>Starting Stack / Rebuy</span>
                <input
                  type="number"
                  className="mono"
                  min={20}
                  value={stackInput}
                  onChange={(e) => setStackInput(e.target.value)}
                  required
                />
              </label>
              <div className="settings-actions">
                <button
                  type="button"
                  className="btn btn-quiet btn-sm"
                  onClick={() => setSettingsOpen(false)}
                >
                  Cancel
                </button>
                <button type="submit" className="btn btn-primary btn-sm">
                  Apply Stakes
                </button>
              </div>
            </div>
          </form>
        </div>
      )}
    </div>
  );
};
