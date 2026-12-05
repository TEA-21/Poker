import React, { useEffect, useState } from "react";
import { RoomStateMessage } from "../types";
import { ActionBar } from "./ActionBar";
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

export const TableScreen: React.FC<TableScreenProps> = ({
  roomState,
  connected,
  errorMsg,
  noticeMsg,
  sendMessage,
  onLeave
}) => {
  const { table } = roomState;
  const [botType, setBotType] = useState<"cfr" | "tag" | "lag">("cfr");
  const [copied, setCopied] = useState(false);
  const [remaining, setRemaining] = useState(roomState.turn_remaining_seconds);

  useEffect(() => {
    setRemaining(roomState.turn_remaining_seconds);
  }, [roomState.turn_remaining_seconds, table.action_seat, table.hand_number]);

  useEffect(() => {
    if (remaining <= 0) return;
    const id = window.setInterval(() => {
      setRemaining((prev) => Math.max(0, prev - 1));
    }, 1000);
    return () => clearInterval(id);
  }, [remaining > 0]);

  const yourSeat =
    table.viewer_seat !== null ? table.seats[table.viewer_seat] : null;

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

  const handleCopyCode = async () => {
    try {
      await navigator.clipboard.writeText(roomState.room_code);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1800);
    } catch {
      setCopied(false);
    }
  };

  return (
    <div className="table-shell">
      <header className="top-bar">
        <div className="top-left">
          <button type="button" className="room-code-pill" onClick={handleCopyCode}>
            <span className="code-label">ROOM</span>
            <strong>{roomState.room_code}</strong>
            <span className="copy-hint">{copied ? "Copied" : "Copy"}</span>
          </button>
          <span className="blinds-pill">
            {table.small_blind}/{table.big_blind}
          </span>
          <span className={`conn-dot ${connected ? "online" : "offline"}`} />
        </div>

        <div className="top-right">
          {roomState.is_host && (
            <div className="host-controls">
              <select
                value={botType}
                onChange={(e) => setBotType(e.target.value as "cfr" | "tag" | "lag")}
                aria-label="Bot style"
              >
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
              {table.street === "WAITING" && (
                <button
                  type="button"
                  className="btn btn-primary btn-sm"
                  disabled={!roomState.can_start}
                  onClick={() => sendMessage({ type: "start_game" })}
                >
                  Deal
                </button>
              )}
            </div>
          )}
          <button type="button" className="btn btn-ghost btn-sm" onClick={onLeave}>
            Leave
          </button>
        </div>
      </header>

      {(errorMsg || noticeMsg) && (
        <div className={`toast ${errorMsg ? "toast-error" : "toast-info"}`}>
          {errorMsg || noticeMsg}
        </div>
      )}

      <main className="felt-stage">
        <div className="poker-felt">
          <div className="felt-center">
            <div className="pot-badge">
              <span>POT</span>
              <strong>{table.pot.toLocaleString()}</strong>
            </div>

            <div className="community-row">
              {table.community_cards.map((code, i) => (
                <PlayingCard key={`${code}-${i}`} code={code} />
              ))}
            </div>

            {table.street === "SHOWDOWN" && table.last_awards.length > 0 && (
              <div className="award-banner">
                {table.last_awards.map((a, idx) => {
                  const names = a.winner_seats
                    .map((sIdx) => table.seats[sIdx]?.name ?? `Seat ${sIdx + 1}`)
                    .join(", ");
                  return (
                    <div key={idx}>
                      <strong>{names}</strong> won {a.pot_amount.toLocaleString()} ({a.hand_name})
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
              isDealer={table.dealer_seat === actualIdx}
              isActionSeat={table.action_seat === actualIdx}
              isYou={table.viewer_seat === actualIdx}
              isWinner={winnerSeats.has(actualIdx)}
              isHostViewer={roomState.is_host}
              remainingSeconds={remaining}
              onRemoveBot={(pid) => sendMessage({ type: "remove_bot", player_id: pid })}
            />
          ))}
        </div>
      </main>

      <ActionBar
        table={table}
        yourSeat={yourSeat}
        legal={table.legal_actions}
        onAction={(action, amount = 0) => sendMessage({ type: "action", action, amount })}
        onRebuy={() => sendMessage({ type: "rebuy" })}
      />
    </div>
  );
};
