import React from "react";
import { SeatState } from "../types";
import { PlayingCard } from "./PlayingCard";

interface SeatNodeProps {
  seat: SeatState | null;
  seatIdx: number;
  actualIdx: number;
  isDealer: boolean;
  isActionSeat: boolean;
  isYou: boolean;
  isWinner: boolean;
  isHostViewer: boolean;
  showBet: boolean;
  viewerHandName: string | null;
  remainingSeconds: number;
  turnTimeoutSeconds: number;
  onRemoveBot: (playerId: string) => void;
  onSeatBot?: (seatIdx: number) => void;
}

function getActionTone(action: string): string {
  const lower = action.toLowerCase();
  if (lower.includes("all-in")) return "tone-allin";
  if (lower.includes("raise") || lower.includes("bet")) return "tone-raise";
  if (lower.includes("call") || lower.includes("check")) return "tone-call";
  if (lower.includes("fold")) return "tone-fold";
  return "tone-neutral";
}

export const SeatNode: React.FC<SeatNodeProps> = ({
  seat,
  seatIdx,
  actualIdx,
  isDealer,
  isActionSeat,
  isYou,
  isWinner,
  isHostViewer,
  showBet,
  viewerHandName,
  remainingSeconds,
  turnTimeoutSeconds,
  onRemoveBot,
  onSeatBot
}) => {
  if (!seat) {
    if (isHostViewer && onSeatBot) {
      return (
        <button
          type="button"
          className={`seat-node seat-empty seat-open-btn seat-pos-${seatIdx}`}
          onClick={() => onSeatBot(actualIdx)}
          aria-label={`Add bot to seat ${actualIdx + 1}`}
        >
          <span className="seat-empty-plus" aria-hidden="true">
            +
          </span>
          <span className="seat-empty-label">Seat</span>
          <span className="seat-empty-hover">Add Bot</span>
        </button>
      );
    }
    return (
      <div className={`seat-node seat-empty seat-pos-${seatIdx}`}>
        <span className="seat-empty-label">Open</span>
      </div>
    );
  }

  const classes = [
    "seat-node",
    `seat-pos-${seatIdx}`,
    isActionSeat ? "seat-active" : "",
    seat.folded ? "seat-folded" : "",
    isWinner ? "seat-winner" : "",
    isYou ? "seat-you" : ""
  ]
    .filter(Boolean)
    .join(" ");

  const timerPct =
    isActionSeat && !seat.is_bot && remainingSeconds > 0
      ? Math.max(0, Math.min(100, (remainingSeconds / Math.max(1, turnTimeoutSeconds)) * 100))
      : 0;

  const statusText = seat.waiting_for_next_hand
    ? "Next Hand"
    : seat.sitting_out
      ? "Sitting Out"
      : seat.last_action || "";

  return (
    <div className={classes}>
      {isDealer && (
        <span className="dealer-puck" aria-label="Dealer button">
          D
        </span>
      )}

      {showBet && seat.bet_this_street > 0 && (
        <div className="street-bet">
          <svg className="chip-svg" viewBox="0 0 16 16" fill="none" aria-hidden="true">
            <circle cx="8" cy="8" r="6.75" fill="#d49a2a" stroke="#181512" strokeWidth="1.2" />
            <circle cx="8" cy="8" r="4.1" fill="#1b1814" stroke="#f3e5c2" strokeWidth="0.9" strokeDasharray="2 1.6" />
          </svg>
          <span className="mono">{seat.bet_this_street.toLocaleString()}</span>
        </div>
      )}

      <div className={`seat-cards ${isYou ? "seat-cards-hero" : ""}`}>
        {seat.hole_cards.length === 2 ? (
          <>
            <PlayingCard code={seat.hole_cards[0]} small={!isYou} index={0} />
            <PlayingCard code={seat.hole_cards[1]} small={!isYou} index={1} />
          </>
        ) : seat.has_cards ? (
          <>
            <PlayingCard hidden small index={0} />
            <PlayingCard hidden small index={1} />
          </>
        ) : null}
      </div>

      <div className="seat-plate">
        {timerPct > 0 && (
          <div className="turn-bar-track" aria-hidden="true">
            <div
              className={`turn-bar-fill ${remainingSeconds <= 7 ? "urgent" : ""}`}
              style={{ transform: `scaleX(${timerPct / 100})` }}
            />
          </div>
        )}

        <div className="seat-plate-body">
          <div className="seat-header">
            <span className="seat-name" title={seat.name}>
              {seat.name}
            </span>
            {seat.is_bot && (
              <span
                className="seat-role mono"
                title={
                  seat.bot_type === "neural"
                    ? "Twin-Q Neural RL AI"
                    : `${seat.bot_type.toUpperCase()} AI`
                }
              >
                {seat.bot_type === "neural" ? "NN" : seat.bot_type.toUpperCase()}
              </span>
            )}
            {!seat.is_bot && !seat.connected && <span className="seat-offline">Offline</span>}
            {isActionSeat && !seat.is_bot && remainingSeconds > 0 && (
              <span className={`turn-seconds mono ${remainingSeconds <= 7 ? "urgent" : ""}`}>
                {Math.ceil(remainingSeconds)}s
              </span>
            )}
            {isHostViewer && seat.is_bot && (
              <button
                className="btn-remove-bot"
                onClick={() => onRemoveBot(seat.player_id)}
                title={`Remove ${seat.name}`}
                aria-label={`Remove ${seat.name}`}
                type="button"
              >
                ×
              </button>
            )}
          </div>

          <div className="seat-stack mono">{seat.stack.toLocaleString()}</div>
        </div>

        {statusText && (
          <div className={`seat-status-strip ${getActionTone(statusText)}`}>{statusText}</div>
        )}
      </div>

      {isYou && viewerHandName && !seat.folded && seat.hole_cards.length === 2 && (
        <div className="hand-strength-readout">{viewerHandName}</div>
      )}
    </div>
  );
};
