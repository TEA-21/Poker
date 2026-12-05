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
  onRemoveBot: (playerId: string) => void;
  onSeatBot?: (seatIdx: number) => void;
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
          <span className="seat-empty-label">OPEN</span>
          <span className="seat-empty-hover">+ BOT</span>
        </button>
      );
    }
    return (
      <div className={`seat-node seat-empty seat-pos-${seatIdx}`}>
        <span className="seat-empty-label">OPEN</span>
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

  return (
    <div className={classes}>
      {isDealer && (
        <span className="dealer-puck" aria-label="Dealer button">
          D
        </span>
      )}
      {showBet && seat.bet_this_street > 0 && (
        <span className="street-bet-pill">{seat.bet_this_street.toLocaleString()}</span>
      )}

      <div className="seat-cards">
        {seat.hole_cards.length === 2 ? (
          <>
            <PlayingCard code={seat.hole_cards[0]} small={!isYou} />
            <PlayingCard code={seat.hole_cards[1]} small={!isYou} />
          </>
        ) : seat.has_cards ? (
          <>
            <PlayingCard hidden small />
            <PlayingCard hidden small />
          </>
        ) : null}
      </div>

      <div className="seat-plate">
        <div className="seat-header">
          <span className="seat-name" title={seat.name}>
            {seat.name}
          </span>
          {seat.is_bot && <span className="badge-bot">{seat.bot_type.toUpperCase()}</span>}
          {!seat.is_bot && !seat.connected && <span className="badge-offline">OFF</span>}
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
        <div className="seat-stack">{seat.stack.toLocaleString()}</div>
        {isYou && viewerHandName && !seat.folded && seat.hole_cards.length === 2 && (
          <div className="hand-strength-badge">{viewerHandName}</div>
        )}
        {seat.waiting_for_next_hand ? (
          <div className="seat-action-tag">NEXT HAND</div>
        ) : seat.sitting_out ? (
          <div className="seat-action-tag">SITTING OUT</div>
        ) : seat.last_action ? (
          <div className="seat-action-tag">{seat.last_action}</div>
        ) : null}
        {isActionSeat && !seat.is_bot && remainingSeconds > 0 && (
          <div className="turn-countdown">{Math.ceil(remainingSeconds)}s</div>
        )}
      </div>
    </div>
  );
};
