import React from "react";
import { SeatState } from "../types";
import { PlayingCard } from "./PlayingCard";

interface SeatNodeProps {
  seat: SeatState | null;
  seatIdx: number;
  isDealer: boolean;
  isActionSeat: boolean;
  isYou: boolean;
  isWinner: boolean;
  isHostViewer: boolean;
  remainingSeconds: number;
  onRemoveBot: (playerId: string) => void;
}

export const SeatNode: React.FC<SeatNodeProps> = ({
  seat,
  seatIdx,
  isDealer,
  isActionSeat,
  isYou,
  isWinner,
  isHostViewer,
  remainingSeconds,
  onRemoveBot
}) => {
  if (!seat) {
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
      {isDealer && <span className="dealer-puck">D</span>}
      {seat.bet_this_street > 0 && <span className="street-bet-pill">{seat.bet_this_street}</span>}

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
              title="Remove bot"
              type="button"
            >
              x
            </button>
          )}
        </div>
        <div className="seat-stack">{seat.stack.toLocaleString()}</div>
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
