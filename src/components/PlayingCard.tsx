import React from "react";

interface PlayingCardProps {
  code?: string;
  hidden?: boolean;
  small?: boolean;
  index?: number;
}

const SUIT_SYMBOLS: Record<string, string> = {
  s: "♠",
  h: "♥",
  d: "♦",
  c: "♣"
};

const SUIT_NAMES: Record<string, string> = {
  s: "Spades",
  h: "Hearts",
  d: "Diamonds",
  c: "Clubs"
};

export const PlayingCard: React.FC<PlayingCardProps> = ({
  code,
  hidden = false,
  small = false,
  index = 0
}) => {
  if (hidden || !code) {
    return (
      <div
        className={`card card-back ${small ? "card-sm" : ""}`}
        aria-label="Hidden card"
        style={{ ["--deal-idx" as string]: index }}
      >
        <div className="card-back-frame">
          <svg
            className="card-back-medallion"
            viewBox="0 0 24 24"
            fill="none"
            aria-hidden="true"
          >
            <path
              d="M12 3L19 12L12 21L5 12L12 3Z"
              stroke="currentColor"
              strokeWidth="1.25"
            />
            <circle cx="12" cy="12" r="2.2" fill="currentColor" />
          </svg>
        </div>
      </div>
    );
  }

  const rank = code[0] === "T" ? "10" : code[0];
  const suitKey = code[1]?.toLowerCase() ?? "s";
  const isRed = suitKey === "h" || suitKey === "d";
  const symbol = SUIT_SYMBOLS[suitKey] ?? "";
  const suitName = SUIT_NAMES[suitKey] ?? "";
  const isTen = rank === "10";

  return (
    <div
      className={`card card-face ${isRed ? "card-red" : "card-ink"} ${small ? "card-sm" : ""}`}
      aria-label={`${rank} of ${suitName}`}
      style={{ ["--deal-idx" as string]: index }}
    >
      <div className="card-corner">
        <span className={`card-rank ${isTen ? "card-rank-ten" : ""}`}>{rank}</span>
        <span className="card-mini-suit" aria-hidden="true">
          {symbol}
        </span>
      </div>
      <span className="card-center-suit" aria-hidden="true">
        {symbol}
      </span>
    </div>
  );
};
