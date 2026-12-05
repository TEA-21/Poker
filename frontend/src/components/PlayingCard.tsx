import React from "react";

interface PlayingCardProps {
  code?: string;
  hidden?: boolean;
  small?: boolean;
}

const SUIT_SYMBOLS: Record<string, string> = {
  s: "♠",
  h: "♥",
  d: "♦",
  c: "♣"
};

export const PlayingCard: React.FC<PlayingCardProps> = ({ code, hidden = false, small = false }) => {
  if (hidden || !code) {
    return <div className={`card card-back ${small ? "card-sm" : ""}`} aria-label="Hidden card" />;
  }

  const rank = code[0] === "T" ? "10" : code[0];
  const suitKey = code[1]?.toLowerCase() ?? "s";
  const isRed = suitKey === "h" || suitKey === "d";
  const symbol = SUIT_SYMBOLS[suitKey] ?? "";

  return (
    <div className={`card card-face ${isRed ? "card-red" : "card-ink"} ${small ? "card-sm" : ""}`}>
      <span className="card-rank">{rank}</span>
      <span className="card-suit">{symbol}</span>
    </div>
  );
};
