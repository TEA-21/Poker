import React, { useMemo } from "react";
import {
  POKER_HAND_RANKINGS,
  evaluateCurrentPlayerHand,
  MiniCardSpec
} from "../utils/handRankings";

interface HandRankingsPanelProps {
  holeCards: string[] | null | undefined;
  communityCards: string[] | null | undefined;
  viewerHandName: string | null;
  folded: boolean;
  onClose: () => void;
}

const SUIT_GLYPH: Record<MiniCardSpec["suit"], string> = {
  s: "♠",
  h: "♥",
  d: "♦",
  c: "♣"
};

export const HandRankingsPanel: React.FC<HandRankingsPanelProps> = ({
  holeCards,
  communityCards,
  viewerHandName,
  folded,
  onClose
}) => {
  const currentHand = useMemo(
    () => (folded ? null : evaluateCurrentPlayerHand(holeCards, communityCards)),
    [holeCards, communityCards, folded]
  );

  const summaryTitle = currentHand
    ? viewerHandName && !currentHand.isPreflop
      ? viewerHandName
      : currentHand.detail
    : null;

  return (
    <aside className="log-drawer hands-drawer" aria-label="Poker hand rankings">
      <div className="log-header">
        <span>Hand Rankings</span>
        <button
          type="button"
          className="btn-remove-bot"
          onClick={onClose}
          aria-label="Close hand rankings"
        >
          ×
        </button>
      </div>

      <div className="hands-status-banner" aria-live="polite">
        {currentHand ? (
          <>
            <div className="hands-status-top">
              <span className="hands-status-kicker">Your Current Hand</span>
              <span className="hands-status-rank mono">
                Rank #{currentHand.rank} of 10
              </span>
            </div>
            <div className="hands-status-main">
              <strong>{summaryTitle}</strong>
              <span className="hands-status-tier">{currentHand.strengthTier}</span>
            </div>
            <p className="hands-status-sub">
              {currentHand.rank === 1
                ? "Unbeatable — highest possible hand in Texas Hold'em."
                : currentHand.rank === 10
                  ? "Lowest category — wins only if nobody makes a pair or better."
                  : `Beats ${currentHand.beatsCount} weaker ${
                      currentHand.beatsCount === 1 ? "hand" : "hands"
                    } · loses to ${currentHand.losesToCount} stronger ${
                      currentHand.losesToCount === 1 ? "hand" : "hands"
                    }.`}
            </p>
          </>
        ) : (
          <p className="hands-status-empty">
            {folded
              ? "You folded this hand. Reference chart from best (1) to weakest (10)."
              : "Deal a hand to highlight your live hand strength on the chart below."}
          </p>
        )}
      </div>

      <div className="hands-chart-body">
        <div className="hands-ladder-edge" aria-hidden="true">
          <span>▲ BEST</span>
          <span>1–10 RANKING</span>
        </div>

        <ol className="hands-ranking-list">
          {POKER_HAND_RANKINGS.map((entry) => {
            const isCurrent = currentHand?.rank === entry.rank;
            return (
              <li
                key={entry.rank}
                className={`hand-rank-row ${isCurrent ? "hand-rank-row-current" : ""}`}
                aria-current={isCurrent ? "true" : undefined}
              >
                <div className="hand-rank-meta">
                  <div className="hand-rank-title-row">
                    <span className="hand-rank-num mono">{entry.rank}</span>
                    <span className="hand-rank-name">{entry.name}</span>
                  </div>
                  <span className="hand-rank-desc">
                    {isCurrent ? "Your hand" : entry.shortDesc}
                  </span>
                </div>

                <div className="hand-rank-cards" aria-hidden="true">
                  {entry.cards.map((card, idx) => {
                    const isRed = card.suit === "h" || card.suit === "d";
                    return (
                      <span
                        key={idx}
                        className={`mini-rank-card ${
                          card.active ? "mini-rank-card-active" : "mini-rank-card-dim"
                        } ${isRed ? "mini-card-red" : "mini-card-ink"}`}
                      >
                        <span className="mini-card-rank">{card.rank}</span>
                        <span className="mini-card-suit">{SUIT_GLYPH[card.suit]}</span>
                      </span>
                    );
                  })}
                </div>
              </li>
            );
          })}
        </ol>

        <div className="hands-ladder-edge hands-ladder-bottom" aria-hidden="true">
          <span>▼ WEAKEST</span>
          <span>BRIGHT CARDS = MADE HAND</span>
        </div>
      </div>
    </aside>
  );
};
