import React, { useEffect, useState } from "react";
import { LegalActions, SeatState, TableState } from "../types";

interface ActionBarProps {
  table: TableState;
  yourSeat: SeatState | null;
  legal: LegalActions | null;
  onAction: (action: string, amount?: number) => void;
  onRebuy: () => void;
}

export const ActionBar: React.FC<ActionBarProps> = ({
  table,
  yourSeat,
  legal,
  onAction,
  onRebuy
}) => {
  const minRaise = legal?.min_raise_to ?? 0;
  const maxRaise = legal?.max_raise_to ?? 0;
  const [raiseTo, setRaiseTo] = useState(minRaise);

  useEffect(() => {
    setRaiseTo(minRaise);
  }, [minRaise, maxRaise, table.hand_number, table.street, table.current_bet]);

  if (!yourSeat) {
    return <div className="action-bar action-bar-idle">Spectating table</div>;
  }

  const canRebuy =
    yourSeat.stack === 0 &&
    (!yourSeat.in_hand || table.street === "WAITING" || table.street === "SHOWDOWN");

  if (canRebuy) {
    return (
      <div className="action-bar action-bar-idle">
        <button className="btn btn-primary" onClick={onRebuy} type="button">
          Rebuy to {table.starting_stack.toLocaleString()}
        </button>
      </div>
    );
  }

  if (!legal) {
    return (
      <div className="action-bar action-bar-idle">
        {table.street === "WAITING"
          ? "Waiting for host to start..."
          : table.street === "SHOWDOWN"
          ? "Showdown — next hand dealing shortly"
          : "Waiting for other players..."}
      </div>
    );
  }

  const clampRaise = (val: number) => Math.max(minRaise, Math.min(maxRaise, Math.round(val)));
  const potAfterCall = table.pot + legal.call_amount;
  const halfPotTarget = clampRaise(table.current_bet + Math.max(table.big_blind, Math.floor(potAfterCall * 0.5)));
  const potTarget = clampRaise(table.current_bet + Math.max(table.big_blind, potAfterCall));

  return (
    <div className="action-bar">
      {legal.can_raise && (
        <div className="raise-controls">
          <div className="preset-row">
            <button type="button" className="btn-chip" onClick={() => setRaiseTo(minRaise)}>
              Min
            </button>
            <button type="button" className="btn-chip" onClick={() => setRaiseTo(halfPotTarget)}>
              1/2 Pot
            </button>
            <button type="button" className="btn-chip" onClick={() => setRaiseTo(potTarget)}>
              Pot
            </button>
            <button type="button" className="btn-chip" onClick={() => setRaiseTo(maxRaise)}>
              All-In
            </button>
          </div>
          <div className="slider-row">
            <input
              type="range"
              min={minRaise}
              max={maxRaise}
              step={Math.max(1, table.small_blind)}
              value={raiseTo}
              onChange={(e) => setRaiseTo(Number(e.target.value))}
            />
            <span className="raise-readout">{raiseTo.toLocaleString()}</span>
          </div>
        </div>
      )}

      <div className="primary-actions">
        <button
          type="button"
          className="btn btn-danger"
          onClick={() => onAction("fold")}
          disabled={!legal.can_fold}
        >
          Fold
        </button>

        {legal.can_check ? (
          <button type="button" className="btn btn-secondary" onClick={() => onAction("check")}>
            Check
          </button>
        ) : (
          <button type="button" className="btn btn-secondary" onClick={() => onAction("call")}>
            Call {legal.call_amount.toLocaleString()}
          </button>
        )}

        {legal.can_raise && (
          <button
            type="button"
            className="btn btn-primary"
            onClick={() => onAction("raise", raiseTo)}
          >
            {raiseTo >= maxRaise ? "All-In" : table.current_bet === 0 ? `Bet ${raiseTo}` : `Raise ${raiseTo}`}
          </button>
        )}
      </div>
    </div>
  );
};
