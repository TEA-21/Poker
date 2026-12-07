import React, { useEffect, useMemo, useState } from "react";
import { LegalActions, SeatState, TableState } from "../types";

interface ActionBarProps {
  table: TableState;
  yourSeat: SeatState | null;
  legal: LegalActions | null;
  shortcutsDisabled?: boolean;
  onAction: (action: string, amount?: number) => void;
  onRebuy: () => void;
}

interface PresetOption {
  label: string;
  value: number;
}

export const ActionBar: React.FC<ActionBarProps> = ({
  table,
  yourSeat,
  legal,
  shortcutsDisabled = false,
  onAction,
  onRebuy
}) => {
  const minRaise = legal?.min_raise_to ?? 0;
  const maxRaise = legal?.max_raise_to ?? 0;
  const [raiseTo, setRaiseTo] = useState(minRaise);

  useEffect(() => {
    setRaiseTo(minRaise);
  }, [minRaise, maxRaise, table.hand_number, table.street, table.current_bet]);

  const clampRaise = (val: number) => Math.max(minRaise, Math.min(maxRaise, Math.round(val)));
  const currentRaise = clampRaise(raiseTo);

  const presets = useMemo<PresetOption[]>(() => {
    if (!legal?.can_raise || maxRaise <= minRaise) return [];
    const clamp = (val: number) => Math.max(minRaise, Math.min(maxRaise, Math.round(val)));
    const potAfterCall = table.pot + legal.call_amount;
    const potTarget = clamp(table.current_bet + Math.max(table.big_blind, potAfterCall));

    if (table.street === "PREFLOP" && table.raises_this_street === 0) {
      return [
        { label: "2.5×", value: clamp(table.big_blind * 2.5) },
        { label: "3×", value: clamp(table.big_blind * 3) },
        { label: "Pot", value: potTarget },
        { label: "All-In", value: maxRaise }
      ];
    }
    if (table.street === "PREFLOP") {
      return [
        { label: "Min", value: minRaise },
        { label: "3×", value: clamp(table.current_bet * 3) },
        { label: "Pot", value: potTarget },
        { label: "All-In", value: maxRaise }
      ];
    }

    const halfPot = clamp(
      table.current_bet + Math.max(table.big_blind, Math.floor(potAfterCall * 0.5))
    );
    const twoThirdsPot = clamp(
      table.current_bet + Math.max(table.big_blind, Math.floor(potAfterCall * 0.67))
    );
    return [
      { label: "Min", value: minRaise },
      { label: "½ Pot", value: halfPot },
      { label: "⅔ Pot", value: twoThirdsPot },
      { label: "Pot", value: potTarget },
      { label: "All-In", value: maxRaise }
    ];
  }, [
    legal?.can_raise,
    legal?.call_amount,
    minRaise,
    maxRaise,
    table.pot,
    table.current_bet,
    table.big_blind,
    table.street,
    table.raises_this_street
  ]);

  useEffect(() => {
    if (!legal || shortcutsDisabled) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.metaKey || e.ctrlKey || e.altKey) return;
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
      const key = e.key.toLowerCase();
      if (key === "f" && legal.can_fold && !legal.can_check) {
        e.preventDefault();
        onAction("fold");
      } else if (key === "c") {
        e.preventDefault();
        onAction(legal.can_check ? "check" : "call");
      } else if (key === "r" && legal.can_raise) {
        e.preventDefault();
        onAction("raise", currentRaise);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [legal, shortcutsDisabled, onAction, currentRaise]);

  if (!yourSeat) {
    return (
      <footer className="action-bar action-bar-idle">
        <span className="idle-copy">Spectating table</span>
      </footer>
    );
  }

  const canRebuy =
    yourSeat.stack === 0 &&
    (!yourSeat.in_hand || table.street === "WAITING" || table.street === "SHOWDOWN");

  if (canRebuy) {
    return (
      <footer className="action-bar action-bar-idle">
        <button className="btn btn-primary" onClick={onRebuy} type="button">
          Rebuy to {table.starting_stack.toLocaleString()}
        </button>
      </footer>
    );
  }

  if (!legal) {
    return (
      <footer className="action-bar action-bar-idle">
        <span className="idle-copy">
          {yourSeat.sitting_out
            ? "Sitting out — select Sit In to rejoin on the next deal"
            : table.street === "WAITING"
              ? "Add bots or share your room code, then press Deal"
              : table.street === "SHOWDOWN"
                ? "Showdown — next hand dealing shortly"
                : "Waiting for action around the table"}
        </span>
      </footer>
    );
  }

  const hasRaiseRange = maxRaise > minRaise;
  const isCallAllIn = !legal.can_check && yourSeat.stack <= legal.call_amount;

  return (
    <footer className="action-bar">
      <div className="action-dock-inner">
        {legal.can_raise && hasRaiseRange && (
          <div className="raise-controls">
            <div className="preset-row">
              {presets.map((preset) => (
                <button
                  key={preset.label}
                  type="button"
                  className={`btn-chip mono ${currentRaise === preset.value ? "btn-chip-active" : ""}`}
                  onClick={() => setRaiseTo(preset.value)}
                >
                  {preset.label}
                </button>
              ))}
            </div>
            <div className="slider-row">
              <input
                type="range"
                aria-label="Raise amount"
                min={minRaise}
                max={maxRaise}
                step={1}
                value={currentRaise}
                onChange={(e) => setRaiseTo(Number(e.target.value))}
              />
              <span className="raise-readout mono">{currentRaise.toLocaleString()}</span>
            </div>
          </div>
        )}

        <div className="primary-actions">
          <button
            type="button"
            className="btn btn-danger"
            onClick={() => onAction("fold")}
            disabled={!legal.can_fold || legal.can_check}
            title={legal.can_check ? "Check is free" : "Fold (F)"}
          >
            <span>Fold</span>
            {!legal.can_check && <kbd className="kbd-hint mono">F</kbd>}
          </button>

          {legal.can_check ? (
            <button
              type="button"
              className="btn btn-secondary"
              onClick={() => onAction("check")}
              title="Check (C)"
            >
              <span>Check</span>
              <kbd className="kbd-hint mono">C</kbd>
            </button>
          ) : (
            <button
              type="button"
              className="btn btn-secondary"
              onClick={() => onAction("call")}
              title="Call (C)"
            >
              <span>
                {isCallAllIn
                  ? `Call All-In ${legal.call_amount.toLocaleString()}`
                  : `Call ${legal.call_amount.toLocaleString()}`}
              </span>
              <kbd className="kbd-hint mono">C</kbd>
            </button>
          )}

          {legal.can_raise && (
            <button
              type="button"
              className="btn btn-primary"
              onClick={() => onAction("raise", currentRaise)}
              title="Bet / Raise (R)"
            >
              <span>
                {currentRaise >= maxRaise
                  ? `All-In ${currentRaise.toLocaleString()}`
                  : table.current_bet === 0
                    ? `Bet ${currentRaise.toLocaleString()}`
                    : `Raise ${currentRaise.toLocaleString()}`}
              </span>
              <kbd className="kbd-hint mono">R</kbd>
            </button>
          )}
        </div>
      </div>
    </footer>
  );
};
