import fs from "node:fs";
import path from "node:path";
import { PokerTable, Street } from "../engine/game";
import { mixSeed, Rng } from "../engine/rng";
import {
  analyzeDrawAndTexture,
  estimateEquity,
  estimateRangeContext,
  evaluateHeroHandState,
  positionBucket,
  preflopStrength
} from "./abstraction";
import { CFRBot } from "./cfrBot";
import { LAGBot, TAGBot } from "./heuristicBot";
import { BaseBot } from "./interface";
import {
  FEATURE_DIM,
  NEURAL_ACTION_COUNT,
  NeuralBot,
  NeuralPolicyPortfolio,
  NeuralQNetwork,
  TwinNeuralEnsemble,
  clearNeuralPolicyCache,
  extractNeuralFeatures,
  legalNeuralActions,
  neuralActionToConcrete
} from "./neuralBot";
import { OpponentTracker } from "./opponentModel";

interface QSample {
  x: Float64Array;
  legalMask: Uint8Array;
  targets: Float64Array;
  weight: number;
}

export function solveMinimaxPortfolio(
  payoffRows: number[][],
  iterations = 3000
): { weights: number[]; oppWeights: number[]; worstValue: number; gameValue: number } {
  const numRows = payoffRows.length;
  if (numRows === 0) {
    return { weights: [], oppWeights: [], worstValue: 0, gameValue: 0 };
  }
  const numCols = payoffRows[0].length;
  if (numRows === 1 || numCols === 0) {
    const worst = numCols === 0 ? 0 : Math.min(...payoffRows[0]);
    return {
      weights: [1],
      oppWeights: numCols > 0 ? new Array(numCols).fill(1 / numCols) : [],
      worstValue: worst,
      gameValue: worst
    };
  }

  const rowRegret = new Float64Array(numRows);
  const colRegret = new Float64Array(numCols);
  const rowAvg = new Float64Array(numRows);
  const colAvg = new Float64Array(numCols);
  const rowStrat = new Float64Array(numRows);
  const colStrat = new Float64Array(numCols);

  const normalizeRegret = (regret: Float64Array, out: Float64Array): void => {
    let sum = 0;
    for (let i = 0; i < regret.length; i++) {
      if (regret[i] > 0) sum += regret[i];
    }
    if (sum > 1e-12) {
      for (let i = 0; i < regret.length; i++) {
        out[i] = regret[i] > 0 ? regret[i] / sum : 0;
      }
    } else {
      const u = 1 / regret.length;
      for (let i = 0; i < regret.length; i++) out[i] = u;
    }
  };

  let weightSum = 0;
  for (let t = 1; t <= iterations; t++) {
    normalizeRegret(rowRegret, rowStrat);
    normalizeRegret(colRegret, colStrat);

    let ev = 0;
    const rowUtil = new Float64Array(numRows);
    for (let i = 0; i < numRows; i++) {
      let u = 0;
      const row = payoffRows[i];
      for (let j = 0; j < numCols; j++) {
        u += row[j] * colStrat[j];
      }
      rowUtil[i] = u;
      ev += rowStrat[i] * u;
    }

    const colLoss = new Float64Array(numCols);
    for (let j = 0; j < numCols; j++) {
      let loss = 0;
      for (let i = 0; i < numRows; i++) {
        loss += rowStrat[i] * payoffRows[i][j];
      }
      colLoss[j] = loss;
    }

    for (let i = 0; i < numRows; i++) {
      const next = rowRegret[i] + (rowUtil[i] - ev);
      rowRegret[i] = next > 0 ? next : 0;
    }
    for (let j = 0; j < numCols; j++) {
      const next = colRegret[j] + (ev - colLoss[j]);
      colRegret[j] = next > 0 ? next : 0;
    }

    const w = t;
    weightSum += w;
    for (let i = 0; i < numRows; i++) rowAvg[i] += w * rowStrat[i];
    for (let j = 0; j < numCols; j++) colAvg[j] += w * colStrat[j];
  }

  const weights = Array.from(rowAvg, (v) => v / Math.max(1, weightSum));
  const oppWeights = Array.from(colAvg, (v) => v / Math.max(1, weightSum));

  let worstValue = Infinity;
  let gameValue = 0;
  for (let j = 0; j < numCols; j++) {
    let colVal = 0;
    for (let i = 0; i < numRows; i++) {
      colVal += weights[i] * payoffRows[i][j];
    }
    if (colVal < worstValue) worstValue = colVal;
    gameValue += oppWeights[j] * colVal;
  }

  return { weights, oppWeights, worstValue, gameValue };
}

export class AggroLeagueBot implements BaseBot {
  public readonly name = "AggroLeagueBot";
  private rng: Rng;

  constructor(seed: number) {
    this.rng = new Rng(seed);
  }

  reseedForHand(seed: number): void {
    this.rng.reseed(seed);
  }

  act(table: PokerTable, seatIdx: number): [string, number] {
    const seat = table.seats[seatIdx];
    if (!seat) return ["fold", 0];
    const legal = table.getLegalActions(seatIdx);
    const pos = positionBucket(table, seatIdx);

    if (table.street === Street.PREFLOP) {
      const hu = preflopStrength(seat.holeCards);
      if (legal.canRaise && table.raisesThisStreet === 0 && (pos >= 1 || hu >= 0.48)) {
        const sz = Math.trunc(table.bigBlind * 2.5);
        return ["raise", Math.max(legal.minRaiseTo, Math.min(legal.maxRaiseTo, sz))];
      }
      if (
        legal.canRaise &&
        table.raisesThisStreet === 1 &&
        (hu >= 0.57 || (pos === 2 && this.rng.next() < 0.35))
      ) {
        const sz = Math.trunc(table.currentBet * 3.0);
        return ["raise", Math.max(legal.minRaiseTo, Math.min(legal.maxRaiseTo, sz))];
      }
      if (legal.canCheck) return ["check", 0];
      if (hu >= 0.66 && legal.callAmount <= table.bigBlind * 14) return ["call", 0];
      if (hu >= 0.77) return ["call", 0];
      return ["fold", 0];
    }

    const hs = evaluateHeroHandState(seat.holeCards, table.communityCards);
    if (legal.canCheck) {
      if (
        legal.canRaise &&
        (hs.hasTopPairOrBetter || (table.street === Street.FLOP && this.rng.next() < 0.6))
      ) {
        const bet = Math.trunc(table.pot * 0.65);
        return ["raise", Math.max(legal.minRaiseTo, Math.min(legal.maxRaiseTo, bet))];
      }
      return ["check", 0];
    }
    if (hs.effectiveCategory >= 2) {
      if (legal.canRaise && table.raisesThisStreet < 2) {
        const target = table.currentBet + Math.trunc((table.pot + legal.callAmount) * 0.75);
        return ["raise", Math.max(legal.minRaiseTo, Math.min(legal.maxRaiseTo, target))];
      }
      return ["call", 0];
    }
    if (hs.hasTopPairOrBetter && legal.callAmount <= table.pot * 0.85) {
      return ["call", 0];
    }
    return ["fold", 0];
  }
}

export class RiverTrapBluffBot implements BaseBot {
  public readonly name = "RiverTrapBluffBot";
  private rng: Rng;

  constructor(seed: number) {
    this.rng = new Rng(seed);
  }

  reseedForHand(seed: number): void {
    this.rng.reseed(seed);
  }

  act(table: PokerTable, seatIdx: number): [string, number] {
    const seat = table.seats[seatIdx];
    if (!seat) return ["fold", 0];
    const legal = table.getLegalActions(seatIdx);
    const pos = positionBucket(table, seatIdx);
    const toCall = legal.callAmount;
    const pot = table.pot;
    const bb = table.bigBlind;
    const clamp = (amt: number): [string, number] => [
      "raise",
      Math.max(legal.minRaiseTo, Math.min(legal.maxRaiseTo, Math.trunc(amt)))
    ];

    if (table.street === Street.PREFLOP) {
      const hu = preflopStrength(seat.holeCards);
      if (table.raisesThisStreet === 0 && legal.canRaise && hu >= (pos === 2 ? 0.44 : 0.54)) {
        return clamp(bb * 2.5);
      }
      if (table.raisesThisStreet === 1) {
        if (legal.canRaise && hu >= 0.6) return clamp(table.currentBet * 3.1);
        if (hu >= 0.51 && toCall <= bb * 3.5) return ["call", 0];
      }
      if (table.raisesThisStreet >= 2) {
        if (legal.canRaise && hu >= 0.77) return clamp(legal.maxRaiseTo);
        if (hu >= 0.62 && toCall <= bb * 10) return ["call", 0];
      }
      return legal.canCheck ? ["check", 0] : ["fold", 0];
    }

    const hs = evaluateHeroHandState(seat.holeCards, table.communityCards);
    if (table.street === Street.FLOP) {
      if (legal.canCheck) {
        if (legal.canRaise && (hs.hasTopPairOrBetter || this.rng.next() < 0.65)) {
          return clamp(pot * 0.48);
        }
        return ["check", 0];
      }
      if (hs.effectiveCategory >= 2) {
        if (legal.canRaise && toCall < seat.stack * 0.5) return clamp(table.currentBet + pot * 0.8);
        return ["call", 0];
      }
      if (hs.hasTopPairOrBetter || (hs.effectiveCategory === 1 && toCall <= pot * 0.85)) {
        return ["call", 0];
      }
      return ["fold", 0];
    }

    if (table.street === Street.TURN) {
      if (legal.canCheck) {
        if (hs.effectiveCategory >= 2) {
          return this.rng.next() < 0.55 ? ["check", 0] : clamp(pot * 0.65);
        }
        if (hs.hasTopPairOrBetter) return ["check", 0];
        if (legal.canRaise && this.rng.next() < 0.45) return clamp(pot * 0.55);
        return ["check", 0];
      }
      if (hs.effectiveCategory >= 1 && (hs.hasTopPairOrBetter || toCall <= pot * 0.85)) {
        return ["call", 0];
      }
      return ["fold", 0];
    }

    if (legal.canCheck) {
      if (hs.effectiveCategory >= 2) {
        return this.rng.next() < 0.6 ? ["check", 0] : clamp(pot * 0.78);
      }
      if (hs.hasTopPairOrBetter) return ["check", 0];
      if (legal.canRaise && this.rng.next() < 0.72) return clamp(pot * 0.58);
      return ["check", 0];
    }
    if (hs.effectiveCategory >= 2) {
      if (legal.canRaise && hs.effectiveCategory >= 3 && toCall < seat.stack * 0.6) {
        return clamp(legal.maxRaiseTo);
      }
      return ["call", 0];
    }
    if (hs.effectiveCategory >= 1) return ["call", 0];
    return ["fold", 0];
  }
}

export class RedLineManiacBot implements BaseBot {
  public readonly name = "RedLineManiacBot";
  private rng: Rng;

  constructor(seed: number) {
    this.rng = new Rng(seed);
  }

  reseedForHand(seed: number): void {
    this.rng.reseed(seed);
  }

  act(table: PokerTable, seatIdx: number): [string, number] {
    const seat = table.seats[seatIdx];
    if (!seat) return ["fold", 0];
    const legal = table.getLegalActions(seatIdx);
    const pot = table.pot;
    const bb = table.bigBlind;
    const clamp = (amt: number): [string, number] => [
      "raise",
      Math.max(legal.minRaiseTo, Math.min(legal.maxRaiseTo, Math.trunc(amt)))
    ];

    if (table.street === Street.PREFLOP) {
      const hu = preflopStrength(seat.holeCards);
      if (table.raisesThisStreet === 0 && legal.canRaise && (hu >= 0.38 || this.rng.next() < 0.65)) {
        return clamp(bb * 2.6);
      }
      if (table.raisesThisStreet === 1 && legal.canRaise && (hu >= 0.45 || this.rng.next() < 0.6)) {
        return clamp(table.currentBet * 3.1);
      }
      if (table.raisesThisStreet === 2 && legal.canRaise && (hu >= 0.5 || this.rng.next() < 0.72)) {
        return clamp(table.currentBet * 2.55);
      }
      if (table.raisesThisStreet >= 3) {
        if (hu >= 0.62) return legal.canRaise ? clamp(legal.maxRaiseTo) : ["call", 0];
        return legal.canCheck ? ["check", 0] : ["fold", 0];
      }
      return legal.canCheck ? ["check", 0] : ["fold", 0];
    }

    const hs = evaluateHeroHandState(seat.holeCards, table.communityCards);
    if (table.street === Street.FLOP) {
      if (legal.canCheck) {
        if (legal.canRaise && (hs.effectiveCategory >= 1 || this.rng.next() < 0.82)) {
          return clamp(Math.max(bb, pot * 0.85));
        }
        return ["check", 0];
      }
      if (legal.canRaise && table.raisesThisStreet < 2 && (hs.effectiveCategory >= 1 || this.rng.next() < 0.68)) {
        return clamp(table.currentBet + Math.max(bb, pot * 0.95));
      }
      if (hs.hasTopPairOrBetter) return ["call", 0];
      return ["fold", 0];
    }

    if (legal.canCheck) {
      if (legal.canRaise && (hs.hasTopPairOrBetter || this.rng.next() < 0.62)) {
        return clamp(Math.max(bb, pot * 0.85));
      }
      return ["check", 0];
    }
    if (hs.effectiveCategory >= 2) {
      return legal.canRaise && table.raisesThisStreet < 2 ? clamp(legal.maxRaiseTo) : ["call", 0];
    }
    if (hs.hasTopPairOrBetter && legal.callAmount <= pot * 0.95) return ["call", 0];
    return ["fold", 0];
  }
}

export class StealthCheckRaiseBot implements BaseBot {
  public readonly name = "StealthCheckRaiseBot";
  private rng: Rng;

  constructor(seed: number) {
    this.rng = new Rng(seed);
  }

  reseedForHand(seed: number): void {
    this.rng.reseed(seed);
  }

  act(table: PokerTable, seatIdx: number, tracker?: OpponentTracker): [string, number] {
    const seat = table.seats[seatIdx];
    if (!seat) return ["fold", 0];
    const legal = table.getLegalActions(seatIdx);
    const pos = positionBucket(table, seatIdx);
    const pot = table.pot;
    const bb = table.bigBlind;
    const toCall = legal.callAmount;
    const clamp = (amt: number): [string, number] => [
      "raise",
      Math.max(legal.minRaiseTo, Math.min(legal.maxRaiseTo, Math.trunc(amt)))
    ];
    let opps = 0;
    for (const s of table.seats) {
      if (s && s.seatIdx !== seatIdx && s.inHand && !s.folded) opps += 1;
    }
    opps = Math.max(1, opps);
    const isHU = opps === 1;

    if (table.street === Street.PREFLOP) {
      const hu = preflopStrength(seat.holeCards);
      if (table.raisesThisStreet === 0) {
        const th = isHU ? (pos === 2 ? 0.35 : 0.49) : pos === 2 ? 0.5 : 0.6;
        if (legal.canRaise && hu >= th) return clamp(bb * 2.25);
        return legal.canCheck ? ["check", 0] : ["fold", 0];
      }
      if (table.raisesThisStreet === 1) {
        if (legal.canRaise && hu >= (isHU ? 0.6 : 0.7)) return clamp(table.currentBet * 3.0);
        if (hu >= (isHU ? 0.37 : 0.55) && toCall <= bb * 3.5) return ["call", 0];
        return legal.canCheck ? ["check", 0] : ["fold", 0];
      }
      if (table.raisesThisStreet === 2) {
        if (legal.canRaise && hu >= 0.75) return clamp(table.currentBet * 2.45);
        if (hu >= 0.58 && toCall <= bb * 11) return ["call", 0];
        return legal.canCheck ? ["check", 0] : ["fold", 0];
      }
      if (hu >= 0.73) return legal.canRaise ? clamp(legal.maxRaiseTo) : ["call", 0];
      return legal.canCheck ? ["check", 0] : ["fold", 0];
    }

    const aggressor = tracker?.getAggressorProfile(table, seatIdx) ?? null;
    const rangeCtx = estimateRangeContext(table, seatIdx, aggressor);
    const eq = estimateEquity(
      seat.holeCards,
      table.communityCards,
      opps,
      18,
      this.rng,
      rangeCtx.rangeTopFrac,
      rangeCtx.postflopFilter
    );
    const hs = evaluateHeroHandState(seat.holeCards, table.communityCards);
    const draw = analyzeDrawAndTexture(seat.holeCards, table.communityCards);
    const potOdds = toCall / Math.max(1, pot + toCall);
    const strongDraw = draw.hasFlushDraw || draw.hasOesd;

    if (table.street === Street.FLOP) {
      if (legal.canCheck) {
        if (legal.canRaise && (eq >= 0.58 || strongDraw || (isHU && this.rng.next() < 0.56))) {
          return clamp(Math.max(bb, pot * 0.55));
        }
        return ["check", 0];
      }
      if (eq >= 0.78 && legal.canRaise && table.raisesThisStreet < 2) {
        return clamp(table.currentBet + Math.max(bb, pot * 0.75));
      }
      if (eq >= potOdds + 0.04 || (strongDraw && toCall <= pot * 0.85)) return ["call", 0];
      return ["fold", 0];
    }

    if (table.street === Street.TURN) {
      if (legal.canCheck) {
        if (legal.canRaise && eq >= 0.82 && this.rng.next() < 0.35) return clamp(pot * 0.68);
        return ["check", 0];
      }
      if (table.raisesThisStreet === 1 && legal.canRaise && toCall <= pot * 0.9) {
        if (eq >= 0.72 || strongDraw || (isHU && hs.effectiveCategory === 0 && this.rng.next() < 0.28)) {
          return clamp(table.currentBet + Math.max(bb, pot * 0.82));
        }
      }
      if (eq >= potOdds + 0.04) return ["call", 0];
      return ["fold", 0];
    }

    if (legal.canCheck) {
      if (legal.canRaise && pos === 2 && eq >= 0.72) return clamp(pot * 0.78);
      return ["check", 0];
    }
    if (table.raisesThisStreet === 1 && legal.canRaise) {
      if (eq >= 0.76) return clamp(table.currentBet + Math.max(bb, pot * 0.95));
      if (isHU && hs.effectiveCategory === 0 && toCall <= pot * 0.85 && this.rng.next() < 0.3) {
        return clamp(table.currentBet + Math.max(bb, pot * 0.85));
      }
    }
    if (hs.hasTopPairOrBetter && toCall <= pot * 1.25) return ["call", 0];
    if (hs.effectiveCategory >= 1 && eq >= potOdds - 0.02 && toCall <= pot * 0.9) return ["call", 0];
    return ["fold", 0];
  }
}

export class DisciplinedTrapStabBot implements BaseBot {
  public readonly name = "DisciplinedTrapStabBot";
  private rng: Rng;

  constructor(seed: number) {
    this.rng = new Rng(seed);
  }

  reseedForHand(seed: number): void {
    this.rng.reseed(seed);
  }

  act(table: PokerTable, seatIdx: number, tracker?: OpponentTracker): [string, number] {
    const seat = table.seats[seatIdx];
    if (!seat) return ["fold", 0];
    const legal = table.getLegalActions(seatIdx);
    const pos = positionBucket(table, seatIdx);
    const pot = table.pot;
    const bb = table.bigBlind;
    const toCall = legal.callAmount;
    const clamp = (amt: number): [string, number] => [
      "raise",
      Math.max(legal.minRaiseTo, Math.min(legal.maxRaiseTo, Math.trunc(amt)))
    ];
    let opps = 0;
    for (const s of table.seats) {
      if (s && s.seatIdx !== seatIdx && s.inHand && !s.folded) opps += 1;
    }
    opps = Math.max(1, opps);
    const isHU = opps === 1;

    if (table.street === Street.PREFLOP) {
      const hu = preflopStrength(seat.holeCards);
      if (table.raisesThisStreet === 0) {
        const th = isHU ? (pos === 2 ? 0.36 : 0.5) : pos === 2 ? 0.5 : 0.6;
        if (legal.canRaise && hu >= th) return clamp(bb * 2.2);
        return legal.canCheck ? ["check", 0] : ["fold", 0];
      }
      if (table.raisesThisStreet === 1) {
        if (legal.canRaise && hu >= 0.72) return clamp(table.currentBet * 3.0);
        if (hu >= (isHU ? 0.44 : 0.56) && toCall <= bb * 3.5) return ["call", 0];
        return legal.canCheck ? ["check", 0] : ["fold", 0];
      }
      if (table.raisesThisStreet === 2) {
        if (legal.canRaise && hu >= 0.79) return clamp(table.currentBet * 2.35);
        if (hu >= 0.66 && toCall <= bb * 11) return ["call", 0];
        return legal.canCheck ? ["check", 0] : ["fold", 0];
      }
      if (hu >= 0.79) return legal.canRaise ? clamp(legal.maxRaiseTo) : ["call", 0];
      if (hu >= 0.74 && toCall <= bb * 22) return ["call", 0];
      return legal.canCheck ? ["check", 0] : ["fold", 0];
    }

    const aggressor = tracker?.getAggressorProfile(table, seatIdx) ?? null;
    const rangeCtx = estimateRangeContext(table, seatIdx, aggressor);
    const eq = estimateEquity(
      seat.holeCards,
      table.communityCards,
      opps,
      18,
      this.rng,
      rangeCtx.rangeTopFrac,
      rangeCtx.postflopFilter
    );
    const hs = evaluateHeroHandState(seat.holeCards, table.communityCards);
    const draw = analyzeDrawAndTexture(seat.holeCards, table.communityCards);
    const potOdds = toCall / Math.max(1, pot + toCall);
    const strongDraw = draw.hasFlushDraw || draw.hasOesd;

    if (table.street === Street.FLOP) {
      if (legal.canCheck) {
        if (legal.canRaise && (eq >= 0.55 || strongDraw || (isHU && this.rng.next() < 0.72))) {
          return clamp(Math.max(bb, pot * 0.42));
        }
        return ["check", 0];
      }
      if (eq >= 0.8 && legal.canRaise && table.raisesThisStreet < 2) {
        return clamp(table.currentBet + Math.max(bb, pot * 0.7));
      }
      if (eq >= potOdds + 0.05 || (strongDraw && toCall <= pot * 0.8)) return ["call", 0];
      return ["fold", 0];
    }

    if (table.street === Street.TURN) {
      if (legal.canCheck) {
        if (legal.canRaise && eq >= 0.74) return clamp(pot * 0.65);
        return ["check", 0];
      }
      if (eq >= 0.84 && legal.canRaise && table.raisesThisStreet < 2) {
        return clamp(table.currentBet + Math.max(bb, pot * 0.8));
      }
      if (eq >= potOdds + 0.06) return ["call", 0];
      return ["fold", 0];
    }

    if (legal.canCheck) {
      if (legal.canRaise && eq >= 0.74) return clamp(pot * 0.72);
      return ["check", 0];
    }
    if (eq >= 0.85 && legal.canRaise && table.raisesThisStreet < 2) {
      return clamp(table.currentBet + Math.max(bb, pot * 0.85));
    }
    if (hs.hasTopPairOrBetter && eq >= potOdds + 0.03 && toCall <= pot * 1.05) return ["call", 0];
    if (hs.effectiveCategory >= 2 && toCall <= pot * 1.5) return ["call", 0];
    return ["fold", 0];
  }
}

export class EquityStationTrapBot implements BaseBot {
  public readonly name = "EquityStationTrapBot";
  private rng: Rng;

  constructor(seed: number) {
    this.rng = new Rng(seed);
  }

  reseedForHand(seed: number): void {
    this.rng.reseed(seed);
  }

  act(table: PokerTable, seatIdx: number, tracker?: OpponentTracker): [string, number] {
    const seat = table.seats[seatIdx];
    if (!seat) return ["fold", 0];
    const legal = table.getLegalActions(seatIdx);
    const pot = table.pot;
    const bb = table.bigBlind;
    const toCall = legal.callAmount;
    const clamp = (amt: number): [string, number] => [
      "raise",
      Math.max(legal.minRaiseTo, Math.min(legal.maxRaiseTo, Math.trunc(amt)))
    ];
    let opps = 0;
    for (const s of table.seats) {
      if (s && s.seatIdx !== seatIdx && s.inHand && !s.folded) opps += 1;
    }
    opps = Math.max(1, opps);

    if (table.street === Street.PREFLOP) {
      const hu = preflopStrength(seat.holeCards);
      if (table.raisesThisStreet === 0) {
        if (legal.canRaise && hu >= 0.44) return clamp(bb * 2.15);
        return legal.canCheck ? ["check", 0] : ["call", 0];
      }
      if (table.raisesThisStreet === 1) {
        if (legal.canRaise && hu >= 0.76) return clamp(table.currentBet * 3.0);
        if (hu >= 0.36 && toCall <= bb * 4.5) return ["call", 0];
        return legal.canCheck ? ["check", 0] : ["fold", 0];
      }
      if (hu >= 0.79) return legal.canRaise ? clamp(legal.maxRaiseTo) : ["call", 0];
      if (hu >= 0.6 && toCall <= bb * 12) return ["call", 0];
      return legal.canCheck ? ["check", 0] : ["fold", 0];
    }

    const aggr = tracker?.getAggressorProfile(table, seatIdx) ?? null;
    const rCtx = estimateRangeContext(table, seatIdx, aggr);
    const eq = estimateEquity(
      seat.holeCards,
      table.communityCards,
      opps,
      18,
      this.rng,
      rCtx.rangeTopFrac,
      rCtx.postflopFilter
    );
    const hs = evaluateHeroHandState(seat.holeCards, table.communityCards);
    const draw = analyzeDrawAndTexture(seat.holeCards, table.communityCards);
    const potOdds = toCall / Math.max(1, pot + toCall);
    const strongDraw = draw.hasFlushDraw || draw.hasOesd;

    if (legal.canCheck) {
      if (table.street === Street.RIVER && legal.canRaise && (eq >= 0.68 || hs.effectiveCategory >= 2)) {
        return clamp(Math.max(bb, pot * 0.78));
      }
      if (table.street === Street.TURN && legal.canRaise && hs.effectiveCategory >= 2 && this.rng.next() < 0.45) {
        return clamp(Math.max(bb, pot * 0.65));
      }
      return ["check", 0];
    }
    if (hs.effectiveCategory >= 2) {
      if (table.street === Street.RIVER && eq >= 0.85 && legal.canRaise && table.raisesThisStreet < 2) {
        return clamp(table.currentBet + Math.max(bb, pot * 0.95));
      }
      return ["call", 0];
    }
    if (hs.hasTopPairOrBetter && eq >= potOdds - 0.04) return ["call", 0];
    if (hs.effectiveCategory >= 1 && eq >= potOdds && toCall <= pot * 1.05) return ["call", 0];
    if (strongDraw && table.street !== Street.RIVER && toCall <= pot * 0.85) return ["call", 0];
    return ["fold", 0];
  }
}

export class PushFoldShoverBot implements BaseBot {
  public readonly name = "PushFoldShoverBot";
  private readonly thSb: number;
  private readonly thBb: number;
  private readonly isoLimpShove: boolean;

  constructor(thSb = 0.55, thBb = 0.57, isoLimpShove = true) {
    this.thSb = thSb;
    this.thBb = thBb;
    this.isoLimpShove = isoLimpShove;
  }

  act(table: PokerTable, seatIdx: number): [string, number] {
    const seat = table.seats[seatIdx];
    if (!seat) return ["fold", 0];
    const legal = table.getLegalActions(seatIdx);
    const hu = preflopStrength(seat.holeCards);
    if (table.street === Street.PREFLOP) {
      if (this.isoLimpShove && table.raisesThisStreet === 0 && legal.canCheck && legal.canRaise) {
        return ["raise", legal.maxRaiseTo];
      }
      const th = table.raisesThisStreet === 0 && !legal.canCheck ? this.thSb : this.thBb;
      if (hu >= th) return legal.canRaise ? ["raise", legal.maxRaiseTo] : ["call", 0];
      return legal.canCheck ? ["check", 0] : ["fold", 0];
    }
    const hs = evaluateHeroHandState(seat.holeCards, table.communityCards);
    if (hs.effectiveCategory >= 2 && legal.canRaise) return ["raise", legal.maxRaiseTo];
    if (legal.canCheck) return ["check", 0];
    if (hs.effectiveCategory >= 2) return ["call", 0];
    return ["fold", 0];
  }
}

export class PostflopOverbetShoverBot implements BaseBot {
  public readonly name = "PostflopOverbetShoverBot";
  private readonly rng: Rng;

  constructor(seed: number) {
    this.rng = new Rng(seed);
  }

  reseedForHand(seed: number): void {
    this.rng.reseed(seed);
  }

  act(table: PokerTable, seatIdx: number): [string, number] {
    const seat = table.seats[seatIdx];
    if (!seat) return ["fold", 0];
    const legal = table.getLegalActions(seatIdx);
    const bb = table.bigBlind;
    const pot = table.pot;
    const clamp = (amt: number): [string, number] => [
      "raise",
      Math.max(legal.minRaiseTo, Math.min(legal.maxRaiseTo, Math.trunc(amt)))
    ];
    if (table.street === Street.PREFLOP) {
      const hu = preflopStrength(seat.holeCards);
      if (table.raisesThisStreet === 0) {
        if (legal.canRaise && hu >= 0.42) return clamp(bb * 2.2);
        return legal.canCheck ? ["check", 0] : ["call", 0];
      }
      if (table.raisesThisStreet === 1) {
        if (hu >= 0.74 && legal.canRaise) return ["raise", legal.maxRaiseTo];
        if (hu >= 0.38 && legal.callAmount <= bb * 4.5) return ["call", 0];
        return legal.canCheck ? ["check", 0] : ["fold", 0];
      }
      if (hu >= 0.74) return legal.canRaise ? ["raise", legal.maxRaiseTo] : ["call", 0];
      return legal.canCheck ? ["check", 0] : ["fold", 0];
    }
    const hs = evaluateHeroHandState(seat.holeCards, table.communityCards);
    const draw = analyzeDrawAndTexture(seat.holeCards, table.communityCards);
    const strongDraw = draw.hasFlushDraw || draw.hasOesd;
    if (legal.canRaise) {
      if (hs.effectiveCategory >= 2 || (strongDraw && this.rng.next() < 0.35)) {
        return ["raise", legal.maxRaiseTo];
      }
    }
    if (legal.canCheck) return ["check", 0];
    if (hs.effectiveCategory >= 2) return ["call", 0];
    if (hs.hasTopPairOrBetter && legal.callAmount <= pot * 0.9) return ["call", 0];
    return ["fold", 0];
  }
}

export class StatPoisonOversizeBot implements BaseBot {
  public readonly name = "StatPoisonOversizeBot";
  private readonly rng: Rng;
  private readonly openSizeBb: number;
  private readonly openThresh: number;
  private readonly shoveThresh: number;
  private readonly threeBetShoveThresh: number;

  reseedForHand(seed: number): void {
    this.rng.reseed(seed);
  }

  constructor(
    openSizeBb = 5.5,
    openThresh = 0.32,
    shoveThresh = 0.74,
    threeBetShoveThresh = 0.74,
    seed = 77
  ) {
    this.openSizeBb = openSizeBb;
    this.openThresh = openThresh;
    this.shoveThresh = shoveThresh;
    this.threeBetShoveThresh = threeBetShoveThresh;
    this.rng = new Rng(seed);
  }

  act(table: PokerTable, seatIdx: number): [string, number] {
    const seat = table.seats[seatIdx];
    if (!seat) return ["fold", 0];
    const legal = table.getLegalActions(seatIdx);
    const str = preflopStrength(seat.holeCards);
    const bb = table.bigBlind;
    const pot = Math.max(1, table.pot);
    const clamp = (amt: number): [string, number] => [
      "raise",
      Math.max(legal.minRaiseTo, Math.min(legal.maxRaiseTo, Math.trunc(amt)))
    ];

    if (table.street === Street.PREFLOP) {
      if (table.raisesThisStreet === 0) {
        if (legal.canCheck) {
          if (str >= 0.58 && legal.canRaise) return clamp(bb * Math.min(6, this.openSizeBb));
          return ["check", 0];
        }
        if (str >= this.shoveThresh && legal.canRaise) return ["raise", legal.maxRaiseTo];
        if (str >= this.openThresh && legal.canRaise) return clamp(bb * this.openSizeBb);
        return ["fold", 0];
      }
      if (table.raisesThisStreet === 1) {
        if (str >= this.threeBetShoveThresh && legal.canRaise) return ["raise", legal.maxRaiseTo];
        if (str >= 0.67 && legal.canRaise && legal.callAmount <= bb * 6) {
          return clamp(table.currentBet * 3.4);
        }
        if (legal.callAmount <= bb * 4.5 && str >= 0.44) return ["call", 0];
        if (legal.callAmount <= bb * 8 && str >= 0.54) return ["call", 0];
        if (str >= 0.72) return ["call", 0];
        return legal.canCheck ? ["check", 0] : ["fold", 0];
      }
      if (str >= Math.min(0.71, this.threeBetShoveThresh)) {
        return legal.canRaise && legal.callAmount < seat.stack * 0.55
          ? ["raise", legal.maxRaiseTo]
          : ["call", 0];
      }
      if (str >= 0.5 && legal.callAmount <= bb * 20) return ["call", 0];
      return legal.canCheck ? ["check", 0] : ["fold", 0];
    }

    const hs = evaluateHeroHandState(seat.holeCards, table.communityCards);
    const draw = analyzeDrawAndTexture(seat.holeCards, table.communityCards);
    const eq = estimateEquity(seat.holeCards, table.communityCards, 1, 20, this.rng);
    const potOdds = legal.callAmount / Math.max(1, pot + legal.callAmount);

    if (legal.canCheck) {
      if (table.street === Street.FLOP && legal.canRaise) {
        if (
          hs.effectiveCategory >= 2 ||
          hs.hasTopPairOrBetter ||
          draw.hasFlushDraw ||
          draw.hasOesd ||
          (table.preflopAggressorSeat === seatIdx && this.rng.next() < 0.62)
        ) {
          return clamp(Math.max(bb, pot * 0.55));
        }
        return ["check", 0];
      }
      if (table.street === Street.TURN && legal.canRaise) {
        if (
          hs.effectiveCategory >= 2 ||
          (hs.hasTopPairOrBetter && eq >= 0.65) ||
          ((draw.hasFlushDraw || draw.hasOesd) && this.rng.next() < 0.5)
        ) {
          return clamp(Math.max(bb, pot * 0.75));
        }
        return ["check", 0];
      }
      if (table.street === Street.RIVER && legal.canRaise) {
        if (hs.effectiveCategory >= 2 || (hs.hasTopPairOrBetter && eq >= 0.72)) {
          return clamp(Math.max(bb, pot * 0.85));
        }
        if (hs.effectiveCategory === 0 && this.rng.next() < 0.22) {
          return clamp(Math.max(bb, pot * 0.85));
        }
        return ["check", 0];
      }
      return ["check", 0];
    }

    if (hs.effectiveCategory >= 2) {
      if (legal.canRaise && eq >= 0.78) return ["raise", legal.maxRaiseTo];
      return ["call", 0];
    }
    if (hs.hasTopPairOrBetter && potOdds <= 0.42 && !draw.boardFourFlush && !draw.boardFourStraight) {
      return ["call", 0];
    }
    if (table.street !== Street.RIVER && (draw.hasFlushDraw || draw.hasOesd) && potOdds <= 0.3) {
      return ["call", 0];
    }
    if (hs.effectiveCategory >= 1 && potOdds <= 0.28 && eq >= potOdds + 0.04) return ["call", 0];
    return ["fold", 0];
  }
}

export class PolarizedPressureBot implements BaseBot {
  public readonly name = "PolarizedPressureBot";
  private readonly rng: Rng;

  constructor(seed = 88) {
    this.rng = new Rng(seed);
  }

  reseedForHand(seed: number): void {
    this.rng.reseed(seed);
  }

  act(table: PokerTable, seatIdx: number): [string, number] {
    const seat = table.seats[seatIdx];
    if (!seat) return ["fold", 0];
    const legal = table.getLegalActions(seatIdx);
    const str = preflopStrength(seat.holeCards);
    const bb = table.bigBlind;
    const pot = Math.max(1, table.pot);
    const clamp = (amt: number): [string, number] => [
      "raise",
      Math.max(legal.minRaiseTo, Math.min(legal.maxRaiseTo, Math.trunc(amt)))
    ];

    if (table.street === Street.PREFLOP) {
      if (table.raisesThisStreet === 0) {
        if (legal.canCheck) {
          if (str >= 0.54 && legal.canRaise) return clamp(bb * 3.5);
          return ["check", 0];
        }
        if (str >= 0.34 && legal.canRaise) return clamp(bb * 2.5);
        return ["fold", 0];
      }
      if (table.raisesThisStreet === 1) {
        if (
          legal.canRaise &&
          legal.callAmount <= bb * 5 &&
          (str >= 0.63 || (str < 0.46 && this.rng.next() < 0.55))
        ) {
          return clamp(table.currentBet * 3.6);
        }
        if (legal.callAmount <= bb * 4.5 && str >= 0.44) return ["call", 0];
        if (str >= 0.66) return ["call", 0];
        return legal.canCheck ? ["check", 0] : ["fold", 0];
      }
      if (str >= 0.72) {
        return legal.canRaise && legal.callAmount < seat.stack * 0.45
          ? ["raise", legal.maxRaiseTo]
          : ["call", 0];
      }
      if (str >= 0.6 && legal.callAmount <= bb * 11) return ["call", 0];
      return legal.canCheck ? ["check", 0] : ["fold", 0];
    }

    const hs = evaluateHeroHandState(seat.holeCards, table.communityCards);
    const draw = analyzeDrawAndTexture(seat.holeCards, table.communityCards);
    const eq = estimateEquity(seat.holeCards, table.communityCards, 1, 18, this.rng);
    const potOdds = legal.callAmount / Math.max(1, pot + legal.callAmount);

    if (legal.canCheck) {
      if (table.street === Street.FLOP && table.preflopAggressorSeat === seatIdx && legal.canRaise) {
        if (hs.effectiveCategory >= 1 || draw.hasFlushDraw || draw.hasOesd || this.rng.next() < 0.55) {
          return clamp(Math.max(bb, pot * 0.42));
        }
        return ["check", 0];
      }
      if (table.street === Street.TURN && legal.canRaise) {
        if (
          hs.hasTopPairOrBetter ||
          hs.effectiveCategory >= 2 ||
          draw.hasFlushDraw ||
          draw.hasOesd ||
          this.rng.next() < 0.55
        ) {
          return clamp(Math.max(bb, pot * 0.95));
        }
        return ["check", 0];
      }
      if (table.street === Street.RIVER && legal.canRaise) {
        if (hs.effectiveCategory >= 2 || (hs.hasTopPairOrBetter && eq >= 0.72)) {
          return clamp(Math.max(bb, pot * 1.1));
        }
        if (hs.effectiveCategory === 0 && this.rng.next() < 0.45) {
          return clamp(Math.max(bb, pot * 1.1));
        }
      }
      return ["check", 0];
    }

    if (hs.effectiveCategory >= 2) {
      if (legal.canRaise && table.street !== Street.FLOP && eq >= 0.82) return ["raise", legal.maxRaiseTo];
      return ["call", 0];
    }
    if (hs.hasTopPairOrBetter && potOdds <= 0.45) return ["call", 0];
    if (table.street === Street.RIVER && hs.effectiveCategory >= 1 && potOdds <= 0.42 && eq >= 0.42) {
      return ["call", 0];
    }
    if (
      table.street !== Street.RIVER &&
      (hs.effectiveCategory >= 1 || draw.hasFlushDraw || draw.hasOesd) &&
      potOdds <= 0.34
    ) {
      return ["call", 0];
    }
    return ["fold", 0];
  }
}

export class SelfPreOverrideBot implements BaseBot {
  public readonly name = "SelfPreOverrideBot";
  private readonly base: NeuralBot;
  private readonly openThresh: number;
  private readonly openSizeBb: number;
  private readonly openSizes: number[] | null;
  private readonly shoveThresh: number;
  private readonly threeBetShoveThresh: number;
  private readonly rng: Rng;

  reseedForHand(seed: number): void {
    this.rng.reseed(seed);
    this.base.reseedForHand(seed + 31);
  }

  constructor(
    source: TwinNeuralEnsemble | NeuralPolicyPortfolio,
    openThresh: number,
    openSizeBb: number | number[],
    shoveThresh: number,
    threeBetShoveThresh: number,
    rollouts = 20,
    seed = 42,
    searchSamples = 6
  ) {
    this.base = new NeuralBot(source, rollouts, seed, 0.025, 0.48, searchSamples);
    this.openThresh = openThresh;
    this.openSizes = Array.isArray(openSizeBb) ? openSizeBb : null;
    this.openSizeBb = Array.isArray(openSizeBb) ? openSizeBb[0] : openSizeBb;
    this.shoveThresh = shoveThresh;
    this.threeBetShoveThresh = threeBetShoveThresh;
    this.rng = new Rng(seed + 131);
  }

  act(table: PokerTable, seatIdx: number, tracker?: OpponentTracker): [string, number] {
    const seat = table.seats[seatIdx];
    if (!seat) return ["fold", 0];
    const legal = table.getLegalActions(seatIdx);
    const str = preflopStrength(seat.holeCards);
    if (table.street === Street.PREFLOP) {
      if (table.raisesThisStreet === 0 && !legal.canCheck && legal.canRaise) {
        if (str >= this.shoveThresh) return ["raise", legal.maxRaiseTo];
        if (str >= this.openThresh) {
          const pickedBb = this.openSizes
            ? this.openSizes[this.rng.nextInt(0, this.openSizes.length - 1)]
            : this.openSizeBb;
          const sz = Math.max(
            legal.minRaiseTo,
            Math.min(legal.maxRaiseTo, Math.trunc(table.bigBlind * pickedBb))
          );
          return ["raise", sz];
        }
      }
      if (table.raisesThisStreet >= 1 && str >= this.threeBetShoveThresh && legal.canRaise) {
        return ["raise", legal.maxRaiseTo];
      }
    }
    return this.base.act(table, seatIdx, tracker);
  }
}

export class SelfFourBetTrapBot implements BaseBot {
  public readonly name = "SelfFourBetTrapBot";
  private readonly base: NeuralBot;
  private readonly rng: Rng;
  private readonly flopSmallBet: boolean;

  reseedForHand(seed: number): void {
    this.rng.reseed(seed);
    this.base.reseedForHand(seed + 31);
  }

  constructor(
    source: TwinNeuralEnsemble | NeuralPolicyPortfolio,
    flopSmallBet = false,
    rollouts = 20,
    seed = 77,
    searchSamples = 6
  ) {
    this.base = new NeuralBot(source, rollouts, seed, 0.025, 0.48, searchSamples);
    this.rng = new Rng(seed + 193);
    this.flopSmallBet = flopSmallBet;
  }

  act(table: PokerTable, seatIdx: number, tracker?: OpponentTracker): [string, number] {
    const seat = table.seats[seatIdx];
    if (!seat) return ["fold", 0];
    const legal = table.getLegalActions(seatIdx);
    const bb = table.bigBlind;
    const clamp = (amt: number): [string, number] => [
      "raise",
      Math.max(legal.minRaiseTo, Math.min(legal.maxRaiseTo, Math.trunc(amt)))
    ];
    if (table.street === Street.PREFLOP) {
      const str = preflopStrength(seat.holeCards);
      if (table.raisesThisStreet === 0) {
        if (legal.canCheck) return ["check", 0];
        if (str >= 0.44 && legal.canRaise) return clamp(bb * 2.2);
        return ["fold", 0];
      }
      if (table.raisesThisStreet === 1) {
        if (str >= 0.61 && legal.canRaise) return clamp(table.currentBet * 2.8);
        if (str >= 0.46 && legal.callAmount <= bb * 4.5) return ["call", 0];
        return legal.canCheck ? ["check", 0] : ["fold", 0];
      }
      if (table.raisesThisStreet === 2) {
        if (str >= 0.62 && legal.canRaise) return clamp(table.currentBet * 2.4);
        if (str >= 0.52 && legal.callAmount <= bb * 14) return ["call", 0];
        if (legal.canRaise && this.rng.next() < 0.15 && str < 0.48) {
          return clamp(table.currentBet * 2.4);
        }
        return ["fold", 0];
      }
      if (str >= 0.62) {
        return legal.canRaise && table.raisesThisStreet === 3
          ? ["raise", legal.maxRaiseTo]
          : ["call", 0];
      }
      if (str >= 0.56 && legal.callAmount <= bb * 32) return ["call", 0];
      return ["fold", 0];
    }
    if (this.flopSmallBet && table.street === Street.FLOP && legal.canCheck && legal.canRaise) {
      return clamp(Math.max(bb, table.pot * 0.32));
    }
    return this.base.act(table, seatIdx, tracker);
  }
}

export class StandaloneFourBetFlopSpamBot implements BaseBot {
  public readonly name = "StandaloneFourBetFlopSpamBot";
  private readonly rng: Rng;

  constructor(seed = 91) {
    this.rng = new Rng(seed);
  }

  reseedForHand(seed: number): void {
    this.rng.reseed(seed);
  }

  act(table: PokerTable, seatIdx: number, tracker?: OpponentTracker): [string, number] {
    const seat = table.seats[seatIdx];
    if (!seat) return ["fold", 0];
    const legal = table.getLegalActions(seatIdx);
    const bb = table.bigBlind;
    const pot = Math.max(1, table.pot);
    const clamp = (amt: number): [string, number] => [
      "raise",
      Math.max(legal.minRaiseTo, Math.min(legal.maxRaiseTo, Math.trunc(amt)))
    ];
    if (table.street === Street.PREFLOP) {
      const str = preflopStrength(seat.holeCards);
      if (table.raisesThisStreet === 0) {
        if (legal.canCheck) return ["check", 0];
        if (str >= 0.44 && legal.canRaise) return clamp(bb * 2.2);
        return ["fold", 0];
      }
      if (table.raisesThisStreet === 1) {
        if (str >= 0.6 && legal.canRaise) return clamp(table.currentBet * 2.8);
        if (str >= 0.46 && legal.callAmount <= bb * 4.5) return ["call", 0];
        return legal.canCheck ? ["check", 0] : ["fold", 0];
      }
      if (table.raisesThisStreet === 2) {
        if (str >= 0.62 && legal.canRaise) return clamp(table.currentBet * 2.4);
        if (str >= 0.53 && legal.callAmount <= bb * 14) return ["call", 0];
        if (legal.canRaise && this.rng.next() < 0.14 && str < 0.48) {
          return clamp(table.currentBet * 2.4);
        }
        return ["fold", 0];
      }
      if (str >= 0.62) {
        return legal.canRaise && table.raisesThisStreet === 3
          ? ["raise", legal.maxRaiseTo]
          : ["call", 0];
      }
      if (str >= 0.56 && legal.callAmount <= bb * 32) return ["call", 0];
      return ["fold", 0];
    }

    const hs = evaluateHeroHandState(seat.holeCards, table.communityCards);
    const draw = analyzeDrawAndTexture(seat.holeCards, table.communityCards);
    const agg = tracker?.getAggressorProfile(table, seatIdx) ?? null;
    const rCtx = estimateRangeContext(table, seatIdx, agg);
    const eq = estimateEquity(
      seat.holeCards,
      table.communityCards,
      1,
      20,
      this.rng,
      rCtx.rangeTopFrac,
      rCtx.postflopFilter
    );
    const potOdds = legal.callAmount / Math.max(1, pot + legal.callAmount);

    if (legal.canCheck) {
      if (table.street === Street.FLOP && legal.canRaise) {
        return clamp(Math.max(bb, pot * 0.32));
      }
      if (table.street === Street.TURN && legal.canRaise) {
        if (hs.effectiveCategory >= 2 || (hs.hasTopPairOrBetter && eq >= 0.62)) {
          return clamp(Math.max(bb, pot * 0.62));
        }
        if (draw.hasFlushDraw || draw.hasOesd || this.rng.next() < 0.25) {
          return clamp(Math.max(bb, pot * 0.45));
        }
      }
      if (table.street === Street.RIVER && legal.canRaise) {
        if (hs.effectiveCategory >= 2 || (hs.hasTopPairOrBetter && eq >= 0.72)) {
          return clamp(Math.max(bb, pot * 0.75));
        }
        if (hs.effectiveCategory === 0 && this.rng.next() < 0.22) {
          return clamp(Math.max(bb, pot * 0.75));
        }
      }
      return ["check", 0];
    }

    if (hs.effectiveCategory >= 2) {
      if (legal.canRaise && eq >= 0.76 && table.raisesThisStreet < 2) {
        return ["raise", legal.maxRaiseTo];
      }
      return ["call", 0];
    }
    if (eq >= potOdds + 0.03) return ["call", 0];
    if (hs.hasTopPairOrBetter && potOdds <= 0.44 && !draw.boardFourFlush && !draw.boardFourStraight) {
      return ["call", 0];
    }
    if (table.street !== Street.RIVER && (draw.hasFlushDraw || draw.hasOesd) && potOdds <= 0.32) {
      return ["call", 0];
    }
    return ["fold", 0];
  }
}

export class Small4BetBaitBot implements BaseBot {
  public readonly name = "Small4BetBaitBot";
  private readonly base: NeuralBot;
  private readonly openThresh: number;
  private readonly fourBetThresh: number;
  private readonly fourBetMult: number;
  private readonly isoThreeBet: boolean;

  reseedForHand(seed: number): void {
    this.base.reseedForHand(seed + 31);
  }

  constructor(
    source: TwinNeuralEnsemble | NeuralPolicyPortfolio,
    openThresh = 0.0,
    fourBetThresh = 0.58,
    fourBetMult = 2.2,
    isoThreeBet = false,
    rollouts = 20,
    seed = 97,
    searchSamples = 6
  ) {
    this.base = new NeuralBot(source, rollouts, seed, 0.025, 0.48, searchSamples);
    this.openThresh = openThresh;
    this.fourBetThresh = fourBetThresh;
    this.fourBetMult = fourBetMult;
    this.isoThreeBet = isoThreeBet;
  }

  act(table: PokerTable, seatIdx: number, tracker?: OpponentTracker): [string, number] {
    const seat = table.seats[seatIdx];
    if (!seat) return ["fold", 0];
    const legal = table.getLegalActions(seatIdx);
    const bb = table.bigBlind;
    const clamp = (amt: number): [string, number] => [
      "raise",
      Math.max(legal.minRaiseTo, Math.min(legal.maxRaiseTo, Math.trunc(amt)))
    ];
    if (table.street === Street.PREFLOP) {
      const str = preflopStrength(seat.holeCards);
      if (table.raisesThisStreet === 0) {
        if (legal.canCheck) return ["check", 0];
        if (str >= this.openThresh && legal.canRaise) return clamp(bb * 2.0);
        return ["fold", 0];
      }
      if (table.raisesThisStreet === 1) {
        if (this.isoThreeBet && str >= 0.56 && legal.canRaise) {
          return clamp(table.currentBet * 2.8);
        }
        return this.base.act(table, seatIdx, tracker);
      }
      if (table.raisesThisStreet === 2) {
        if (str >= this.fourBetThresh && legal.canRaise) {
          return clamp(table.currentBet * this.fourBetMult);
        }
        return ["fold", 0];
      }
      if (str >= this.fourBetThresh) return ["call", 0];
      return ["fold", 0];
    }
    return this.base.act(table, seatIdx, tracker);
  }
}

export class StandaloneSmall4BetBaitBot implements BaseBot {
  public readonly name = "StandaloneSmall4BetBaitBot";
  private readonly rng: Rng;
  private readonly openThresh: number;
  private readonly fourBetThresh: number;
  private readonly fourBetMult: number;

  reseedForHand(seed: number): void {
    this.rng.reseed(seed);
  }

  constructor(openThresh = 0.0, fourBetThresh = 0.58, fourBetMult = 2.2, seed = 103) {
    this.rng = new Rng(seed);
    this.openThresh = openThresh;
    this.fourBetThresh = fourBetThresh;
    this.fourBetMult = fourBetMult;
  }

  act(table: PokerTable, seatIdx: number, tracker?: OpponentTracker): [string, number] {
    const seat = table.seats[seatIdx];
    if (!seat) return ["fold", 0];
    const legal = table.getLegalActions(seatIdx);
    const bb = table.bigBlind;
    const pot = Math.max(1, table.pot);
    const clamp = (amt: number): [string, number] => [
      "raise",
      Math.max(legal.minRaiseTo, Math.min(legal.maxRaiseTo, Math.trunc(amt)))
    ];
    if (table.street === Street.PREFLOP) {
      const str = preflopStrength(seat.holeCards);
      if (table.raisesThisStreet === 0) {
        if (legal.canCheck) return ["check", 0];
        if (str >= this.openThresh && legal.canRaise) return clamp(bb * 2.0);
        return ["fold", 0];
      }
      if (table.raisesThisStreet === 1) {
        if (str >= 0.6 && legal.canRaise) return clamp(table.currentBet * 2.8);
        if (str >= 0.44 && legal.callAmount <= bb * 4.5) return ["call", 0];
        return legal.canCheck ? ["check", 0] : ["fold", 0];
      }
      if (table.raisesThisStreet === 2) {
        if (str >= this.fourBetThresh && legal.canRaise) {
          return clamp(table.currentBet * this.fourBetMult);
        }
        return ["fold", 0];
      }
      if (str >= this.fourBetThresh) return ["call", 0];
      return ["fold", 0];
    }

    const hs = evaluateHeroHandState(seat.holeCards, table.communityCards);
    const draw = analyzeDrawAndTexture(seat.holeCards, table.communityCards);
    const agg = tracker?.getAggressorProfile(table, seatIdx) ?? null;
    const rCtx = estimateRangeContext(table, seatIdx, agg);
    const eq = estimateEquity(
      seat.holeCards,
      table.communityCards,
      1,
      20,
      this.rng,
      rCtx.rangeTopFrac,
      rCtx.postflopFilter
    );
    const potOdds = legal.callAmount / Math.max(1, pot + legal.callAmount);

    if (legal.canCheck) {
      if (table.street === Street.FLOP && legal.canRaise) {
        if (hs.effectiveCategory >= 2 || hs.hasTopPairOrBetter || eq >= 0.56 || this.rng.next() < 0.35) {
          return clamp(Math.max(bb, pot * 0.42));
        }
      }
      if (table.street === Street.TURN && legal.canRaise) {
        if (hs.effectiveCategory >= 2 || (hs.hasTopPairOrBetter && eq >= 0.62)) {
          return clamp(Math.max(bb, pot * 0.65));
        }
      }
      if (table.street === Street.RIVER && legal.canRaise) {
        if (hs.effectiveCategory >= 2 || (hs.hasTopPairOrBetter && eq >= 0.72)) {
          return clamp(Math.max(bb, pot * 0.78));
        }
        if (hs.effectiveCategory === 0 && this.rng.next() < 0.18) {
          return clamp(Math.max(bb, pot * 0.75));
        }
      }
      return ["check", 0];
    }

    if (hs.effectiveCategory >= 2) {
      if (legal.canRaise && eq >= 0.78 && table.raisesThisStreet < 2) {
        return ["raise", legal.maxRaiseTo];
      }
      return ["call", 0];
    }
    if (eq >= potOdds + 0.03) return ["call", 0];
    if (hs.hasTopPairOrBetter && potOdds <= 0.44 && !draw.boardFourFlush && !draw.boardFourStraight) {
      return ["call", 0];
    }
    if (table.street !== Street.RIVER && (draw.hasFlushDraw || draw.hasOesd) && potOdds <= 0.32) {
      return ["call", 0];
    }
    return ["fold", 0];
  }
}

export class FourBetBluffManiacBot implements BaseBot {
  public readonly name = "FourBetBluffManiacBot";
  private readonly base: NeuralBot;
  private readonly rng: Rng;

  reseedForHand(seed: number): void {
    this.rng.reseed(seed);
    this.base.reseedForHand(seed + 31);
  }

  constructor(
    source: TwinNeuralEnsemble | NeuralPolicyPortfolio,
    rollouts = 20,
    seed = 109,
    searchSamples = 6
  ) {
    this.base = new NeuralBot(source, rollouts, seed, 0.025, 0.48, searchSamples);
    this.rng = new Rng(seed + 257);
  }

  act(table: PokerTable, seatIdx: number, tracker?: OpponentTracker): [string, number] {
    const seat = table.seats[seatIdx];
    if (!seat) return ["fold", 0];
    const legal = table.getLegalActions(seatIdx);
    const bb = table.bigBlind;
    const clamp = (amt: number): [string, number] => [
      "raise",
      Math.max(legal.minRaiseTo, Math.min(legal.maxRaiseTo, Math.trunc(amt)))
    ];
    if (table.street === Street.PREFLOP) {
      const str = preflopStrength(seat.holeCards);
      if (table.raisesThisStreet === 0 && !legal.canCheck) {
        if (str >= 0.25 && legal.canRaise) return clamp(bb * 2.2);
        return ["fold", 0];
      }
      if (table.raisesThisStreet === 2 && legal.canRaise) {
        if (str >= 0.58 || this.rng.next() < 0.52) return clamp(table.currentBet * 2.2);
        return ["fold", 0];
      }
      if (table.raisesThisStreet >= 3) {
        if (str >= 0.62) return ["call", 0];
        return ["fold", 0];
      }
    }
    return this.base.act(table, seatIdx, tracker);
  }
}

export class SelfIsoLimpOversizeBot implements BaseBot {
  public readonly name = "SelfIsoLimpOversizeBot";
  private readonly base: NeuralBot;
  private readonly isoSizesBb: number[];
  private readonly isoMinStr: number;
  private readonly call3BetStr: number;
  private readonly rng: Rng;

  reseedForHand(seed: number): void {
    this.rng.reseed(seed);
    this.base.reseedForHand(seed + 31);
  }

  constructor(
    source: TwinNeuralEnsemble | NeuralPolicyPortfolio,
    isoSizesBb: number[] = [6, 8, 10, 12, 14, 100],
    isoMinStr = 0.0,
    call3BetStr = 0.62,
    rollouts = 20,
    seed = 113,
    searchSamples = 6
  ) {
    this.base = new NeuralBot(source, rollouts, seed, 0.025, 0.48, searchSamples);
    this.isoSizesBb = isoSizesBb;
    this.isoMinStr = isoMinStr;
    this.call3BetStr = call3BetStr;
    this.rng = new Rng(seed + 271);
  }

  act(table: PokerTable, seatIdx: number, tracker?: OpponentTracker): [string, number] {
    const seat = table.seats[seatIdx];
    if (!seat) return ["fold", 0];
    const legal = table.getLegalActions(seatIdx);
    const bb = table.bigBlind;
    const str = preflopStrength(seat.holeCards);
    if (table.street === Street.PREFLOP) {
      const sawLimp = table.actionHistory.some(([st, , a]) => st === Street.PREFLOP && a === "call");
      if (table.raisesThisStreet === 0 && legal.canCheck && sawLimp && legal.canRaise) {
        if (str >= this.isoMinStr) {
          const pickedBb = this.isoSizesBb[this.rng.nextInt(0, this.isoSizesBb.length - 1)];
          const sz = Math.max(
            legal.minRaiseTo,
            Math.min(legal.maxRaiseTo, Math.trunc(bb * pickedBb))
          );
          return ["raise", sz];
        }
        return ["check", 0];
      }
      if (table.raisesThisStreet >= 2 && sawLimp && legal.callAmount > 0) {
        if (str >= this.call3BetStr) {
          return legal.canRaise && str >= 0.72 && table.raisesThisStreet === 2
            ? ["raise", legal.maxRaiseTo]
            : ["call", 0];
        }
        return ["fold", 0];
      }
    }
    return this.base.act(table, seatIdx, tracker);
  }
}

export class StandaloneIsoLimpOversizeBot implements BaseBot {
  public readonly name = "StandaloneIsoLimpOversizeBot";
  private readonly isoSizesBb: number[];
  private readonly isoMinStr: number;
  private readonly rng: Rng;

  reseedForHand(seed: number): void {
    this.rng.reseed(seed);
  }

  constructor(isoSizesBb: number[] = [8, 10, 12], isoMinStr = 0.0, seed = 127) {
    this.isoSizesBb = isoSizesBb;
    this.isoMinStr = isoMinStr;
    this.rng = new Rng(seed);
  }

  act(table: PokerTable, seatIdx: number, tracker?: OpponentTracker): [string, number] {
    const seat = table.seats[seatIdx];
    if (!seat) return ["fold", 0];
    const legal = table.getLegalActions(seatIdx);
    const bb = table.bigBlind;
    const pot = Math.max(1, table.pot);
    const clamp = (amt: number): [string, number] => [
      "raise",
      Math.max(legal.minRaiseTo, Math.min(legal.maxRaiseTo, Math.trunc(amt)))
    ];
    if (table.street === Street.PREFLOP) {
      const str = preflopStrength(seat.holeCards);
      const sawLimp = table.actionHistory.some(([st, , a]) => st === Street.PREFLOP && a === "call");
      if (table.raisesThisStreet === 0) {
        if (legal.canCheck) {
          if (sawLimp && legal.canRaise && str >= this.isoMinStr) {
            const pickedBb = this.isoSizesBb[this.rng.nextInt(0, this.isoSizesBb.length - 1)];
            return clamp(bb * pickedBb);
          }
          return ["check", 0];
        }
        if (str >= 0.42 && legal.canRaise) return clamp(bb * 2.3);
        return ["fold", 0];
      }
      if (table.raisesThisStreet === 1) {
        if (str >= 0.6 && legal.canRaise) return clamp(table.currentBet * 2.8);
        if (str >= 0.45 && legal.callAmount <= bb * 4.5) return ["call", 0];
        return legal.canCheck ? ["check", 0] : ["fold", 0];
      }
      if (str >= 0.62) return ["call", 0];
      return ["fold", 0];
    }

    const hs = evaluateHeroHandState(seat.holeCards, table.communityCards);
    const draw = analyzeDrawAndTexture(seat.holeCards, table.communityCards);
    const agg = tracker?.getAggressorProfile(table, seatIdx) ?? null;
    const rCtx = estimateRangeContext(table, seatIdx, agg);
    const eq = estimateEquity(
      seat.holeCards,
      table.communityCards,
      1,
      20,
      this.rng,
      rCtx.rangeTopFrac,
      rCtx.postflopFilter
    );
    const potOdds = legal.callAmount / Math.max(1, pot + legal.callAmount);

    if (legal.canCheck) {
      if (table.street === Street.FLOP && legal.canRaise) {
        if (hs.effectiveCategory >= 2 || hs.hasTopPairOrBetter || eq >= 0.56 || this.rng.next() < 0.38) {
          return clamp(Math.max(bb, pot * 0.42));
        }
      }
      if (table.street === Street.TURN && legal.canRaise) {
        if (hs.effectiveCategory >= 2 || (hs.hasTopPairOrBetter && eq >= 0.62)) {
          return clamp(Math.max(bb, pot * 0.68));
        }
      }
      if (table.street === Street.RIVER && legal.canRaise) {
        if (hs.effectiveCategory >= 2 || (hs.hasTopPairOrBetter && eq >= 0.72)) {
          return clamp(Math.max(bb, pot * 0.8));
        }
        if (hs.effectiveCategory === 0 && this.rng.next() < 0.2) {
          return clamp(Math.max(bb, pot * 0.75));
        }
      }
      return ["check", 0];
    }

    if (hs.effectiveCategory >= 2) {
      if (legal.canRaise && eq >= 0.78 && table.raisesThisStreet < 2) {
        return ["raise", legal.maxRaiseTo];
      }
      return ["call", 0];
    }
    if (eq >= potOdds + 0.03) return ["call", 0];
    if (hs.hasTopPairOrBetter && potOdds <= 0.44 && !draw.boardFourFlush && !draw.boardFourStraight) {
      return ["call", 0];
    }
    if (table.street !== Street.RIVER && (draw.hasFlushDraw || draw.hasOesd) && potOdds <= 0.32) {
      return ["call", 0];
    }
    return ["fold", 0];
  }
}

class AdamQOptimizer {
  private readonly params: Float64Array[];
  private readonly m: Float64Array[];
  private readonly v: Float64Array[];
  private stepCount = 0;

  constructor(net: NeuralQNetwork) {
    this.params = [net.w1, net.b1, net.w2, net.b2, net.wQ, net.bQ];
    this.m = this.params.map((p) => new Float64Array(p.length));
    this.v = this.params.map((p) => new Float64Array(p.length));
  }

  step(grads: Float64Array[], lr: number, weightDecay = 5e-4): void {
    this.stepCount += 1;
    const beta1 = 0.9;
    const beta2 = 0.999;
    const eps = 1e-8;
    const bc1 = 1 - Math.pow(beta1, this.stepCount);
    const bc2 = 1 - Math.pow(beta2, this.stepCount);

    let normSq = 0;
    for (let p = 0; p < grads.length; p++) {
      const g = grads[p];
      for (let i = 0; i < g.length; i++) normSq += g[i] * g[i];
    }
    const norm = Math.sqrt(normSq);
    const scale = norm > 2.0 ? 2.0 / norm : 1.0;

    for (let p = 0; p < this.params.length; p++) {
      const w = this.params[p];
      const g = grads[p];
      const mp = this.m[p];
      const vp = this.v[p];
      const isWeight = p === 0 || p === 2 || p === 4;

      for (let i = 0; i < w.length; i++) {
        const gi = g[i] * scale;
        mp[i] = beta1 * mp[i] + (1 - beta1) * gi;
        vp[i] = beta2 * vp[i] + (1 - beta2) * gi * gi;
        const mHat = mp[i] / bc1;
        const vHat = vp[i] / bc2;
        if (isWeight && weightDecay > 0) {
          w[i] -= lr * weightDecay * w[i];
        }
        w[i] -= (lr * mHat) / (Math.sqrt(vHat) + eps);
      }
    }
  }
}

export class TwinNeuralFQITrainer {
  public ensemble: TwinNeuralEnsemble;
  private readonly rng: Rng;
  private readonly cfrCheckpoint: string;

  constructor(cfrCheckpoint = "checkpoints/cfr_policy.json", seed = 2026) {
    this.ensemble = new TwinNeuralEnsemble(
      new NeuralQNetwork(FEATURE_DIM, 64, 36, NEURAL_ACTION_COUNT, seed),
      new NeuralQNetwork(FEATURE_DIM, 64, 36, NEURAL_ACTION_COUNT, seed + 503)
    );
    this.rng = new Rng(seed + 79);
    this.cfrCheckpoint = cfrCheckpoint;
  }

  public buildOppBot(
    kind: string,
    seed: number,
    rollouts: number,
    pastPortfolio: NeuralPolicyPortfolio | null,
    oraclePool: TwinNeuralEnsemble[] = []
  ): BaseBot {
    if (kind === "cfr") return new CFRBot(this.cfrCheckpoint, rollouts, seed);
    if (kind === "tag") return new TAGBot(rollouts, seed);
    if (kind === "lag") return new LAGBot(rollouts, seed);
    if (kind === "aggro") return new AggroLeagueBot(seed);
    if (kind === "trapper") return new RiverTrapBluffBot(seed);
    if (kind === "redline") return new RedLineManiacBot(seed);
    if (kind === "stealth") return new StealthCheckRaiseBot(seed);
    if (kind === "r1") return new DisciplinedTrapStabBot(seed);
    if (kind === "station") return new EquityStationTrapBot(seed);
    if (kind === "pushfold") return new PushFoldShoverBot(0.55, 0.57, true);
    if (kind === "pushfold_tight") return new PushFoldShoverBot(0.65, 0.67, true);
    if (kind === "pushfold_loose") return new PushFoldShoverBot(0.49, 0.51, true);
    if (kind === "postshove") return new PostflopOverbetShoverBot(seed);
    if (kind === "statpoison") return new StatPoisonOversizeBot(4.5, 0.30, 0.74, 0.74, seed);
    if (kind === "statpoison_min") return new StatPoisonOversizeBot(2.2, 0.32, 0.76, 0.74, seed);
    if (kind === "oversize6x") return new StatPoisonOversizeBot(6.0, 0.30, 0.99, 0.99, seed);
    if (kind === "oversize_tight") return new StatPoisonOversizeBot(6.0, 0.62, 0.78, 0.78, seed);
    if (kind === "polar_press") return new PolarizedPressureBot(seed);
    if (kind === "fourbet_trap") return new StandaloneFourBetFlopSpamBot(seed);
    if (kind === "small4b_bait") return new StandaloneSmall4BetBaitBot(0.0, 0.58, 2.2, seed);
    if (kind === "iso_limp10") return new StandaloneIsoLimpOversizeBot([8, 10, 12], 0.0, seed);
    if (kind === "self_iso_limp" && pastPortfolio) {
      return new SelfIsoLimpOversizeBot(pastPortfolio, [6, 8, 10, 12, 14, 100], 0.0, 0.62, rollouts, seed, 6);
    }
    if (kind === "self_iso_limp_tight" && pastPortfolio) {
      return new SelfIsoLimpOversizeBot(pastPortfolio, [8, 10, 12], 0.62, 0.62, rollouts, seed, 6);
    }
    if (kind === "self_small4b_bait" && pastPortfolio) {
      return new Small4BetBaitBot(pastPortfolio, 0.0, 0.58, 2.2, false, rollouts, seed, 6);
    }
    if (kind === "self_small4b_iso" && pastPortfolio) {
      return new Small4BetBaitBot(pastPortfolio, 0.0, 0.58, 2.2, true, rollouts, seed, 6);
    }
    if (kind === "self_4b_bluff" && pastPortfolio) {
      return new FourBetBluffManiacBot(pastPortfolio, rollouts, seed, 6);
    }
    if (kind === "self_4btrap" && pastPortfolio) {
      return new SelfFourBetTrapBot(pastPortfolio, false, rollouts, seed, 6);
    }
    if (kind === "self_4btrap_flop" && pastPortfolio) {
      return new SelfFourBetTrapBot(pastPortfolio, true, rollouts, seed, 6);
    }
    if (kind === "self_combo45" && pastPortfolio) {
      return new SelfPreOverrideBot(pastPortfolio, 0.30, [4.5, 5.5, 6.5], 0.74, 0.74, rollouts, seed, 6);
    }
    if (kind === "self_steal6x" && pastPortfolio) {
      return new SelfPreOverrideBot(pastPortfolio, 0.30, [6.0, 7.0, 8.0, 9.5, 11.5], 0.99, 0.99, rollouts, seed, 6);
    }
    if (kind === "self_steal3x" && pastPortfolio) {
      return new SelfPreOverrideBot(pastPortfolio, 0.30, [3.0, 3.8, 7.0, 13.0], 0.99, 0.99, rollouts, seed, 6);
    }
    if (kind === "oracle" && oraclePool.length > 0) {
      const picked = oraclePool[Math.abs(seed) % oraclePool.length];
      return new NeuralBot(picked, rollouts, seed, 0.025, 0.42, 0, true);
    }
    if (kind === "self" && pastPortfolio) {
      return new NeuralBot(pastPortfolio, rollouts, seed, 0.025, 0.48, 6);
    }
    return new CFRBot(this.cfrCheckpoint, rollouts, seed);
  }

  public trainBestResponseOracle(
    frozenTarget: TwinNeuralEnsemble | NeuralPolicyPortfolio,
    handsPerStage: number,
    epochs: number,
    seedOffset: number,
    stages = 2,
    tableSize = 2
  ): TwinNeuralEnsemble {
    let oracle: TwinNeuralEnsemble | null = null;
    let replay: QSample[] = [];
    const bigBlind = 20;
    const smallBlind = 10;
    const startStack = 2000;
    const isSixMax = tableSize === 6;

    for (let st = 0; st < stages; st++) {
      const fresh: QSample[] = [];
      const maxSeats = isSixMax ? 6 : 2;
      const table = new PokerTable({
        maxSeats,
        smallBlind,
        bigBlind,
        startingStack: startStack,
        rng: this.rng
      });
      const tracker = new OpponentTracker();
      table.seatPlayer("oracle_hero", "oracle_hero", { stack: startStack, isBot: true, botType: "oracle" });
      table.seatPlayer("frozen_nn", "frozen_nn", { stack: startStack, isBot: true, botType: "neural" });

      const targetBot = new NeuralBot(
        frozenTarget,
        14,
        seedOffset + st * 97 + 11,
        0.025,
        0.48,
        6,
        false,
        true,
        0.0,
        { disableHuPolicy: isSixMax }
      );
      const targetFast = new NeuralBot(
        frozenTarget,
        10,
        seedOffset + st * 97 + 23,
        0.025,
        0.48,
        4,
        false,
        true,
        0.0,
        { disableHuPolicy: isSixMax }
      );

      const oppBots: Array<BaseBot | null> = [null, targetBot];
      const fastOppBots: Array<BaseBot | null> = [null, targetFast];
      if (isSixMax) {
        const extraKeys = ["cfr", "tag", "lag", "polar_press"];
        extraKeys.forEach((k, idx) => {
          const seatNum = idx + 2;
          table.seatPlayer(`${k}_${seatNum}`, `${k}_${seatNum}`, {
            stack: startStack,
            isBot: true,
            botType: k
          });
          oppBots.push(this.buildOppBot(k, seedOffset + st * 97 + 50 + idx * 17, 14, null));
          fastOppBots.push(this.buildOppBot(k, seedOffset + st * 97 + 80 + idx * 17, 10, null));
        });
      }

      const exploreA: BaseBot =
        oracle === null
          ? new CFRBot(this.cfrCheckpoint, 12, seedOffset + 37)
          : new NeuralBot(oracle, 12, seedOffset + st * 97 + 37, 0.08, 0.35, 0, true);
      const exploreB: BaseBot =
        oracle === null
          ? new TAGBot(12, seedOffset + 41)
          : new NeuralBot(oracle, 12, seedOffset + st * 97 + 41, 0.05, 0.4, 0, true);
      const contHero: BaseBot =
        oracle === null
          ? new CFRBot(this.cfrCheckpoint, 10, seedOffset + 49)
          : new NeuralBot(oracle, 10, seedOffset + st * 97 + 49, 0.02, 0.4, 0, true);

      for (let h = 0; h < handsPerStage; h++) {
        for (const s of table.seats) {
          if (s) s.stack = startStack;
        }
        table.startHand();
        tracker.onHandStart(table);
        let guard = 0;
        const heroExplorer = (h & 1) === 0 ? exploreA : exploreB;
        while (table.street !== Street.SHOWDOWN && table.street !== Street.WAITING && guard < 70) {
          const seatIdx = table.actionSeat;
          if (seatIdx < 0) break;
          const seat = table.seats[seatIdx];
          if (!seat) break;
          const stBefore = table.street;
          const ctx = tracker.captureContext(table, seatIdx);

          if (seatIdx === 0 && this.rng.next() < (stBefore === Street.PREFLOP ? 0.72 : 0.94)) {
            const legal = table.getLegalActions(0);
            const legIdx = legalNeuralActions(legal, table, 0, true);
            const x = extractNeuralFeatures(table, 0, 12, this.rng, tracker);
            const potScale = Math.max(bigBlind * 3, table.pot + legal.callAmount);
            const legalMask = new Uint8Array(NEURAL_ACTION_COUNT);
            const targets = new Float64Array(NEURAL_ACTION_COUNT);
            for (const a of legIdx) {
              legalMask[a] = 1;
              targets[a] =
                a === 0
                  ? 0.0
                  : this.rolloutFromBranch(table, 0, a, contHero, fastOppBots, tracker) / potScale;
            }
            fresh.push({ x, legalMask, targets, weight: stBefore === Street.PREFLOP ? 1.15 : 1.25 });
          }

          let act: string;
          let amt: number;
          if (seatIdx === 0 && this.rng.next() < 0.16) {
            const legal = table.getLegalActions(0);
            const legIdx = legalNeuralActions(legal, table, 0, true);
            const pick = legIdx[this.rng.nextInt(0, legIdx.length - 1)];
            [act, amt] = neuralActionToConcrete(pick, table, legal);
          } else {
            [act, amt] = (seatIdx === 0 ? heroExplorer : oppBots[seatIdx]!).act(table, seatIdx, tracker);
          }

          try {
            table.applyAction(seatIdx, act, amt);
            tracker.recordAction(seat.playerId, stBefore, act, ctx);
          } catch {
            const legal = table.getLegalActions(seatIdx);
            const fb = legal.canCheck ? "check" : "fold";
            table.applyAction(seatIdx, fb, 0);
            tracker.recordAction(seat.playerId, stBefore, fb, ctx);
          }
          guard += 1;
        }
      }

      if (st === 0) {
        replay = fresh;
      } else {
        const keep = Math.min(replay.length, Math.floor(fresh.length * 0.45));
        replay = [...replay.slice(replay.length - keep), ...fresh];
      }

      const sA: QSample[] = [];
      const sB: QSample[] = [];
      for (let i = 0; i < replay.length; i++) {
        if ((i & 1) === 0) sA.push(replay[i]);
        else sB.push(replay[i]);
      }
      const netA = new NeuralQNetwork(FEATURE_DIM, 64, 36, NEURAL_ACTION_COUNT, seedOffset + st * 50 + 101);
      const netB = new NeuralQNetwork(FEATURE_DIM, 64, 36, NEURAL_ACTION_COUNT, seedOffset + st * 50 + 202);
      this.fitSingleNet(netA, sA, epochs, 160, 0.003);
      this.fitSingleNet(netB, sB, epochs, 160, 0.003);
      oracle = new TwinNeuralEnsemble(netA, netB);
    }

    return oracle!;
  }

  public rolloutFromBranch(
    baseTable: PokerTable,
    heroSeatIdx: number,
    actionIdx: number,
    heroContBot: BaseBot,
    oppBots: Array<BaseBot | null>,
    tracker: OpponentTracker
  ): number {
    const sim = baseTable.clone();
    const heroBefore = sim.seats[heroSeatIdx]!.stack;
    const legal = sim.getLegalActions(heroSeatIdx);
    const [firstAct, firstAmt] = neuralActionToConcrete(actionIdx, sim, legal);

    try {
      sim.applyAction(heroSeatIdx, firstAct, firstAmt);
    } catch {
      return 0;
    }

    let guard = 0;
    while (sim.street !== Street.SHOWDOWN && sim.street !== Street.WAITING && guard < 55) {
      const sIdx = sim.actionSeat;
      if (sIdx < 0) break;
      const bot = sIdx === heroSeatIdx ? heroContBot : oppBots[sIdx]!;
      const [act, amt] = bot.act(sim, sIdx, tracker);
      try {
        sim.applyAction(sIdx, act, amt);
      } catch {
        const leg = sim.getLegalActions(sIdx);
        sim.applyAction(sIdx, leg.canCheck ? "check" : "fold", 0);
      }
      guard += 1;
    }

    return sim.seats[heroSeatIdx]!.stack - heroBefore;
  }

  private collectGenerationData(
    generation: number,
    handsTotal: number,
    currentPortfolio: NeuralPolicyPortfolio | null,
    oraclePool: TwinNeuralEnsemble[],
    rollouts = 16
  ): QSample[] {
    const samples: QSample[] = [];
    const bigBlind = 20;
    const smallBlind = 10;
    const startStack = 2000;

    const lineups: string[][] = [
      ["hero", "cfr", "tag", "lag"],
      ["hero", "cfr", "tag", "lag"],
      ["hero", "cfr", "cfr", "tag", "tag", "lag"],
      ["hero", "cfr", "cfr", "tag", "tag", "lag"],
      ["hero", "tag", "tag", "cfr", "cfr", "lag"],
      ["hero", "self", "cfr", "tag", "lag", "trapper"],
      ["hero", "cfr", "tag", "redline"],
      ["hero", currentPortfolio ? "self" : "cfr"],
      ["hero", "tag"],
      ["hero", "tag"],
      ["hero", "lag"],
      ["hero", "lag"],
      ["hero", "cfr"],
      ["hero", "cfr"],
      ["hero", "r1"],
      ["hero", "stealth"],
      ["hero", "station"],
      ["hero", "pushfold"],
      ["hero", "pushfold_tight"],
      ["hero", "postshove"],
      ["hero", "statpoison"],
      ["hero", "oversize6x"],
      ["hero", "oversize_tight"],
      ["hero", "polar_press"],
      ["hero", "fourbet_trap"],
      ["hero", "small4b_bait"],
      ["hero", "iso_limp10"],
      ["hero", currentPortfolio ? "self_iso_limp" : "iso_limp10"],
      ["hero", currentPortfolio ? "self_iso_limp_tight" : "iso_limp10"],
      ["hero", currentPortfolio ? "self_small4b_bait" : "small4b_bait"],
      ["hero", currentPortfolio ? "self_small4b_iso" : "small4b_bait"],
      ["hero", currentPortfolio ? "self_4b_bluff" : "fourbet_trap"],
      ["hero", currentPortfolio ? "self_4btrap" : "fourbet_trap"],
      ["hero", currentPortfolio ? "self_4btrap_flop" : "fourbet_trap"],
      ["hero", currentPortfolio ? "self_combo45" : "statpoison"],
      ["hero", currentPortfolio ? "self_steal6x" : "oversize6x"],
      ["hero", currentPortfolio ? "self_steal3x" : "polar_press"],
      ["hero", oraclePool.length > 0 ? "oracle" : "statpoison"],
      ["hero", oraclePool.length > 0 ? "oracle" : "station"]
    ];
    const handsPerLineup = Math.max(80, Math.floor(handsTotal / lineups.length));

    for (let lIdx = 0; lIdx < lineups.length; lIdx++) {
      const lineup = lineups[lIdx];
      const table = new PokerTable({
        maxSeats: lineup.length,
        smallBlind,
        bigBlind,
        startingStack: startStack,
        rng: this.rng
      });
      const tracker = new OpponentTracker();
      const useBalancedExplore = generation === 1 || (lIdx % 3 === 0);
      const heroBehavior: BaseBot =
        useBalancedExplore || !currentPortfolio
          ? new CFRBot(this.cfrCheckpoint, rollouts, this.rng.nextInt(1, 1_000_000))
          : new NeuralBot(currentPortfolio, rollouts, this.rng.nextInt(1, 1_000_000), 0.045, 0.48, 4);

      const heroCont: BaseBot =
        generation === 1 || !currentPortfolio
          ? new CFRBot(this.cfrCheckpoint, 12, this.rng.nextInt(1, 1_000_000))
          : new NeuralBot(currentPortfolio, 12, this.rng.nextInt(1, 1_000_000), 0.02, 0.48, 4);

      const bots: BaseBot[] = lineup.map((k, i) =>
        k === "hero"
          ? heroBehavior
          : this.buildOppBot(k, this.rng.nextInt(1, 1_000_000) + i * 29, rollouts, currentPortfolio, oraclePool)
      );

      const fastOppBots: Array<BaseBot | null> = lineup.map((k, i) =>
        k === "hero"
          ? null
          : this.buildOppBot(k, this.rng.nextInt(1, 1_000_000) + i * 53, 12, currentPortfolio, oraclePool)
      );

      lineup.forEach((k, i) => {
        table.seatPlayer(`${k}_${lIdx}_${i}`, `${k}_${i}`, {
          stack: startStack,
          isBot: true,
          botType: k
        });
      });

      for (let h = 0; h < handsPerLineup; h++) {
        for (const s of table.seats) {
          if (s && (s.stack < bigBlind * 25 || s.stack > startStack * 2.4)) {
            s.stack = startStack;
          }
        }
        table.startHand();
        tracker.onHandStart(table);

        let guard = 0;
        while (
          table.street !== Street.SHOWDOWN &&
          table.street !== Street.WAITING &&
          guard < 75
        ) {
          const seatIdx = table.actionSeat;
          if (seatIdx < 0) break;
          const seat = table.seats[seatIdx];
          if (!seat) break;
          const streetBefore = table.street;
          const ctx = tracker.captureContext(table, seatIdx);

          if (seatIdx === 0) {
            const sampleProb = table.street === Street.PREFLOP ? 0.7 : 0.95;
            if (this.rng.next() < sampleProb) {
              const legal = table.getLegalActions(0);
              const legalIndices = legalNeuralActions(legal, table, 0);
              const x = extractNeuralFeatures(table, 0, rollouts, this.rng, tracker);
              const potScale = Math.max(bigBlind * 3, table.pot + legal.callAmount);
              const legalMask = new Uint8Array(NEURAL_ACTION_COUNT);
              const targets = new Float64Array(NEURAL_ACTION_COUNT);

              for (const a of legalIndices) {
                legalMask[a] = 1;
                if (a === 0) {
                  targets[0] = 0.0;
                  continue;
                }
                const deltaChips = this.rolloutFromBranch(
                  table,
                  0,
                  a,
                  heroCont,
                  fastOppBots,
                  tracker
                );
                targets[a] = deltaChips / potScale;
              }

              const isAdversarial = lineup.includes("redline") || lineup.includes("oracle");
              const baseWeight = table.street === Street.PREFLOP ? 1.05 : 1.25;
              const weight = isAdversarial ? baseWeight * 0.78 : baseWeight;
              samples.push({ x, legalMask, targets, weight });
            }
          }

          let act: string;
          let amt: number;
          if (seatIdx === 0 && this.rng.next() < 0.08) {
            const legal = table.getLegalActions(0);
            const legIdx = legalNeuralActions(legal, table, 0);
            const pick = legIdx[this.rng.nextInt(0, legIdx.length - 1)];
            [act, amt] = neuralActionToConcrete(pick, table, legal);
          } else {
            [act, amt] = bots[seatIdx].act(table, seatIdx, tracker);
          }

          try {
            table.applyAction(seatIdx, act, amt);
            tracker.recordAction(seat.playerId, streetBefore, act, ctx);
          } catch {
            const legal = table.getLegalActions(seatIdx);
            const fb = legal.canCheck ? "check" : "fold";
            table.applyAction(seatIdx, fb, 0);
            tracker.recordAction(seat.playerId, streetBefore, fb, ctx);
          }
          guard += 1;
        }
      }
    }

    return samples;
  }

  private fitSingleNet(
    net: NeuralQNetwork,
    samples: QSample[],
    epochs: number,
    batchSize: number,
    lrStart: number
  ): number {
    const n = samples.length;
    if (n === 0) return 0;

    const opt = new AdamQOptimizer(net);
    const { inDim, h1Dim, h2Dim, actDim } = net;
    const gw1 = new Float64Array(inDim * h1Dim);
    const gb1 = new Float64Array(h1Dim);
    const gw2 = new Float64Array(h1Dim * h2Dim);
    const gb2 = new Float64Array(h2Dim);
    const gwQ = new Float64Array(h2Dim * actDim);
    const gbQ = new Float64Array(actDim);
    const dQ = new Float64Array(actDim);
    const dh2 = new Float64Array(h2Dim);
    const dh1 = new Float64Array(h1Dim);

    const order = new Int32Array(n);
    for (let i = 0; i < n; i++) order[i] = i;

    let lastLoss = 0;

    for (let ep = 0; ep < epochs; ep++) {
      const progress = ep / Math.max(1, epochs - 1);
      const lr = 0.00015 + 0.5 * (lrStart - 0.00015) * (1 + Math.cos(Math.PI * progress));

      for (let i = n - 1; i > 0; i--) {
        const j = this.rng.nextInt(0, i);
        const tmp = order[i];
        order[i] = order[j];
        order[j] = tmp;
      }

      let epLoss = 0;
      let epCount = 0;

      for (let start = 0; start < n; start += batchSize) {
        const end = Math.min(n, start + batchSize);
        const bs = end - start;
        const invBs = 1.0 / bs;

        gw1.fill(0);
        gb1.fill(0);
        gw2.fill(0);
        gb2.fill(0);
        gwQ.fill(0);
        gbQ.fill(0);

        for (let idx = start; idx < end; idx++) {
          const sample = samples[order[idx]];
          const cache = net.forward(sample.x);
          dQ.fill(0);

          let activeActions = 0;
          for (let a = 1; a < actDim; a++) {
            if (sample.legalMask[a] === 1) activeActions += 1;
          }
          if (activeActions === 0) continue;

          const aScale = (sample.weight * invBs) / activeActions;
          const huberDelta = 4.0;
          for (let a = 1; a < actDim; a++) {
            if (sample.legalMask[a] === 0) continue;
            const diff = cache.qValues[a] - sample.targets[a];
            const absDiff = Math.abs(diff);
            const huberLoss =
              absDiff <= huberDelta
                ? 0.5 * diff * diff
                : huberDelta * (absDiff - 0.5 * huberDelta);
            const grad =
              absDiff <= huberDelta ? diff : diff > 0 ? huberDelta : -huberDelta;
            epLoss += huberLoss;
            epCount += 1;
            dQ[a] = grad * aScale;
          }

          dh2.fill(0);
          for (let a = 1; a < actDim; a++) {
            const dq = dQ[a];
            if (dq === 0) continue;
            gbQ[a] += dq;
            const offset = a * h2Dim;
            for (let k = 0; k < h2Dim; k++) {
              gwQ[offset + k] += dq * cache.h2[k];
              dh2[k] += dq * net.wQ[offset + k];
            }
          }

          dh1.fill(0);
          for (let k = 0; k < h2Dim; k++) {
            const d2 = dh2[k] * (1 - cache.h2[k] * cache.h2[k]);
            gb2[k] += d2;
            const offset = k * h1Dim;
            for (let j = 0; j < h1Dim; j++) {
              gw2[offset + j] += d2 * cache.h1[j];
              dh1[j] += d2 * net.w2[offset + j];
            }
          }

          for (let j = 0; j < h1Dim; j++) {
            const d1 = dh1[j] * (1 - cache.h1[j] * cache.h1[j]);
            gb1[j] += d1;
            const offset = j * inDim;
            for (let i = 0; i < inDim; i++) {
              gw1[offset + i] += d1 * sample.x[i];
            }
          }
        }

        opt.step([gw1, gb1, gw2, gb2, gwQ, gbQ], lr, 6e-4);
      }

      lastLoss = epLoss / Math.max(1, epCount);
    }

    return lastLoss;
  }

  public evaluateMatchup(
    heroSource: TwinNeuralEnsemble | NeuralPolicyPortfolio,
    lineup: string[],
    hands: number,
    seed: number,
    extraOpps?: Record<string, BaseBot>
  ): number {
    if (lineup.length < 2 || lineup.length > 6) {
      throw new Error(`Invalid lineup size ${lineup.length}: expected 2..6`);
    }
    const buildBot = (k: string, bSeed: number): BaseBot => {
      if (k === "neural") {
        return new NeuralBot(heroSource, 20, bSeed, 0.025, 0.48, 6, false, false, 0.0, {
          disableHuPolicy: true
        });
      }
      if (extraOpps && extraOpps[k]) return extraOpps[k];
      if (k === "cfr") return new CFRBot(this.cfrCheckpoint, 20, bSeed);
      if (k === "tag") return new TAGBot(20, bSeed);
      if (k === "aggro") return new AggroLeagueBot(bSeed);
      if (k === "trapper") return new RiverTrapBluffBot(bSeed);
      if (k === "redline") return new RedLineManiacBot(bSeed);
      if (k === "stealth") return new StealthCheckRaiseBot(bSeed);
      if (k === "r1") return new DisciplinedTrapStabBot(bSeed);
      if (k === "station") return new EquityStationTrapBot(bSeed);
      if (k === "pushfold") return new PushFoldShoverBot(0.55, 0.57, true);
      if (k === "pushfold_tight") return new PushFoldShoverBot(0.65, 0.67, true);
      if (k === "postshove") return new PostflopOverbetShoverBot(bSeed);
      if (k === "statpoison") return new StatPoisonOversizeBot(4.5, 0.3, 0.74, 0.74, bSeed);
      if (k === "statpoison_min") return new StatPoisonOversizeBot(2.2, 0.32, 0.76, 0.74, bSeed);
      if (k === "oversize6x") return new StatPoisonOversizeBot(6.0, 0.3, 0.99, 0.99, bSeed);
      if (k === "polar_press") return new PolarizedPressureBot(bSeed);
      if (k === "fourbet_trap") return new StandaloneFourBetFlopSpamBot(bSeed);
      if (k === "small4b_bait") return new StandaloneSmall4BetBaitBot(0.0, 0.58, 2.2, bSeed);
      if (k === "iso_limp10") return new StandaloneIsoLimpOversizeBot([8, 10, 12], 0.0, bSeed);
      return new LAGBot(20, bSeed);
    };

    const runSession = (
      sessionLineup: string[],
      heroSeat: number,
      deckSeed: number,
      botSeed: number,
      sessionHands: number
    ): number => {
      const table = new PokerTable({
        maxSeats: sessionLineup.length,
        smallBlind: 10,
        bigBlind: 20,
        startingStack: 2000,
        rng: new Rng(deckSeed)
      });
      const tracker = new OpponentTracker();
      const bots: BaseBot[] = sessionLineup.map((k, i) => buildBot(k, botSeed + i * 19));
      sessionLineup.forEach((k, i) => {
        table.seatPlayer(`${k}_${i}`, `${k}_${i}`, { stack: 2000, isBot: true, botType: k });
      });

      let netChips = 0;
      for (let h = 0; h < sessionHands; h++) {
        for (const seat of table.seats) {
          if (seat) seat.stack = 2000;
        }
        for (let seatIdx = 0; seatIdx < bots.length; seatIdx++) {
          bots[seatIdx].reseedForHand?.(mixSeed(deckSeed, h, seatIdx));
        }
        table.startHand();
        tracker.onHandStart(table);
        let guard = 0;
        while (table.street !== Street.SHOWDOWN && table.street !== Street.WAITING && guard < 80) {
          const seatIdx = table.actionSeat;
          if (seatIdx < 0) break;
          const seat = table.seats[seatIdx];
          if (!seat) break;
          const stBefore = table.street;
          const ctx = tracker.captureContext(table, seatIdx);
          const [act, amt] = bots[seatIdx].act(table, seatIdx, tracker);
          try {
            table.applyAction(seatIdx, act, amt);
            tracker.recordAction(seat.playerId, stBefore, act, ctx);
          } catch {
            const legal = table.getLegalActions(seatIdx);
            const fb = legal.canCheck ? "check" : "fold";
            table.applyAction(seatIdx, fb, 0);
            tracker.recordAction(seat.playerId, stBefore, fb, ctx);
          }
          guard += 1;
        }
        netChips += table.seats[heroSeat]!.stack - 2000;
      }
      return netChips;
    };

    if (lineup.length === 2) {
      const half = Math.max(100, Math.floor(hands / 2));
      const chipsA = runSession(lineup, 0, seed, seed + 101, half);
      const chipsB = runSession([lineup[1], lineup[0]], 1, seed, seed + 307, half);
      return ((chipsA + chipsB) / 20 / (half * 2)) * 100;
    }

    const perRotHands = Math.max(40, Math.floor(hands / lineup.length));
    let totalChips = 0;
    for (let rot = 0; rot < lineup.length; rot++) {
      const rotLineup = lineup.map((_, idx) => lineup[(idx - rot + lineup.length) % lineup.length]);
      totalChips += runSession(rotLineup, rot, seed, seed + 101 + rot * 313, perRotHands);
    }
    return (totalChips / 20 / (perRotHands * lineup.length)) * 100;
  }

  public evaluatePayoffRow(
    policy: TwinNeuralEnsemble | NeuralPolicyPortfolio,
    oraclePool: TwinNeuralEnsemble[],
    handsPerTable = 1400,
    seed = 42424,
    psroTarget: "6max" | "hu" = "6max"
  ): { labels: string[]; values: number[]; avg: number; worst: number } {
    const scenarios: Array<{ label: string; lineup: string[]; extra?: Record<string, BaseBot> }> =
      psroTarget === "6max"
        ? [
            { label: "6max_base", lineup: ["neural", "cfr", "cfr", "tag", "tag", "lag"] },
            { label: "6max_polar_aggro", lineup: ["neural", "cfr", "tag", "lag", "polar_press", "aggro"] },
            { label: "6max_tricky", lineup: ["neural", "tag", "lag", "redline", "stealth", "trapper"] },
            { label: "6max_loose", lineup: ["neural", "cfr", "tag", "station", "r1", "aggro"] },
            { label: "6max_4bet", lineup: ["neural", "cfr", "cfr", "polar_press", "fourbet_trap", "lag"] },
            { label: "6max_push", lineup: ["neural", "cfr", "tag", "pushfold", "station", "fourbet_trap"] },
            { label: "4max_base", lineup: ["neural", "cfr", "tag", "lag"] },
            { label: "4max_aggro", lineup: ["neural", "tag", "polar_press", "aggro"] },
            { label: "huCFR", lineup: ["neural", "cfr"] },
            { label: "huTAG", lineup: ["neural", "tag"] },
            { label: "huLAG", lineup: ["neural", "lag"] },
            { label: "huPolarPress", lineup: ["neural", "polar_press"] },
            { label: "hu4BetTrap", lineup: ["neural", "fourbet_trap"] },
            { label: "huRedLine", lineup: ["neural", "redline"] },
            { label: "huStation", lineup: ["neural", "station"] },
            { label: "huPushFold", lineup: ["neural", "pushfold"] },
            {
              label: "selfSteal3x",
              lineup: ["neural", "selfSteal3x"],
              extra: { selfSteal3x: new SelfPreOverrideBot(policy, 0.3, 3.0, 0.99, 0.99, 20, seed + 703, 6) }
            },
            {
              label: "selfIsoLimp10",
              lineup: ["neural", "selfIsoLimp10"],
              extra: {
                selfIsoLimp10: new SelfIsoLimpOversizeBot(
                  policy,
                  [8, 10, 12],
                  0.0,
                  0.62,
                  20,
                  seed + 710,
                  6
                )
              }
            }
          ]
        : [
      { label: "6max", lineup: ["neural", "cfr", "cfr", "tag", "tag", "lag"] },
      { label: "4max", lineup: ["neural", "cfr", "tag", "lag"] },
      { label: "huCFR", lineup: ["neural", "cfr"] },
      { label: "huTAG", lineup: ["neural", "tag"] },
      { label: "huLAG", lineup: ["neural", "lag"] },
      { label: "huR1", lineup: ["neural", "r1"] },
      { label: "huStealth", lineup: ["neural", "stealth"] },
      { label: "huStation", lineup: ["neural", "station"] },
      { label: "huPushFold", lineup: ["neural", "pushfold"] },
      { label: "huPushTight", lineup: ["neural", "pushfold_tight"] },
      { label: "huPostShove", lineup: ["neural", "postshove"] },
      { label: "huStatPoison", lineup: ["neural", "statpoison"] },
      { label: "huStatMin", lineup: ["neural", "statpoison_min"] },
      { label: "huOversize6x", lineup: ["neural", "oversize6x"] },
      { label: "huPolarPress", lineup: ["neural", "polar_press"] },
      { label: "hu4BetTrap", lineup: ["neural", "fourbet_trap"] },
      { label: "huSmall4BBait", lineup: ["neural", "small4b_bait"] },
      { label: "huIsoLimp10", lineup: ["neural", "iso_limp10"] },
      { label: "huRedLine", lineup: ["neural", "redline"] },
      {
        label: "selfIsoLimp10",
        lineup: ["neural", "selfIsoLimp10"],
        extra: {
          selfIsoLimp10: new SelfIsoLimpOversizeBot(
            policy,
            [8, 10, 12],
            0.0,
            0.62,
            20,
            seed + 710,
            6
          )
        }
      },
      {
        label: "selfIsoLimpTight",
        lineup: ["neural", "selfIsoLimpTight"],
        extra: {
          selfIsoLimpTight: new SelfIsoLimpOversizeBot(
            policy,
            [8, 10, 12],
            0.62,
            0.62,
            20,
            seed + 711,
            6
          )
        }
      },
      {
        label: "selfSmall4BBait",
        lineup: ["neural", "selfSmall4BBait"],
        extra: { selfSmall4BBait: new Small4BetBaitBot(policy, 0.0, 0.58, 2.2, false, 20, seed + 707, 6) }
      },
      {
        label: "selfSmall4BIso",
        lineup: ["neural", "selfSmall4BIso"],
        extra: { selfSmall4BIso: new Small4BetBaitBot(policy, 0.0, 0.58, 2.2, true, 20, seed + 708, 6) }
      },
      {
        label: "self4BetBluff",
        lineup: ["neural", "self4BetBluff"],
        extra: { self4BetBluff: new FourBetBluffManiacBot(policy, 20, seed + 709, 6) }
      },
      {
        label: "self4BetTrap",
        lineup: ["neural", "self4BetTrap"],
        extra: { self4BetTrap: new SelfFourBetTrapBot(policy, false, 20, seed + 705, 6) }
      },
      {
        label: "self4BetFlop32",
        lineup: ["neural", "self4BetFlop32"],
        extra: { self4BetFlop32: new SelfFourBetTrapBot(policy, true, 20, seed + 706, 6) }
      },
      {
        label: "selfCombo45",
        lineup: ["neural", "selfCombo45"],
        extra: { selfCombo45: new SelfPreOverrideBot(policy, 0.3, 4.5, 0.74, 0.74, 20, seed + 701, 6) }
      },
      {
        label: "selfSteal6x",
        lineup: ["neural", "selfSteal6x"],
        extra: { selfSteal6x: new SelfPreOverrideBot(policy, 0.3, 6.0, 0.99, 0.99, 20, seed + 702, 6) }
      },
      {
        label: "selfSteal85x",
        lineup: ["neural", "selfSteal85x"],
        extra: { selfSteal85x: new SelfPreOverrideBot(policy, 0.3, [7.0, 8.0, 9.0, 10.0], 0.99, 0.99, 20, seed + 704, 6) }
      },
      {
        label: "selfSteal3x",
        lineup: ["neural", "selfSteal3x"],
        extra: { selfSteal3x: new SelfPreOverrideBot(policy, 0.3, 3.0, 0.99, 0.99, 20, seed + 703, 6) }
      }
    ];
    oraclePool.forEach((orc, idx) => {
      const key = `oracle_${idx}`;
      scenarios.push(
        psroTarget === "6max"
          ? {
              label: `6max_${key}`,
              lineup: ["neural", key, "cfr", "tag", "lag", "polar_press"],
              extra: { [key]: new NeuralBot(orc, 20, seed + 900 + idx * 41, 0.025, 0.42, 0, true) }
            }
          : {
              label: key,
              lineup: ["neural", key],
              extra: { [key]: new NeuralBot(orc, 20, seed + 900 + idx * 41, 0.025, 0.42, 0, true) }
            }
      );
    });

    const labels: string[] = [];
    const values: number[] = [];
    let sum = 0;
    let worst = Infinity;
    for (let i = 0; i < scenarios.length; i++) {
      const sc = scenarios[i];
      const bb = this.evaluateMatchup(policy, sc.lineup, handsPerTable, seed + i * 71, sc.extra);
      labels.push(sc.label);
      values.push(bb);
      sum += bb;
      if (bb < worst) worst = bb;
    }
    return { labels, values, avg: sum / Math.max(1, values.length), worst };
  }

  public buildMinimaxPortfolio(
    candidates: TwinNeuralEnsemble[],
    oraclePool: TwinNeuralEnsemble[],
    handsPerTable = 1400,
    seed = 42424,
    psroTarget: "6max" | "hu" = "6max"
  ): {
    portfolio: NeuralPolicyPortfolio;
    labels: string[];
    payoffMatrix: number[][];
    mixedValues: number[];
    worstValue: number;
    avgValue: number;
  } {
    if (candidates.length === 0) {
      throw new Error("buildMinimaxPortfolio requires at least 1 candidate");
    }

    let labels: string[] = [];
    const payoffMatrix: number[][] = [];
    for (let i = 0; i < candidates.length; i++) {
      const row = this.evaluatePayoffRow(candidates[i], oraclePool, handsPerTable, seed, psroTarget);
      labels = row.labels;
      payoffMatrix.push(row.values);
    }

    const cleanMatrix = payoffMatrix.map((row) => row.map((v) => (Number.isFinite(v) ? v : 0)));
    if (labels.length === 0) {
      return {
        portfolio: new NeuralPolicyPortfolio([candidates[0].clone()], [1]),
        labels: [],
        payoffMatrix: cleanMatrix,
        mixedValues: [],
        worstValue: 0,
        avgValue: 0
      };
    }

    const cappedMatrix = cleanMatrix.map((row) => row.map((v) => Math.min(v, 90)));
    const solved = solveMinimaxPortfolio(cappedMatrix, 3500);

    const keptPolicies: TwinNeuralEnsemble[] = [];
    const keptWeights: number[] = [];
    const evalWeights = new Array<number>(candidates.length).fill(0);
    const keptIndices: number[] = [];
    for (let i = 0; i < candidates.length; i++) {
      if (solved.weights[i] >= 0.025) {
        keptPolicies.push(candidates[i].clone());
        keptWeights.push(solved.weights[i]);
        keptIndices.push(i);
        evalWeights[i] = solved.weights[i];
      }
    }
    const rowScore = (i: number): [number, number] => {
      let rowMin = Infinity;
      let rowSum = 0;
      for (let j = 0; j < cleanMatrix[i].length; j++) {
        const v = cleanMatrix[i][j];
        if (v < rowMin) rowMin = v;
        rowSum += v;
      }
      return [rowMin, rowSum / Math.max(1, cleanMatrix[i].length)];
    };
    if (keptPolicies.length === 0) {
      let bestIdx = 0;
      let bestMin = -Infinity;
      let bestMean = -Infinity;
      for (let i = 0; i < cleanMatrix.length; i++) {
        const [rowMin, rowMean] = rowScore(i);
        if (rowMin > bestMin || (rowMin === bestMin && rowMean > bestMean)) {
          bestMin = rowMin;
          bestMean = rowMean;
          bestIdx = i;
        }
      }
      keptPolicies.push(candidates[bestIdx].clone());
      keptWeights.push(1);
      keptIndices.push(bestIdx);
      evalWeights[bestIdx] = 1;
    }
    if (keptPolicies.length === 1 && candidates.length >= 2) {
      const primaryIdx = keptIndices[0];
      let runnerIdx = primaryIdx === 0 ? 1 : 0;
      let bestW = -1;
      let bestMin = -Infinity;
      let bestMean = -Infinity;
      for (let i = 0; i < candidates.length; i++) {
        if (i === primaryIdx) continue;
        const w = solved.weights[i] ?? 0;
        const [rowMin, rowMean] = rowScore(i);
        if (
          w > bestW + 1e-9 ||
          (Math.abs(w - bestW) <= 1e-9 && (rowMin > bestMin || (rowMin === bestMin && rowMean > bestMean)))
        ) {
          bestW = w;
          bestMin = rowMin;
          bestMean = rowMean;
          runnerIdx = i;
        }
      }
      const floorWeight = Math.max(0.05, bestW);
      keptPolicies.push(candidates[runnerIdx].clone());
      keptWeights.push(floorWeight);
      evalWeights[runnerIdx] = floorWeight;
    }
    const wSum = keptWeights.reduce((a, b) => a + b, 0);
    const normWeights = keptWeights.map((w) => w / Math.max(1e-12, wSum));

    const mixedValues: number[] = [];
    let worstValue = Infinity;
    let sum = 0;
    const evalSum = evalWeights.reduce((a, b) => a + b, 0);
    for (let j = 0; j < labels.length; j++) {
      let val = 0;
      for (let i = 0; i < candidates.length; i++) {
        val += (evalWeights[i] / Math.max(1e-12, evalSum)) * cleanMatrix[i][j];
      }
      mixedValues.push(val);
      if (val < worstValue) worstValue = val;
      sum += val;
    }

    return {
      portfolio: new NeuralPolicyPortfolio(keptPolicies, normWeights),
      labels,
      payoffMatrix: cleanMatrix,
      mixedValues,
      worstValue,
      avgValue: sum / Math.max(1, mixedValues.length)
    };
  }

  public trainCounterPolicy(
    basePortfolio: NeuralPolicyPortfolio,
    adversaries: Array<{ name: string; botFactory: (seed: number, rollouts: number) => BaseBot }>,
    handsTotal: number,
    epochs: number,
    seedOffset: number,
    h1Dim = 96,
    h2Dim = 48
  ): TwinNeuralEnsemble {
    const samples: QSample[] = [];
    const bigBlind = 20;
    const smallBlind = 10;
    const startStack = 2000;

    type LineupSpec = {
      seats: Array<{ id: string; factory: (seed: number, rollouts: number) => BaseBot }>;
      weightMult: number;
    };

    const specs: LineupSpec[] = [
      {
        seats: [
          { id: "cfr", factory: (s, r) => new CFRBot(this.cfrCheckpoint, r, s) },
          { id: "tag", factory: (s, r) => new TAGBot(r, s) },
          { id: "lag", factory: (s, r) => new LAGBot(r, s) }
        ],
        weightMult: 1.0
      },
      {
        seats: [
          { id: "cfr1", factory: (s, r) => new CFRBot(this.cfrCheckpoint, r, s) },
          { id: "cfr2", factory: (s, r) => new CFRBot(this.cfrCheckpoint, r, s) },
          { id: "tag1", factory: (s, r) => new TAGBot(r, s) },
          { id: "tag2", factory: (s, r) => new TAGBot(r, s) },
          { id: "lag", factory: (s, r) => new LAGBot(r, s) }
        ],
        weightMult: 1.0
      },
      {
        seats: [{ id: "r1", factory: (s) => new DisciplinedTrapStabBot(s) }],
        weightMult: 1.05
      },
      {
        seats: [{ id: "stealth", factory: (s) => new StealthCheckRaiseBot(s) }],
        weightMult: 1.0
      }
    ];

    for (const adv of adversaries) {
      specs.push({ seats: [{ id: adv.name, factory: adv.botFactory }], weightMult: 1.15 });
      specs.push({ seats: [{ id: adv.name, factory: adv.botFactory }], weightMult: 1.15 });
    }

    const handsPerSpec = Math.max(120, Math.floor(handsTotal / specs.length));

    for (let sIdx = 0; sIdx < specs.length; sIdx++) {
      const spec = specs[sIdx];
      const table = new PokerTable({
        maxSeats: spec.seats.length + 1,
        smallBlind,
        bigBlind,
        startingStack: startStack,
        rng: this.rng
      });
      const tracker = new OpponentTracker();
      const useCfrExplore = sIdx % 2 === 0;
      const heroBehavior: BaseBot = useCfrExplore
        ? new CFRBot(this.cfrCheckpoint, 14, seedOffset + sIdx * 31)
        : new NeuralBot(basePortfolio, 14, seedOffset + sIdx * 31, 0.05, 0.45, 4, false, false);
      const heroCont: BaseBot = new NeuralBot(basePortfolio, 12, seedOffset + sIdx * 37, 0.02, 0.45, 4, false, false);

      const bots: BaseBot[] = [heroBehavior];
      const fastOpp: Array<BaseBot | null> = [null];
      table.seatPlayer("hero_0", "hero_0", { stack: startStack, isBot: true, botType: "neural" });
      spec.seats.forEach((opp, i) => {
        bots.push(opp.factory(seedOffset + sIdx * 101 + i * 29, 14));
        fastOpp.push(opp.factory(seedOffset + sIdx * 101 + i * 53, 12));
        table.seatPlayer(`${opp.id}_${i + 1}`, `${opp.id}_${i + 1}`, {
          stack: startStack,
          isBot: true,
          botType: opp.id
        });
      });

      for (let h = 0; h < handsPerSpec; h++) {
        for (const s of table.seats) {
          if (s && (s.stack < bigBlind * 25 || s.stack > startStack * 2.4)) {
            s.stack = startStack;
          }
        }
        table.startHand();
        tracker.onHandStart(table);
        let guard = 0;
        while (table.street !== Street.SHOWDOWN && table.street !== Street.WAITING && guard < 75) {
          const seatIdx = table.actionSeat;
          if (seatIdx < 0) break;
          const seat = table.seats[seatIdx];
          if (!seat) break;
          const stBefore = table.street;
          const ctx = tracker.captureContext(table, seatIdx);

          if (seatIdx === 0 && this.rng.next() < (stBefore === Street.PREFLOP ? 0.75 : 0.95)) {
            const legal = table.getLegalActions(0);
            const legIdx = legalNeuralActions(legal, table, 0);
            const x = extractNeuralFeatures(table, 0, 14, this.rng, tracker);
            const potScale = Math.max(bigBlind * 3, table.pot + legal.callAmount);
            const legalMask = new Uint8Array(NEURAL_ACTION_COUNT);
            const targets = new Float64Array(NEURAL_ACTION_COUNT);
            for (const a of legIdx) {
              legalMask[a] = 1;
              targets[a] =
                a === 0
                  ? 0.0
                  : this.rolloutFromBranch(table, 0, a, heroCont, fastOpp, tracker) / potScale;
            }
            const baseW = stBefore === Street.PREFLOP ? 1.1 : 1.25;
            samples.push({ x, legalMask, targets, weight: baseW * spec.weightMult });
          }

          let act: string;
          let amt: number;
          if (seatIdx === 0 && this.rng.next() < 0.09) {
            const legal = table.getLegalActions(0);
            const legIdx = legalNeuralActions(legal, table, 0);
            const pick = legIdx[this.rng.nextInt(0, legIdx.length - 1)];
            [act, amt] = neuralActionToConcrete(pick, table, legal);
          } else {
            [act, amt] = bots[seatIdx].act(table, seatIdx, tracker);
          }

          try {
            table.applyAction(seatIdx, act, amt);
            tracker.recordAction(seat.playerId, stBefore, act, { ...ctx, betAmount: amt });
          } catch {
            const legal = table.getLegalActions(seatIdx);
            const fb = legal.canCheck ? "check" : "fold";
            table.applyAction(seatIdx, fb, 0);
            tracker.recordAction(seat.playerId, stBefore, fb, { ...ctx, betAmount: 0 });
          }
          guard += 1;
        }
      }
    }

    const sA: QSample[] = [];
    const sB: QSample[] = [];
    for (let i = 0; i < samples.length; i++) {
      if ((i & 1) === 0) sA.push(samples[i]);
      else sB.push(samples[i]);
    }
    const netA = new NeuralQNetwork(FEATURE_DIM, h1Dim, h2Dim, NEURAL_ACTION_COUNT, seedOffset + 311);
    const netB = new NeuralQNetwork(FEATURE_DIM, h1Dim, h2Dim, NEURAL_ACTION_COUNT, seedOffset + 619);
    this.fitSingleNet(netA, sA, epochs, 160, 0.0024);
    this.fitSingleNet(netB, sB, epochs, 160, 0.0024);
    return new TwinNeuralEnsemble(netA, netB);
  }

  train(options: {
    generations?: number;
    handsPerGen?: number;
    epochsPerGen?: number;
    outPath?: string;
    verbose?: boolean;
  }): { bestVal: number; worstOpp: number; portfolioSize: number; totalStates: number } {
    const generations = options.generations ?? 5;
    const handsPerGen = options.handsPerGen ?? 12000;
    const epochsPerGen = options.epochsPerGen ?? 18;
    const outPath = options.outPath ?? "checkpoints/neural_policy.json";
    const verbose = options.verbose ?? true;

    let replay: QSample[] = [];
    const candidates: TwinNeuralEnsemble[] = [];
    const oraclePool: TwinNeuralEnsemble[] = [];
    let currentPortfolio: NeuralPolicyPortfolio | null = null;
    let totalStates = 0;

    for (let gen = 1; gen <= generations; gen++) {
      const t0 = performance.now();
      if (gen >= 2 && currentPortfolio) {
        const oracle = this.trainBestResponseOracle(
          currentPortfolio,
          Math.max(1200, Math.floor(handsPerGen * 0.12)),
          14,
          4000 + gen * 197,
          2
        );
        oraclePool.push(oracle);
        if (oraclePool.length > 4) oraclePool.shift();
      }

      const fresh = this.collectGenerationData(gen, handsPerGen, currentPortfolio, oraclePool, 14);
      totalStates += fresh.length;

      if (gen === 1) {
        replay = fresh;
      } else {
        const keepOld = Math.min(replay.length, Math.floor(fresh.length * 0.35));
        replay = [...replay.slice(replay.length - keepOld), ...fresh];
      }

      const splitA: QSample[] = [];
      const splitB: QSample[] = [];
      for (let i = 0; i < replay.length; i++) {
        if ((i & 1) === 0) splitA.push(replay[i]);
        else splitB.push(replay[i]);
      }

      const freshNetA = new NeuralQNetwork(FEATURE_DIM, 96, 48, NEURAL_ACTION_COUNT, 100 + gen * 31);
      const freshNetB = new NeuralQNetwork(FEATURE_DIM, 96, 48, NEURAL_ACTION_COUNT, 700 + gen * 37);
      const lossA = this.fitSingleNet(freshNetA, splitA, epochsPerGen, 160, 0.0024);
      const lossB = this.fitSingleNet(freshNetB, splitB, epochsPerGen, 160, 0.0024);

      this.ensemble = new TwinNeuralEnsemble(freshNetA, freshNetB);
      candidates.push(this.ensemble.clone());

      const quickMeta = this.buildMinimaxPortfolio(candidates, oraclePool, 1100, 42424 + gen * 13);
      currentPortfolio = quickMeta.portfolio;
      const dt = ((performance.now() - t0) / 1000).toFixed(1);

      if (verbose) {
        const wStr = currentPortfolio.metaWeights.map((w) => w.toFixed(2)).join(",");
        console.log(
          `PSRO Gen ${gen}/${generations} (${dt}s) | states=${fresh.length} (oracles=${oraclePool.length}) | mse=${(0.5 * (lossA + lossB)).toFixed(3)} | mixAvg=${quickMeta.avgValue.toFixed(1)} | worstOpp=${quickMeta.worstValue.toFixed(1)} | w=[${wStr}]`
        );
      }
    }

    const finalOracle = this.trainBestResponseOracle(
      currentPortfolio!,
      Math.max(1400, Math.floor(handsPerGen * 0.14)),
      14,
      9100,
      2
    );
    oraclePool.push(finalOracle);

    const finalSolved = this.buildMinimaxPortfolio(candidates, oraclePool, 1800, 51515);
    const portfolio = finalSolved.portfolio;

    if (verbose) {
      const breakdown = finalSolved.labels
        .map((l, i) => `${l}=${finalSolved.mixedValues[i].toFixed(1)}`)
        .join(" | ");
      console.log(`Final Minimax Portfolio (K=${portfolio.policies.length}): ${breakdown}`);
      console.log(
        `Meta weights: [${portfolio.metaWeights.map((w) => w.toFixed(3)).join(", ")}] | avg=${finalSolved.avgValue.toFixed(1)} | worst=${finalSolved.worstValue.toFixed(1)}`
      );
    }

    const dir = path.dirname(outPath);
    if (dir && !fs.existsSync(dir)) {
      fs.mkdirSync(dir, { recursive: true });
    }
    const payload = portfolio.toWeights({
      algorithm: "PSRO-Minimax-TwinQ-Portfolio",
      generations,
      trainingStates: totalStates,
      valBbPer100: Math.round(finalSolved.avgValue * 100) / 100,
      worstOppBbPer100: Math.round(finalSolved.worstValue * 100) / 100,
      portfolioSize: portfolio.policies.length
    });
    fs.writeFileSync(outPath, JSON.stringify(payload));
    clearNeuralPolicyCache();
    return {
      bestVal: finalSolved.avgValue,
      worstOpp: finalSolved.worstValue,
      portfolioSize: portfolio.policies.length,
      totalStates
    };
  }
}

if (process.argv[1] && process.argv[1].endsWith("neuralTrainer.ts")) {
  const args = process.argv.slice(2);
  let generations = 5;
  let handsPerGen = 12000;
  let epochsPerGen = 18;
  let outPath = "checkpoints/neural_policy.json";
  let seed = 2026;

  for (let i = 0; i < args.length; i++) {
    if (args[i] === "--generations" && args[i + 1]) generations = Number(args[++i]);
    else if (args[i] === "--hands" && args[i + 1]) handsPerGen = Number(args[++i]);
    else if (args[i] === "--epochs" && args[i + 1]) epochsPerGen = Number(args[++i]);
    else if (args[i] === "--out" && args[i + 1]) outPath = args[++i];
    else if (args[i] === "--seed" && args[i + 1]) seed = Number(args[++i]);
  }

  const t0 = performance.now();
  const trainer = new TwinNeuralFQITrainer("checkpoints/cfr_policy.json", seed);
  const res = trainer.train({ generations, handsPerGen, epochsPerGen, outPath, verbose: true });
  const elapsed = ((performance.now() - t0) / 1000).toFixed(1);
  console.log(
    `Saved PSRO-Minimax-TwinQ Portfolio (K=${res.portfolioSize}) to ${outPath} in ${elapsed}s (avg=${res.bestVal.toFixed(2)}, worstOpp=${res.worstOpp.toFixed(2)} bb/100, states=${res.totalStates})`
  );
}
