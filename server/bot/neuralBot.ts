import fs from "node:fs";
import path from "node:path";
import { cardRank, cardSuit } from "../engine/cards";
import { LegalActions, PokerTable, Street } from "../engine/game";
import { Rng } from "../engine/rng";
import {
  analyzeDrawAndTexture,
  estimateEquity,
  estimateRangeContext,
  evaluateHeroHandState,
  positionBucket,
  preflopStrength
} from "./abstraction";
import { BaseBot } from "./interface";
import { OpponentTracker } from "./opponentModel";
import { loadPreflopTableCached } from "./preflopTable";
import { solveHeadsUpSubgame } from "./subgameSolver";

export const FEATURE_DIM = 64;
export const NEURAL_ACTION_COUNT = 6;

export interface SingleNetWeights {
  w1: number[];
  b1: number[];
  w2: number[];
  b2: number[];
  wQ: number[];
  bQ: number[];
}

export interface TwinNeuralWeights {
  version: number;
  inDim: number;
  h1Dim: number;
  h2Dim: number;
  actDim: number;
  netA: SingleNetWeights;
  netB: SingleNetWeights;
  meta?: {
    algorithm?: string;
    generations?: number;
    trainingStates?: number;
    valBbPer100?: number;
  };
}

export interface NeuralPortfolioWeights {
  version: 4;
  inDim: number;
  actDim: number;
  metaWeights: number[];
  policies: TwinNeuralWeights[];
  meta?: {
    algorithm?: string;
    generations?: number;
    trainingStates?: number;
    valBbPer100?: number;
    worstOppBbPer100?: number;
    portfolioSize?: number;
  };
}

export interface QForwardCache {
  x: Float64Array;
  h1: Float64Array;
  h2: Float64Array;
  qValues: Float64Array;
}

export function legalNeuralActions(
  legal: LegalActions,
  table: PokerTable,
  seatIdx: number,
  allowDeepShove = false
): number[] {
  const actions: number[] = [];
  if (legal.canFold && !legal.canCheck) {
    actions.push(0);
  }
  if (legal.canCheck || legal.callAmount > 0) {
    actions.push(1);
  }
  if (legal.canRaise) {
    actions.push(2, 3, 4);
    const seat = table.seats[seatIdx];
    let allowAllIn = true;
    if (seat && !allowDeepShove) {
      const spr = seat.stack / Math.max(1, table.pot);
      const shortStack = legal.minRaiseTo >= legal.maxRaiseTo * 0.72;
      const deepPreflop =
        table.street === Street.PREFLOP && table.raisesThisStreet < 3 && spr > 4.2;
      const deepPostflop =
        table.street !== Street.PREFLOP && spr > 4.0 && table.raisesThisStreet < 2;
      allowAllIn = shortStack || (!deepPreflop && !deepPostflop);
    }
    if (allowAllIn) {
      actions.push(5);
    }
  }
  if (actions.length === 0) {
    actions.push(1);
  }
  return actions;
}

export function neuralActionToConcrete(
  actionIdx: number,
  table: PokerTable,
  legal: LegalActions
): [string, number] {
  if (actionIdx === 0) {
    return legal.canCheck ? ["check", 0] : ["fold", 0];
  }
  if (actionIdx === 1) {
    return legal.canCheck ? ["check", 0] : ["call", 0];
  }
  if (!legal.canRaise) {
    return legal.canCheck ? ["check", 0] : ["call", 0];
  }

  const potAfterCall = table.pot + legal.callAmount;
  let desired: number;

  if (actionIdx === 2) {
    if (table.street === Street.PREFLOP && table.raisesThisStreet === 0) {
      desired = Math.trunc(table.bigBlind * 2.2);
    } else if (table.street === Street.PREFLOP) {
      desired = Math.trunc(table.currentBet * 2.5);
    } else {
      desired = table.currentBet + Math.max(table.bigBlind, Math.trunc(potAfterCall * 0.35));
    }
  } else if (actionIdx === 3) {
    if (table.street === Street.PREFLOP && table.raisesThisStreet === 0) {
      desired = Math.trunc(table.bigBlind * 2.8);
    } else if (table.street === Street.PREFLOP) {
      desired = Math.trunc(table.currentBet * 3.1);
    } else {
      desired = table.currentBet + Math.max(table.bigBlind, Math.trunc(potAfterCall * 0.68));
    }
  } else if (actionIdx === 4) {
    if (table.street === Street.PREFLOP && table.raisesThisStreet === 0) {
      desired = Math.trunc(table.bigBlind * 3.6);
    } else if (table.street === Street.PREFLOP) {
      desired = Math.trunc(table.currentBet * 3.9);
    } else {
      desired = table.currentBet + Math.max(table.bigBlind, Math.trunc(potAfterCall * 1.15));
    }
  } else {
    desired = legal.maxRaiseTo;
  }

  const clamped = Math.max(legal.minRaiseTo, Math.min(legal.maxRaiseTo, desired));
  return ["raise", clamped];
}

export function extractNeuralFeatures(
  table: PokerTable,
  seatIdx: number,
  rollouts: number,
  rng: Rng,
  tracker?: OpponentTracker
): Float64Array {
  const x = new Float64Array(FEATURE_DIM);
  const seat = table.seats[seatIdx];
  if (!seat || seat.holeCards.length < 2) {
    return x;
  }

  const legal = table.getLegalActions(seatIdx);
  const aggressor = tracker?.getAggressorProfile(table, seatIdx) ?? null;
  const rangeCtx = estimateRangeContext(table, seatIdx, aggressor);
  const draw = analyzeDrawAndTexture(seat.holeCards, table.communityCards);
  const handState = evaluateHeroHandState(seat.holeCards, table.communityCards);

  let opponents = 0;
  for (const s of table.seats) {
    if (s !== null && s.seatIdx !== seatIdx && s.inHand && !s.folded) {
      opponents += 1;
    }
  }

  const toCall = legal.callAmount;
  const huPre = preflopStrength(seat.holeCards);
  const preflopNeedsRange =
    table.street === Street.PREFLOP &&
    toCall > 0 &&
    (table.raisesThisStreet >= 2 ||
      toCall >= seat.stack * 0.35 ||
      table.currentBet >= table.bigBlind * 4.0);
  const eq =
    table.street === Street.PREFLOP
      ? preflopNeedsRange
        ? estimateEquity(
            seat.holeCards,
            table.communityCards,
            opponents,
            Math.max(24, Math.min(48, rollouts)),
            rng,
            rangeCtx.rangeTopFrac,
            0
          )
        : estimateEquity(seat.holeCards, table.communityCards, opponents, rollouts, rng)
      : estimateEquity(
          seat.holeCards,
          table.communityCards,
          opponents,
          rollouts,
          rng,
          rangeCtx.rangeTopFrac,
          rangeCtx.postflopFilter
        );

  const potOdds = toCall > 0 ? toCall / Math.max(1, table.pot + toCall) : 0;
  const eqEdge = eq - potOdds;
  const spr = seat.stack / Math.max(1, table.pot);
  const bb = Math.max(1, table.bigBlind);

  const r1 = cardRank(seat.holeCards[0]);
  const r2 = cardRank(seat.holeCards[1]);
  const high = r1 >= r2 ? r1 : r2;
  const low = r1 >= r2 ? r2 : r1;
  const isPair = r1 === r2 ? 1 : 0;
  const isSuited = cardSuit(seat.holeCards[0]) === cardSuit(seat.holeCards[1]) ? 1 : 0;

  x[0] = eq;
  x[1] = eq * eq;
  x[2] = huPre;
  x[3] = potOdds;
  x[4] = eqEdge;
  x[5] = Math.max(-1, Math.min(1, eqEdge * 3.0));
  x[6] = handState.effectiveCategory / 8.0;
  x[7] = handState.effectiveCategory >= 1 ? 1 : 0;
  x[8] = handState.hasTopPairOrBetter ? 1 : 0;
  x[9] = handState.effectiveCategory >= 2 ? 1 : 0;
  x[10] = handState.effectiveCategory >= 3 ? 1 : 0;
  x[11] = handState.isBoardPairOnly ? 1 : 0;
  x[12] = isPair;
  x[13] = isSuited;
  x[14] = (high - 2) / 12.0;
  x[15] = (low - 2) / 12.0;
  x[16] = draw.hasFlushDraw ? 1 : 0;
  x[17] = draw.hasOesd ? 1 : 0;
  x[18] = draw.hasGutshot ? 1 : 0;
  x[19] = Math.min(1, draw.drawEquityBonus * 4.0);
  x[20] = draw.boardPaired ? 1 : 0;
  x[21] = draw.boardMonotone ? 1 : 0;
  x[22] = table.street === Street.PREFLOP ? 1 : 0;
  x[23] = table.street === Street.FLOP ? 1 : 0;
  x[24] = table.street === Street.TURN ? 1 : 0;
  x[25] = table.street === Street.RIVER ? 1 : 0;
  x[26] = positionBucket(table, seatIdx) / 2.0;
  x[27] = seatIdx === table.bbSeat ? 1 : 0;
  x[28] = table.preflopAggressorSeat === seatIdx ? 1 : 0;
  x[29] = legal.canCheck ? 1 : 0;
  x[30] = Math.min(3, table.raisesThisStreet) / 3.0;
  x[31] = rangeCtx.potType / 2.0;
  x[32] = Math.min(1, Math.log(1 + spr) / 4.0);
  x[33] = Math.min(2, toCall / Math.max(1, table.pot)) / 2.0;
  x[34] = Math.min(1, toCall / Math.max(1, seat.stack + toCall));
  x[35] = Math.min(5, opponents) / 5.0;
  x[36] = aggressor ? aggressor.pfr : 0.2;
  x[37] = aggressor ? Math.min(6, aggressor.af) / 6.0 : 0.2;
  x[38] = aggressor ? aggressor.vpip : 0.3;
  x[39] = aggressor ? aggressor.foldTo3BetPct : 0.52;
  x[40] = Math.min(1, Math.log(1 + table.pot / bb) / 5.0);
  x[41] = Math.min(1, toCall / (bb * 20.0));
  let facingCheckRaise = 0;
  let heroLedPrevStreet = 0;
  const prevStreet =
    table.street === Street.FLOP
      ? Street.PREFLOP
      : table.street === Street.TURN
        ? Street.FLOP
        : table.street === Street.RIVER
          ? Street.TURN
          : null;
  let lastAggSeat = -1;
  const checkedThisStreet = new Set<number>();
  for (let i = 0; i < table.actionHistory.length; i++) {
    const [st, sIdx, act] = table.actionHistory[i];
    if (st === table.street) {
      if (act === "check") checkedThisStreet.add(sIdx);
      else if ((act === "raise" || act === "bet") && sIdx !== seatIdx) {
        lastAggSeat = sIdx;
      }
    } else if (prevStreet !== null && st === prevStreet) {
      if ((act === "raise" || act === "bet") && sIdx === seatIdx) {
        heroLedPrevStreet = 1;
      }
    }
  }
  if (lastAggSeat >= 0 && checkedThisStreet.has(lastAggSeat) && toCall > 0) {
    facingCheckRaise = 1;
  }

  x[42] = aggressor ? aggressor.cbetPct : 0.62;
  x[43] = seat.totalContributed / Math.max(1, seat.stack + seat.totalContributed);
  x[44] = aggressor ? Math.min(1, aggressor.threeBetPct) : 0.09;
  x[45] = aggressor ? Math.min(1, aggressor.fourBetPct) : 0.08;
  x[46] = aggressor ? Math.min(1, aggressor.postflopRaisePct) : 0.12;
  x[47] = draw.boardFourFlush ? 1 : 0;
  x[48] = draw.boardFourStraight ? 1 : 0;
  x[49] = facingCheckRaise;
  x[50] = heroLedPrevStreet;
  x[51] = aggressor ? Math.min(1, aggressor.checkRaisePct) : 0.1;
  x[52] = aggressor ? Math.min(1, aggressor.lateRaisePct) : 0.1;
  const potBeforeBet = Math.max(bb, table.pot - toCall);
  const betToPotRatio = toCall / potBeforeBet;
  x[53] = Math.min(1, Math.log(1 + betToPotRatio) / 3.5);
  x[54] = Math.min(1, toCall / Math.max(1, seat.stack));
  x[55] = Math.min(1, Math.log(1 + toCall / bb) / 4.65);
  x[56] = toCall > 0 && toCall >= seat.stack * 0.72 ? 1 : 0;
  x[57] = rangeCtx.rangeTopFrac;
  x[58] = aggressor ? Math.min(1, aggressor.preflopShovePct) : 0.08;
  x[59] = aggressor ? Math.min(1, aggressor.largeOpenPct) : 0.08;
  const effBigBetPct = aggressor
    ? table.street === Street.RIVER && aggressor.riverBigBetConfidence >= 0.3
      ? Math.max(aggressor.postflopBigBetPct, aggressor.riverBigBetPct * aggressor.riverBigBetConfidence)
      : aggressor.postflopBigBetPct
    : 0.1;
  x[60] = Math.min(1, effBigBetPct);
  x[61] = aggressor ? Math.min(1, aggressor.donkBetPct) : 0.12;

  let kickerQuality = 0;
  let nutFlushBlocker = 0;
  if (table.communityCards.length >= 3) {
    let maxBoardRank = 0;
    const suitCounts = [0, 0, 0, 0];
    for (const c of table.communityCards) {
      const br = cardRank(c);
      if (br > maxBoardRank) maxBoardRank = br;
      suitCounts[cardSuit(c)] += 1;
    }
    if (handState.effectiveCategory >= 2) {
      kickerQuality = 1.0;
    } else if (handState.effectiveCategory === 1) {
      if (isPair === 1) {
        kickerQuality = high > maxBoardRank ? 1.0 : Math.max(0.15, (high - 2) / 14.0);
      } else if (handState.hasTopPairOrBetter) {
        const kickerRank = r1 === maxBoardRank ? r2 : r1;
        kickerQuality = 0.5 + 0.45 * ((kickerRank - 2) / 12.0);
      } else {
        kickerQuality = 0.2 + 0.25 * ((high - 2) / 12.0);
      }
    }
    let domSuit = -1;
    for (let s = 0; s < 4; s++) {
      if (suitCounts[s] >= 3) {
        domSuit = s;
        break;
      }
    }
    if (domSuit >= 0) {
      for (const hc of seat.holeCards) {
        if (cardSuit(hc) === domSuit) {
          const hr = cardRank(hc);
          if (hr === 14) nutFlushBlocker = Math.max(nutFlushBlocker, 1.0);
          else if (hr === 13) nutFlushBlocker = Math.max(nutFlushBlocker, 0.65);
          else if (hr === 12) nutFlushBlocker = Math.max(nutFlushBlocker, 0.35);
        }
      }
    }
  }
  x[62] = kickerQuality;
  x[63] = nutFlushBlocker;

  return x;
}

export class NeuralQNetwork {
  public readonly inDim: number;
  public readonly h1Dim: number;
  public readonly h2Dim: number;
  public readonly actDim: number;

  public w1: Float64Array;
  public b1: Float64Array;
  public w2: Float64Array;
  public b2: Float64Array;
  public wQ: Float64Array;
  public bQ: Float64Array;

  constructor(inDim = FEATURE_DIM, h1Dim = 56, h2Dim = 32, actDim = NEURAL_ACTION_COUNT, seed = 42) {
    this.inDim = inDim;
    this.h1Dim = h1Dim;
    this.h2Dim = h2Dim;
    this.actDim = actDim;

    const rng = new Rng(seed);
    this.w1 = new Float64Array(inDim * h1Dim);
    this.b1 = new Float64Array(h1Dim);
    this.w2 = new Float64Array(h1Dim * h2Dim);
    this.b2 = new Float64Array(h2Dim);
    this.wQ = new Float64Array(h2Dim * actDim);
    this.bQ = new Float64Array(actDim);

    const s1 = Math.sqrt(2.0 / (inDim + h1Dim));
    for (let i = 0; i < this.w1.length; i++) this.w1[i] = (rng.next() * 2 - 1) * s1;

    const s2 = Math.sqrt(2.0 / (h1Dim + h2Dim));
    for (let i = 0; i < this.w2.length; i++) this.w2[i] = (rng.next() * 2 - 1) * s2;

    const sQ = Math.sqrt(2.0 / (h2Dim + actDim)) * 0.2;
    for (let i = 0; i < this.wQ.length; i++) this.wQ[i] = (rng.next() * 2 - 1) * sQ;
  }

  static fromSingleWeights(
    inDim: number,
    h1Dim: number,
    h2Dim: number,
    actDim: number,
    data: SingleNetWeights
  ): NeuralQNetwork {
    const net = new NeuralQNetwork(inDim, h1Dim, h2Dim, actDim, 1);
    net.w1.set(data.w1);
    net.b1.set(data.b1);
    net.w2.set(data.w2);
    net.b2.set(data.b2);
    net.wQ.set(data.wQ);
    net.bQ.set(data.bQ);
    return net;
  }

  clone(): NeuralQNetwork {
    const copy = new NeuralQNetwork(this.inDim, this.h1Dim, this.h2Dim, this.actDim, 1);
    copy.w1.set(this.w1);
    copy.b1.set(this.b1);
    copy.w2.set(this.w2);
    copy.b2.set(this.b2);
    copy.wQ.set(this.wQ);
    copy.bQ.set(this.bQ);
    return copy;
  }

  toSingleWeights(): SingleNetWeights {
    const roundArr = (arr: Float64Array) =>
      Array.from(arr, (v) => Math.round(v * 100000) / 100000);
    return {
      w1: roundArr(this.w1),
      b1: roundArr(this.b1),
      w2: roundArr(this.w2),
      b2: roundArr(this.b2),
      wQ: roundArr(this.wQ),
      bQ: roundArr(this.bQ)
    };
  }

  forward(x: Float64Array): QForwardCache {
    const h1 = new Float64Array(this.h1Dim);
    for (let j = 0; j < this.h1Dim; j++) {
      let sum = this.b1[j];
      const offset = j * this.inDim;
      for (let i = 0; i < this.inDim; i++) {
        sum += this.w1[offset + i] * x[i];
      }
      h1[j] = Math.tanh(sum);
    }

    const h2 = new Float64Array(this.h2Dim);
    for (let k = 0; k < this.h2Dim; k++) {
      let sum = this.b2[k];
      const offset = k * this.h1Dim;
      for (let j = 0; j < this.h1Dim; j++) {
        sum += this.w2[offset + j] * h1[j];
      }
      h2[k] = Math.tanh(sum);
    }

    const qValues = new Float64Array(this.actDim);
    for (let a = 0; a < this.actDim; a++) {
      let sum = this.bQ[a];
      const offset = a * this.h2Dim;
      for (let k = 0; k < this.h2Dim; k++) {
        sum += this.wQ[offset + k] * h2[k];
      }
      qValues[a] = sum;
    }

    return { x, h1, h2, qValues };
  }
}

export class TwinNeuralEnsemble {
  constructor(
    public readonly netA: NeuralQNetwork,
    public readonly netB: NeuralQNetwork
  ) {}

  static fromWeights(data: TwinNeuralWeights): TwinNeuralEnsemble {
    return new TwinNeuralEnsemble(
      NeuralQNetwork.fromSingleWeights(
        data.inDim,
        data.h1Dim,
        data.h2Dim,
        data.actDim,
        data.netA
      ),
      NeuralQNetwork.fromSingleWeights(
        data.inDim,
        data.h1Dim,
        data.h2Dim,
        data.actDim,
        data.netB
      )
    );
  }

  clone(): TwinNeuralEnsemble {
    return new TwinNeuralEnsemble(this.netA.clone(), this.netB.clone());
  }

  toWeights(meta?: TwinNeuralWeights["meta"]): TwinNeuralWeights {
    return {
      version: 3,
      inDim: this.netA.inDim,
      h1Dim: this.netA.h1Dim,
      h2Dim: this.netA.h2Dim,
      actDim: this.netA.actDim,
      netA: this.netA.toSingleWeights(),
      netB: this.netB.toSingleWeights(),
      meta
    };
  }

  predictConservativeQ(x: Float64Array, riskPenalty = 0.5): Float64Array {
    const qA = this.netA.forward(x).qValues;
    const qB = this.netB.forward(x).qValues;
    const out = new Float64Array(qA.length);
    out[0] = 0.0;
    for (let a = 1; a < qA.length; a++) {
      const mean = 0.5 * (qA[a] + qB[a]);
      const spread = Math.abs(qA[a] - qB[a]);
      out[a] = mean - riskPenalty * spread;
    }
    return out;
  }
}

export class NeuralPolicyPortfolio {
  public readonly policies: TwinNeuralEnsemble[];
  public readonly metaWeights: number[];

  constructor(policies: TwinNeuralEnsemble[], metaWeights?: number[]) {
    if (policies.length === 0) {
      throw new Error("NeuralPolicyPortfolio requires at least one policy");
    }
    this.policies = policies;
    const raw =
      metaWeights && metaWeights.length === policies.length
        ? metaWeights.map((w) => (Number.isFinite(w) && w > 0 ? w : 0))
        : policies.map(() => 1 / policies.length);
    const sum = raw.reduce((a, b) => a + b, 0);
    this.metaWeights =
      sum > 1e-12 ? raw.map((w) => w / sum) : policies.map(() => 1 / policies.length);
  }

  static fromWeights(data: NeuralPortfolioWeights): NeuralPolicyPortfolio {
    const policies = data.policies.map((p) => TwinNeuralEnsemble.fromWeights(p));
    return new NeuralPolicyPortfolio(policies, data.metaWeights);
  }

  clone(): NeuralPolicyPortfolio {
    return new NeuralPolicyPortfolio(
      this.policies.map((p) => p.clone()),
      this.metaWeights.slice()
    );
  }

  getPrimary(): TwinNeuralEnsemble {
    let bestIdx = 0;
    for (let i = 1; i < this.metaWeights.length; i++) {
      if (this.metaWeights[i] > this.metaWeights[bestIdx]) bestIdx = i;
    }
    return this.policies[bestIdx];
  }

  samplePolicy(rng: Rng): TwinNeuralEnsemble {
    if (this.policies.length === 1) return this.policies[0];
    const r = rng.next();
    let acc = 0;
    for (let i = 0; i < this.policies.length; i++) {
      acc += this.metaWeights[i];
      if (r <= acc) return this.policies[i];
    }
    return this.policies[this.policies.length - 1];
  }

  toWeights(meta?: NeuralPortfolioWeights["meta"]): NeuralPortfolioWeights {
    return {
      version: 4,
      inDim: this.policies[0].netA.inDim,
      actDim: this.policies[0].netA.actDim,
      metaWeights: this.metaWeights.map((w) => Math.round(w * 10000) / 10000),
      policies: this.policies.map((p) => p.toWeights()),
      meta
    };
  }
}

function resolveCheckpointPath(checkpointPath: string | undefined, defaultRelPath: string): string {
  const raw = checkpointPath ?? defaultRelPath;
  const envDir = process.env.POKER_CHECKPOINT_DIR?.trim();
  if (envDir) {
    if (checkpointPath === undefined) {
      return path.resolve(envDir, path.basename(defaultRelPath));
    }
    const norm = raw.replace(/\\/g, "/");
    if (
      norm.startsWith("checkpoints/") ||
      norm.startsWith("./checkpoints/") ||
      path.resolve(raw) === path.resolve(process.cwd(), "checkpoints", path.basename(raw))
    ) {
      return path.resolve(envDir, path.basename(raw));
    }
  }
  return path.resolve(raw);
}

interface CachedEntry<T> {
  mtimeMs: number;
  size: number;
  value: T;
}

const neuralCache = new Map<string, CachedEntry<NeuralPolicyPortfolio>>();

export function clearNeuralPolicyCache(): void {
  neuralCache.clear();
}

export function loadPortfolioCached(checkpointPath?: string): NeuralPolicyPortfolio | null {
  const resolvedPath = resolveCheckpointPath(checkpointPath, "checkpoints/neural_policy.json");
  let stat: fs.Stats;
  try {
    stat = fs.statSync(resolvedPath);
  } catch {
    neuralCache.delete(resolvedPath);
    return null;
  }
  const existing = neuralCache.get(resolvedPath);
  if (existing && existing.mtimeMs === stat.mtimeMs && existing.size === stat.size) {
    return existing.value;
  }
  try {
    const raw = fs.readFileSync(resolvedPath, "utf-8");
    const parsed = JSON.parse(raw) as TwinNeuralWeights | NeuralPortfolioWeights;
    if (parsed.version === 4 && "policies" in parsed && Array.isArray(parsed.policies)) {
      if (
        parsed.inDim !== FEATURE_DIM ||
        parsed.actDim !== NEURAL_ACTION_COUNT ||
        parsed.policies.length === 0
      ) {
        return null;
      }
      const portfolio = NeuralPolicyPortfolio.fromWeights(parsed);
      neuralCache.set(resolvedPath, { mtimeMs: stat.mtimeMs, size: stat.size, value: portfolio });
      return portfolio;
    }
    if (
      parsed.version === 3 &&
      "netA" in parsed &&
      parsed.inDim === FEATURE_DIM &&
      parsed.actDim === NEURAL_ACTION_COUNT
    ) {
      const portfolio = new NeuralPolicyPortfolio([TwinNeuralEnsemble.fromWeights(parsed)], [1]);
      neuralCache.set(resolvedPath, { mtimeMs: stat.mtimeMs, size: stat.size, value: portfolio });
      return portfolio;
    }
    return null;
  } catch {
    return null;
  }
}

export interface NeuralSubgameConfig {
  useRangeModel?: boolean;
  enableRnr?: boolean;
  riverLeadBlend?: number;
  turnFacingBlend?: number;
  turnLeadBlend?: number;
  flopFacingBlend?: number;
  flopLeadBlend?: number;
  usePreflopTable?: boolean;
  preflopTableBlend?: number;
  useSafeGadget?: boolean;
  multiContWeight?: number;
  riverIterations?: number;
  turnIterations?: number;
  turnRunoutSamples?: number;
  flopIterations?: number;
  flopRunoutSamples?: number;
  checkpointDir?: string;
  huPolicyPath?: string | null;
  disableHuPolicy?: boolean;
}

export class NeuralBot implements BaseBot {
  public readonly name = "NeuralBot";
  private readonly portfolio: NeuralPolicyPortfolio;
  private readonly huPortfolio: NeuralPolicyPortfolio | null;
  private readonly rollouts: number;
  private readonly rng: Rng;
  private readonly temperature: number;
  private readonly riskPenalty: number;
  private readonly searchSamples: number;
  private readonly allowDeepShove: boolean;
  private readonly useRiverSubgameSolver: boolean;
  private readonly riverLeadBlend: number;
  private readonly useRangeModel: boolean;
  private readonly enableRnr: boolean;
  private readonly turnFacingBlend: number;
  private readonly turnLeadBlend: number;
  private readonly flopFacingBlend: number;
  private readonly flopLeadBlend: number;
  private readonly usePreflopTable: boolean;
  private readonly preflopTableBlend: number;
  private readonly useSafeGadget: boolean;
  private readonly multiContWeight: number;
  private readonly riverIterations: number;
  private readonly turnIterations: number;
  private readonly turnRunoutSamples: number;
  private readonly flopIterations: number;
  private readonly flopRunoutSamples: number;
  private readonly checkpointDir?: string;
  private readonly solverRng: Rng;
  private lastHandNumber = -1;
  private lastWasHu: boolean | null = null;
  private activePolicy: TwinNeuralEnsemble;

  constructor(
    source?: string | TwinNeuralEnsemble | NeuralPolicyPortfolio | null,
    rollouts = 48,
    seed?: number,
    temperature = 0.025,
    riskPenalty = 0.48,
    searchSamples = 6,
    allowDeepShove = false,
    useRiverSubgameSolver = true,
    riverLeadBlend = 0.0,
    subgameConfig?: NeuralSubgameConfig
  ) {
    this.rollouts = rollouts;
    this.rng = new Rng(seed);
    this.solverRng = new Rng(seed !== undefined ? seed + 7919 : undefined);
    this.temperature = temperature;
    this.riskPenalty = riskPenalty;
    this.searchSamples = searchSamples;
    this.allowDeepShove = allowDeepShove;
    this.useRiverSubgameSolver = useRiverSubgameSolver;
    this.riverLeadBlend = subgameConfig?.riverLeadBlend ?? (riverLeadBlend > 0 ? riverLeadBlend : 0.28);
    this.useRangeModel = subgameConfig?.useRangeModel ?? true;
    this.enableRnr = subgameConfig?.enableRnr ?? true;
    this.turnFacingBlend = subgameConfig?.turnFacingBlend ?? 0.48;
    this.turnLeadBlend = subgameConfig?.turnLeadBlend ?? 0.0;
    this.flopFacingBlend = subgameConfig?.flopFacingBlend ?? 0.0;
    this.flopLeadBlend = subgameConfig?.flopLeadBlend ?? 0.0;
    this.usePreflopTable = subgameConfig?.usePreflopTable ?? false;
    this.preflopTableBlend = subgameConfig?.preflopTableBlend ?? 0.0;
    this.useSafeGadget = subgameConfig?.useSafeGadget ?? true;
    this.multiContWeight = subgameConfig?.multiContWeight ?? 0.1;
    this.riverIterations = subgameConfig?.riverIterations ?? 44;
    this.turnIterations = subgameConfig?.turnIterations ?? 12;
    this.turnRunoutSamples = subgameConfig?.turnRunoutSamples ?? 12;
    this.flopIterations = subgameConfig?.flopIterations ?? 10;
    this.flopRunoutSamples = subgameConfig?.flopRunoutSamples ?? 8;
    const envDir = process.env.POKER_CHECKPOINT_DIR?.trim();
    this.checkpointDir = subgameConfig?.checkpointDir ?? (envDir ? path.resolve(envDir) : undefined);
    if (source instanceof NeuralPolicyPortfolio) {
      this.portfolio = source;
      this.huPortfolio = null;
    } else if (source instanceof TwinNeuralEnsemble) {
      this.portfolio = new NeuralPolicyPortfolio([source], [1]);
      this.huPortfolio = null;
    } else {
      const loaded = source ? loadPortfolioCached(source) : null;
      this.portfolio =
        loaded ??
        new NeuralPolicyPortfolio(
          [
            new TwinNeuralEnsemble(
              new NeuralQNetwork(FEATURE_DIM, 96, 48, NEURAL_ACTION_COUNT, (seed ?? 7) + 1),
              new NeuralQNetwork(FEATURE_DIM, 96, 48, NEURAL_ACTION_COUNT, (seed ?? 7) + 99)
            )
          ],
          [1]
        );
      if (subgameConfig?.disableHuPolicy) {
        this.huPortfolio = null;
      } else if (subgameConfig?.huPolicyPath !== undefined) {
        this.huPortfolio = subgameConfig.huPolicyPath
          ? loadPortfolioCached(subgameConfig.huPolicyPath)
          : null;
      } else {
        const huPath = this.checkpointDir
          ? path.join(this.checkpointDir, "neural_policy_hu.json")
          : source
            ? path.join(path.dirname(source), "neural_policy_hu.json")
            : null;
        this.huPortfolio = huPath ? loadPortfolioCached(huPath) : null;
      }
    }
    this.activePolicy = this.portfolio.getPrimary();
  }

  getEnsemble(): TwinNeuralEnsemble {
    return this.portfolio.getPrimary();
  }

  getPortfolio(): NeuralPolicyPortfolio {
    return this.portfolio;
  }

  private isHeadsUpTable(table: PokerTable): boolean {
    let dealt = 0;
    let seated = 0;
    for (const s of table.seats) {
      if (s !== null) {
        seated += 1;
        if (s.inHand) dealt += 1;
      }
    }
    return (dealt > 0 ? dealt : seated) === 2;
  }

  reseedForHand(seed: number): void {
    this.rng.reseed(seed);
    this.solverRng.reseed(seed + 7919);
    this.lastHandNumber = -1;
  }

  private getPolicyForHand(table: PokerTable): TwinNeuralEnsemble {
    const isHu = this.isHeadsUpTable(table);
    const targetPortfolio = isHu && this.huPortfolio ? this.huPortfolio : this.portfolio;
    if (targetPortfolio.policies.length === 1) {
      return targetPortfolio.policies[0];
    }
    if (table.handNumber !== this.lastHandNumber || isHu !== this.lastWasHu) {
      this.lastHandNumber = table.handNumber;
      this.lastWasHu = isHu;
      this.activePolicy = targetPortfolio.samplePolicy(this.rng);
    }
    return this.activePolicy;
  }

  selectActionIndex(
    table: PokerTable,
    seatIdx: number,
    tracker?: OpponentTracker,
    temperature = this.temperature
  ): { actionIdx: number; legalIndices: number[]; qValues: Float64Array } {
    const legal = table.getLegalActions(seatIdx);
    const legalIndices = legalNeuralActions(legal, table, seatIdx, this.allowDeepShove);
    const policy = this.getPolicyForHand(table);
    const x = extractNeuralFeatures(table, seatIdx, this.rollouts, this.rng, tracker);
    const qValues = policy.predictConservativeQ(x, this.riskPenalty);
    qValues[0] = 0.0;

    const seat = table.seats[seatIdx];
    if (
      this.searchSamples > 0 &&
      this.usePreflopTable &&
      this.preflopTableBlend > 0 &&
      seat &&
      table.street === Street.PREFLOP &&
      table.raisesThisStreet <= 2
    ) {
      const pfTbl = loadPreflopTableCached(
        this.checkpointDir ? path.join(this.checkpointDir, "preflop_mccfr.json") : undefined
      );
      const pf = pfTbl ? pfTbl.lookupNeuralProbs(table, seatIdx) : null;
      if (pf) {
        const p6 = pf.probs6;
        // Scale down GTO preflop prior when opponent is clearly extreme (let tracker exploit)
        const agg = tracker?.getAggressorProfile(table, seatIdx) ?? null;
        let gtoScale = this.preflopTableBlend;
        if (agg && (agg.preflopShovePct > 0.28 || agg.fourBetPct > 0.38 || agg.largeOpenPct > 0.4)) {
          gtoScale *= 0.35;
        }
        const eps = 0.015;
        if (legalIndices.includes(0)) {
          // Facing a bet/blind: anchor log-odds relative to fold (qValues[0] === 0)
          const logFold = Math.log(Math.max(eps, p6[0]));
          for (const a of legalIndices) {
            if (a === 0) continue;
            // Map action 4 (large open) partially to action 3 if table has no separate open_lg
            const pa = a === 4 && p6[4] < eps ? p6[3] * 0.45 : p6[a];
            const logRatio = Math.log(Math.max(eps, pa)) - logFold;
            const bonus = Math.max(-0.32, Math.min(0.32, 0.095 * logRatio));
            qValues[a] += gtoScale * bonus;
          }
        } else if (legalIndices.includes(1)) {
          // Can check (e.g. BB vs limp): anchor relative to check
          const logCheck = Math.log(Math.max(eps, p6[1]));
          for (const a of legalIndices) {
            if (a <= 1) continue;
            const pa = a === 4 && p6[4] < eps ? p6[3] * 0.45 : p6[a];
            const logRatio = Math.log(Math.max(eps, pa)) - logCheck;
            const bonus = Math.max(-0.28, Math.min(0.28, 0.09 * logRatio));
            qValues[a] += gtoScale * bonus;
          }
        }
      }
    }

    if (
      this.searchSamples > 0 &&
      tracker &&
      seat &&
      table.street === Street.PREFLOP &&
      table.raisesThisStreet === 0 &&
      !legal.canCheck &&
      seatIdx === table.sbSeat &&
      legalIndices.includes(1)
    ) {
      const bbSeat = table.seats[table.bbSeat];
      const bbProf = bbSeat ? tracker.getOpponentProfile(bbSeat.playerId) : null;
      const effIsoRate = bbProf
        ? Math.max(bbProf.largeIsoLimpPct, bbProf.isoLimpPct * 0.6)
        : 0;
      if (bbProf && bbProf.isoLimpConfidence >= 0.35 && effIsoRate >= 0.35) {
        const heroStr = preflopStrength(seat.holeCards);
        if (heroStr < 0.68) {
          const isoPressure =
            bbProf.isoLimpConfidence * Math.max(0, effIsoRate - 0.25);
          const capFactor = Math.max(0.45, Math.min(1.0, (0.7 - heroStr) / 0.22));
          qValues[1] -= 1.45 * isoPressure * capFactor;
        }
      }
    }

    if (
      this.searchSamples > 0 &&
      tracker &&
      seat &&
      table.street === Street.PREFLOP &&
      table.raisesThisStreet === 1 &&
      legal.callAmount > 0
    ) {
      const agg = tracker.getAggressorProfile(table, seatIdx);
      if (
        agg &&
        agg.fourBetConfidence >= 0.35 &&
        agg.fourBetPct >= 0.36 &&
        agg.foldTo3BetPct <= 0.52
      ) {
        const heroStr = preflopStrength(seat.holeCards);
        if (heroStr < 0.66) {
          const pressure = agg.fourBetConfidence * Math.max(0, agg.fourBetPct - 0.25);
          const capFactor = Math.max(0.7, Math.min(1.0, (0.68 - heroStr) / 0.14));
          const pen = Math.max(0.55, 2.8 * pressure) * capFactor;
          for (const a of legalIndices) {
            if (a >= 2) qValues[a] -= pen;
          }
        }
      }
    }

    if (
      this.searchSamples > 0 &&
      seat &&
      (table.street === Street.FLOP || table.street === Street.TURN) &&
      legal.callAmount > 0 &&
      table.raisesThisStreet === 1
    ) {
      const isDrawlessAir = x[6] === 0 && x[16] === 0 && x[17] === 0 && x[0] < 0.3;
      if (isDrawlessAir) {
        const agg = tracker?.getAggressorProfile(table, seatIdx) ?? null;
        const hasGutshot = x[18] > 0;
        let raisePen = hasGutshot ? 0.07 : table.street === Street.TURN ? 0.22 : 0.17;
        if (agg && agg.foldToPostRaiseConfidence >= 0.35) {
          if (agg.foldToPostRaisePct < 0.48) {
            raisePen += agg.foldToPostRaiseConfidence * (0.48 - agg.foldToPostRaisePct) * 1.4;
          } else if (agg.foldToPostRaisePct > 0.54) {
            const relief =
              agg.foldToPostRaiseConfidence *
              Math.min(1, (agg.foldToPostRaisePct - 0.54) / 0.18);
            raisePen *= 1 - 0.78 * relief;
          }
        }
        for (const a of legalIndices) {
          if (a >= 2) qValues[a] -= raisePen;
        }
      }
    }

    if (
      this.searchSamples > 0 &&
      seat &&
      table.street === Street.TURN &&
      legal.canCheck &&
      legalIndices.includes(2)
    ) {
      const agg = tracker?.getAggressorProfile(table, seatIdx) ?? null;
      const isDrawlessAir = x[6] === 0 && x[16] === 0 && x[17] === 0 && x[0] < 0.28;
      if (isDrawlessAir) {
        let smallPen = 0.11;
        if (agg && agg.lateRaiseConfidence >= 0.3 && agg.lateRaisePct >= 0.2) {
          smallPen += 0.65 * agg.lateRaiseConfidence * (agg.lateRaisePct - 0.15);
        } else if (agg && agg.lateRaiseConfidence >= 0.35 && agg.lateRaisePct < 0.12) {
          smallPen *= 0.35;
        }
        qValues[2] -= smallPen;
      } else if (
        (x[9] >= 1 || x[8] >= 1) &&
        agg &&
        agg.lateRaiseConfidence >= 0.3 &&
        agg.lateRaisePct >= 0.25
      ) {
        qValues[2] += 0.16 * agg.lateRaiseConfidence;
      }
    }

    let usedSubgameSolver = false;
    if (
      this.searchSamples > 0 &&
      this.useRiverSubgameSolver &&
      (table.street === Street.RIVER ||
        table.street === Street.TURN ||
        table.street === Street.FLOP) &&
      seat
    ) {
      let huOpps = 0;
      let oppAllInSub = false;
      for (const s of table.seats) {
        if (s && s.seatIdx !== seatIdx && s.inHand && !s.folded) {
          huOpps += 1;
          if (s.stack === 0) oppAllInSub = true;
        }
      }
      const isRiver = table.street === Street.RIVER;
      const isTurn = table.street === Street.TURN;
      const isFlop = table.street === Street.FLOP;
      const potBeforeSub = Math.max(table.bigBlind, table.pot - legal.callAmount);
      const meaningfulBet =
        legal.callAmount >= potBeforeSub * 0.3 || table.raisesThisStreet >= 2;
      const wantRiver = isRiver && huOpps === 1 && (legal.callAmount > 0 || this.riverLeadBlend > 0);
      const wantTurn =
        isTurn &&
        huOpps === 1 &&
        !oppAllInSub &&
        ((legal.callAmount > 0 && meaningfulBet && this.turnFacingBlend > 0) ||
          (legal.callAmount === 0 && this.turnLeadBlend > 0));
      const wantFlop =
        isFlop &&
        huOpps === 1 &&
        !oppAllInSub &&
        ((legal.callAmount > 0 && meaningfulBet && this.flopFacingBlend > 0) ||
          (legal.callAmount === 0 && this.flopLeadBlend > 0));

      if (wantRiver || wantTurn || wantFlop) {
        const sol = solveHeadsUpSubgame(table, seatIdx, tracker, this.solverRng, {
          riverIterations: legal.callAmount > 0 ? this.riverIterations : Math.max(28, this.riverIterations - 8),
          turnIterations: this.turnIterations,
          turnRunoutSamples: this.turnRunoutSamples,
          flopIterations: this.flopIterations,
          flopRunoutSamples: this.flopRunoutSamples,
          enableTurn: wantTurn,
          enableFlop: wantFlop,
          enableRnr: this.enableRnr && (legal.callAmount === 0 || isRiver),
          useRangeModel: this.useRangeModel,
          useRiverValueNet: true,
          useTurnValueNet: wantFlop,
          useSafeGadget: this.useSafeGadget,
          multiContWeight: this.multiContWeight,
          checkpointDir: this.checkpointDir
        });
        if (sol) {
          const bb = Math.max(1, table.bigBlind);
          const potScale = Math.max(bb * 3, table.pot + legal.callAmount);
          if (legal.callAmount > 0) {
            const potBefore = Math.max(bb, table.pot - legal.callAmount);
            const facingAllInR =
              legal.callAmount >= seat.stack * 0.72 || oppAllInSub;
            const facingBigR =
              !facingAllInR &&
              (legal.callAmount >= potBefore * 0.95 || legal.callAmount >= seat.stack * 0.45);
            const alpha = isRiver
              ? facingAllInR
                ? 0.85
                : facingBigR
                  ? 0.8
                  : 0.72
              : isTurn
                ? this.turnFacingBlend
                : this.flopFacingBlend;
            const solverEvByNeural = new Map<number, number>();
            let bestRaiseEv = -999;
            for (const a of sol.actions) {
              const normEv = (a.evBb * bb) / potScale;
              const prev = solverEvByNeural.get(a.neuralIdx);
              if (prev === undefined || normEv > prev) {
                solverEvByNeural.set(a.neuralIdx, normEv);
              }
              if (a.kind === "raise" && normEv > bestRaiseEv) {
                bestRaiseEv = normEv;
              }
            }
            const callEv = solverEvByNeural.get(1);
            if (callEv !== undefined) {
              qValues[1] = (1 - alpha) * qValues[1] + alpha * callEv;
            }
            for (const idx of legalIndices) {
              if (idx < 2) continue;
              const se = solverEvByNeural.get(idx);
              if (se !== undefined) {
                qValues[idx] = (1 - alpha) * qValues[idx] + alpha * se;
              } else if (bestRaiseEv > -900) {
                qValues[idx] = (1 - alpha) * qValues[idx] + alpha * (bestRaiseEv - 0.015);
              } else if (callEv !== undefined) {
                qValues[idx] = (1 - alpha) * qValues[idx] + alpha * (callEv - 0.03);
              }
            }
            usedSubgameSolver = true;
          } else {
            const checkAct = sol.actions.find((a) => a.kind === "check");
            const checkEvBb = checkAct ? checkAct.evBb : 0;
            const alpha = isRiver
              ? this.riverLeadBlend
              : isTurn
                ? this.turnLeadBlend
                : this.flopLeadBlend;
            const solverDeltaByNeural = new Map<number, number>();
            let bestBetDelta = -999;
            for (const a of sol.actions) {
              if (a.kind !== "raise") continue;
              const deltaNorm = ((a.evBb - checkEvBb) * bb) / potScale;
              const prev = solverDeltaByNeural.get(a.neuralIdx);
              if (prev === undefined || deltaNorm > prev) {
                solverDeltaByNeural.set(a.neuralIdx, deltaNorm);
              }
              if (deltaNorm > bestBetDelta) bestBetDelta = deltaNorm;
            }
            const qCheck = qValues[1];
            for (const idx of legalIndices) {
              if (idx < 2) continue;
              const sd = solverDeltaByNeural.get(idx);
              const effDelta =
                sd !== undefined ? sd : bestBetDelta > -900 ? bestBetDelta - 0.015 : 0;
              const neuralDelta = qValues[idx] - qCheck;
              qValues[idx] = qCheck + (1 - alpha) * neuralDelta + alpha * effDelta;
            }
            usedSubgameSolver = true;
          }
        }
      }
    }

    if (
      !usedSubgameSolver &&
      this.searchSamples > 0 &&
      legal.callAmount > 0 &&
      legalIndices.includes(0) &&
      legalIndices.includes(1)
    ) {
      let oppAllIn = false;
      let activeCount = 0;
      let maxOppStack = 0;
      for (const s of table.seats) {
        if (s && s.seatIdx !== seatIdx && s.inHand && !s.folded) {
          activeCount += 1;
          if (s.stack === 0) oppAllIn = true;
          if (s.stack > maxOppStack) maxOppStack = s.stack;
        }
      }
      const potBeforeBet = Math.max(table.bigBlind, table.pot - legal.callAmount);
      const facingAllIn =
        seat !== null &&
        (legal.callAmount >= seat.stack * 0.72 || (activeCount === 1 && oppAllIn));
      const facingRiverBet = table.street === Street.RIVER && legal.callAmount > 0;
      const facingBigRiverBet =
        facingRiverBet &&
        !facingAllIn &&
        seat !== null &&
        (legal.callAmount >= potBeforeBet * 1.1 || legal.callAmount >= seat.stack * 0.45);
      const facingTurnRaise =
        table.street === Street.TURN &&
        table.raisesThisStreet >= 2 &&
        legal.callAmount > 0 &&
        !facingAllIn;
      const facingPreflop4BetPlus =
        table.street === Street.PREFLOP &&
        table.raisesThisStreet >= 3 &&
        legal.callAmount > 0 &&
        !facingAllIn;
      const sawPreflopLimp =
        table.street === Street.PREFLOP &&
        table.raisesThisStreet === 1 &&
        table.actionHistory.some(([st, , act]) => st === Street.PREFLOP && act === "call");
      const facingOversizedIsoLimp =
        sawPreflopLimp &&
        legal.callAmount > 0 &&
        !facingAllIn &&
        seat !== null &&
        table.currentBet >= table.bigBlind * 4.0;
      if (
        (facingAllIn ||
          facingRiverBet ||
          facingTurnRaise ||
          facingPreflop4BetPlus ||
          facingOversizedIsoLimp) &&
        seat
      ) {
        const activeOpps = Math.max(1, activeCount);
        const aggressor = tracker?.getAggressorProfile(table, seatIdx) ?? null;
        const rangeCtx = estimateRangeContext(table, seatIdx, aggressor);
        const exactEq = estimateEquity(
          seat.holeCards,
          table.communityCards,
          activeOpps,
          facingAllIn
            ? 120
            : facingPreflop4BetPlus || facingOversizedIsoLimp || facingBigRiverBet
              ? 90
              : 60,
          this.rng,
          rangeCtx.rangeTopFrac,
          rangeCtx.postflopFilter
        );
        const potOdds = legal.callAmount / Math.max(1, table.pot + legal.callAmount);
        let callEq = exactEq;
        if (facingPreflop4BetPlus) {
          const rT = Math.max(0, Math.min(1, (exactEq - 0.44) / 0.14));
          const realization = 0.7 + 0.28 * rT;
          callEq = exactEq * realization;
        } else if (facingOversizedIsoLimp) {
          const rT = Math.max(0, Math.min(1, (exactEq - 0.46) / 0.16));
          const realization = 0.74 + 0.22 * rT;
          callEq = exactEq * realization;
        } else if (facingTurnRaise) {
          const rT = Math.max(0, Math.min(1, (exactEq - 0.38) / 0.2));
          const realization = 0.84 + 0.14 * rT;
          callEq = exactEq * realization;
        }
        const callEvNorm = callEq - potOdds;
        const blend = facingAllIn
          ? 0.82
          : facingBigRiverBet
            ? 0.78
            : facingPreflop4BetPlus
              ? 0.78
              : facingOversizedIsoLimp
                ? 0.76
                : facingTurnRaise
                  ? 0.52
                  : 0.45;
        qValues[1] = (1 - blend) * qValues[1] + blend * callEvNorm;
        if (facingPreflop4BetPlus && callEvNorm < -0.04) {
          qValues[1] = Math.min(qValues[1], callEvNorm);
        }

        if (facingPreflop4BetPlus) {
          const r = rangeCtx.rangeTopFrac;
          const t = Math.max(0, Math.min(1, (r - 0.34) / 0.22));
          const contRatio = 0.85 * (1 - t) + 0.42 * t;
          const contFrac = Math.max(0.05, Math.min(r, r * contRatio));
          const baseFold = Math.max(0.06, Math.min(0.6, (r - contFrac) / Math.max(0.05, r)));
          const eqVsCont = estimateEquity(
            seat.holeCards,
            table.communityCards,
            activeOpps,
            90,
            this.rng,
            contFrac,
            0
          );
          const potScale = Math.max(table.bigBlind * 3, table.pot + legal.callAmount);
          for (const a of legalIndices) {
            if (a < 2) continue;
            const [, raiseTo] = neuralActionToConcrete(a, table, legal);
            const risk = Math.max(1, raiseTo - seat.betThisStreet);
            const effRisk = Math.min(risk, maxOppStack + legal.callAmount);
            const oppCall = Math.max(0, effRisk - legal.callAmount);
            const isShove =
              raiseTo >= legal.maxRaiseTo - 1 || effRisk >= maxOppStack + legal.callAmount - 1;
            const sizeFactor = Math.min(1, oppCall / Math.max(1, table.pot * 1.25));
            const estFold = isShove ? baseFold : baseFold * sizeFactor * 0.5;
            const raiseReal = isShove
              ? 1.0
              : 0.74 + 0.26 * Math.max(0, Math.min(1, (eqVsCont - 0.44) / 0.14));
            const effEq = eqVsCont * raiseReal;
            const evRaiseNorm =
              (estFold * table.pot +
                (1 - estFold) * (effEq * (table.pot + effRisk + oppCall) - effRisk)) /
              potScale;
            qValues[a] = 0.15 * qValues[a] + 0.85 * evRaiseNorm;
          }
        } else if (facingOversizedIsoLimp) {
          const r = rangeCtx.rangeTopFrac;
          const t = Math.max(0, Math.min(1, (r - 0.3) / 0.25));
          const prior4Bet = 0.32 * (1 - t) + 0.16 * t;
          const priorFold = 0.14 * (1 - t) + 0.5 * t;
          const f3Conf = aggressor ? aggressor.foldTo3BetConfidence : 0;
          const fbConf = aggressor ? aggressor.fourBetConfidence : 0;
          const raw4Bet =
            aggressor && fbConf > 0
              ? (1 - fbConf) * prior4Bet + fbConf * aggressor.fourBetPct
              : prior4Bet;
          const rawFold =
            aggressor && f3Conf > 0
              ? (1 - f3Conf) * priorFold + f3Conf * aggressor.foldTo3BetPct
              : priorFold;
          const obs4Bet = Math.max(0.06, Math.min(0.85, raw4Bet));
          const obsFold = Math.max(0.05, Math.min(0.75, Math.min(rawFold, 1 - obs4Bet)));
          const fourBetFrac = Math.max(0.04, Math.min(r, r * Math.max(0.12, obs4Bet)));
          const contFrac = Math.max(fourBetFrac, Math.min(r, r * Math.max(0.18, 1 - obsFold)));
          const eqVs4Bet = estimateEquity(
            seat.holeCards,
            table.communityCards,
            activeOpps,
            60,
            this.rng,
            fourBetFrac,
            0
          );
          const eqVsCont = estimateEquity(
            seat.holeCards,
            table.communityCards,
            activeOpps,
            60,
            this.rng,
            contFrac,
            0
          );
          const potScale = Math.max(table.bigBlind * 3, table.pot + legal.callAmount);
          const effStackHero = Math.min(seat.stack, maxOppStack + legal.callAmount);
          const allInPot =
            table.pot + effStackHero + Math.max(0, effStackHero - legal.callAmount);
          const evContinue4B = eqVs4Bet * allInPot - effStackHero;
          for (const a of legalIndices) {
            if (a < 2) continue;
            const [, raiseTo] = neuralActionToConcrete(a, table, legal);
            const risk = Math.max(1, raiseTo - seat.betThisStreet);
            const effRisk = Math.min(risk, maxOppStack + legal.callAmount);
            const oppCall = Math.max(0, effRisk - legal.callAmount);
            const isShove =
              raiseTo >= legal.maxRaiseTo - 1 || effRisk >= maxOppStack + legal.callAmount - 1;
            const sizeFactor = Math.min(1, oppCall / Math.max(1, table.pot * 1.1));
            const pFold = isShove ? obsFold : obsFold * (0.45 + 0.55 * sizeFactor);
            const p4Bet = isShove ? 0 : obs4Bet * Math.min(1, 0.7 + 0.3 * sizeFactor);
            const pCall = Math.max(0, 1 - pFold - p4Bet);
            const evVs4Bet = Math.max(-effRisk, evContinue4B);
            const raiseReal = isShove
              ? 1.0
              : 0.78 + 0.22 * Math.max(0, Math.min(1, (eqVsCont - 0.44) / 0.14));
            const evVsCall =
              eqVsCont * raiseReal * (table.pot + effRisk + oppCall) - effRisk;
            const evRaiseNorm =
              (pFold * table.pot + p4Bet * evVs4Bet + pCall * evVsCall) / potScale;
            qValues[a] = 0.16 * qValues[a] + 0.84 * evRaiseNorm;
          }
        }
      }
    }

    let bestIdx = legalIndices[0];
    let bestQ = qValues[bestIdx];
    for (let i = 1; i < legalIndices.length; i++) {
      const idx = legalIndices[i];
      if (qValues[idx] > bestQ) {
        bestQ = qValues[idx];
        bestIdx = idx;
      }
    }

    if (temperature <= 1e-6) {
      return { actionIdx: bestIdx, legalIndices, qValues };
    }

    const margin = Math.max(0.05, temperature * 2.5);
    const weights: number[] = [];
    let total = 0;
    for (const idx of legalIndices) {
      const gap = bestQ - qValues[idx];
      if (gap > margin) {
        weights.push(0);
      } else {
        const w = Math.exp(-gap / temperature);
        weights.push(w);
        total += w;
      }
    }

    if (total <= 1e-12) {
      return { actionIdx: bestIdx, legalIndices, qValues };
    }

    const pick = this.rng.next() * total;
    let acc = 0;
    let chosenIdx = bestIdx;
    for (let i = 0; i < legalIndices.length; i++) {
      acc += weights[i];
      if (pick <= acc) {
        chosenIdx = legalIndices[i];
        break;
      }
    }

    return { actionIdx: chosenIdx, legalIndices, qValues };
  }

  act(table: PokerTable, seatIdx: number, tracker?: OpponentTracker): [string, number] {
    const seat = table.seats[seatIdx];
    if (!seat) return ["fold", 0];
    const legal = table.getLegalActions(seatIdx);
    const { actionIdx } = this.selectActionIndex(table, seatIdx, tracker, this.temperature);
    return neuralActionToConcrete(actionIdx, table, legal);
  }
}
