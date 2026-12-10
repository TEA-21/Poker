import fs from "node:fs";
import { PokerTable, Street } from "../engine/game";
import { Rng } from "../engine/rng";
import {
  ABSTRACT_ACTIONS,
  abstractToConcrete,
  buildInfosetKey,
  evaluateHeroHandState,
  legalAbstractIndices,
  positionBucket
} from "./abstraction";
import { TAGBot } from "./heuristicBot";
import { BaseBot } from "./interface";
import { OpponentTracker } from "./opponentModel";

interface CheckpointData {
  version?: number;
  policy?: Record<string, number[]>;
  visits?: Record<string, number>;
}

const checkpointCache = new Map<string, CheckpointData>();

export function clearCfrPolicyCache(): void {
  checkpointCache.clear();
}

function loadCheckpointCached(checkpointPath: string): CheckpointData {
  const existing = checkpointCache.get(checkpointPath);
  if (existing) return existing;
  try {
    if (!fs.existsSync(checkpointPath)) {
      return {};
    }
    const raw = fs.readFileSync(checkpointPath, "utf-8");
    const parsed = JSON.parse(raw) as CheckpointData;
    checkpointCache.set(checkpointPath, parsed);
    return parsed;
  } catch {
    return {};
  }
}

export class CFRBot implements BaseBot {
  public readonly name = "CFRBot";
  private rollouts: number;
  private rng: Rng;
  private policy: Record<string, number[]>;
  private visits: Record<string, number>;
  private fallback: TAGBot;

  constructor(checkpointPath?: string | null, rollouts = 80, seed?: number) {
    this.rollouts = rollouts;
    this.rng = new Rng(seed);
    this.fallback = new TAGBot(rollouts, seed);
    const data = checkpointPath ? loadCheckpointCached(checkpointPath) : {};
    this.policy = data.version === 4 ? data.policy ?? {} : {};
    this.visits = data.version === 4 ? data.visits ?? {} : {};
  }

  reseedForHand(seed: number): void {
    this.rng.reseed(seed);
    this.fallback.reseedForHand(seed + 17);
  }

  act(table: PokerTable, seatIdx: number, tracker?: OpponentTracker): [string, number] {
    const seat = table.seats[seatIdx];
    if (!seat) return ["fold", 0];

    const legal = table.getLegalActions(seatIdx);
    const aggressor = tracker?.getAggressorProfile(table, seatIdx) ?? null;
    const [key, eq, draw, rangeCtx] = buildInfosetKey(
      table,
      seatIdx,
      this.rollouts,
      this.rng,
      aggressor
    );
    const probs = this.policy[key];
    const visitCount = this.visits[key] ?? 0;

    if (!probs || probs.length !== ABSTRACT_ACTIONS.length || visitCount < 35) {
      return this.fallback.act(table, seatIdx, tracker);
    }

    const toCall = legal.callAmount;
    const potOdds = toCall / Math.max(1, table.pot + toCall);
    const isBb = seatIdx === table.bbSeat;
    const callBb = toCall / Math.max(1, table.bigBlind);
    const pos = positionBucket(table, seatIdx);

    if (table.street === Street.PREFLOP && !legal.canCheck && toCall > 0) {
      const bbCheapSteal = isBb && table.raisesThisStreet === 1 && callBb <= 3.5;
      const trashFloor = bbCheapSteal ? 0.52 : pos === 0 ? 0.62 : pos === 1 ? 0.58 : 0.54;
      if (eq < trashFloor) {
        return ["fold", 0];
      }
      if (table.raisesThisStreet >= 2) {
        const manic =
          aggressor !== null &&
          ((aggressor.threeBetConfidence >= 0.25 && aggressor.threeBetPct > 0.16) ||
            (aggressor.confidence >= 0.35 && aggressor.pfr > 0.38));
        if (
          legal.canRaise &&
          table.raisesThisStreet === 2 &&
          (eq >= (manic ? 0.7 : 0.75) ||
            (pos === 2 && eq >= 0.65 && this.rng.next() < (manic ? 0.35 : 0.2)))
        ) {
          const fourBetTo = Math.trunc(table.currentBet * 2.45);
          return ["raise", Math.max(legal.minRaiseTo, Math.min(legal.maxRaiseTo, fourBetTo))];
        }
        const defendFloor = manic ? 0.56 : pos === 2 ? 0.59 : 0.63;
        if (eq < defendFloor) {
          return ["fold", 0];
        }
        if (callBb <= 16 && eq >= defendFloor) {
          return ["call", 0];
        }
      }
    }

    const validIndices = legalAbstractIndices(legal, table, seatIdx);
    const weights = validIndices.map((idx) => Math.max(0, probs[idx] ?? 0));

    const tendencies = tracker?.getActiveOpponentTendencies(table, seatIdx);
    const villainManiac =
      aggressor !== null &&
      aggressor.confidence >= 0.3 &&
      (aggressor.pfr > 0.38 || aggressor.af > 2.4 || aggressor.threeBetPct > 0.18);
    const villainFolds3Bet =
      aggressor !== null &&
      aggressor.foldTo3BetConfidence >= 0.25 &&
      aggressor.foldTo3BetPct > 0.6;

    if (villainManiac && aggressor) {
      const conf = aggressor.confidence;
      for (let i = 0; i < validIndices.length; i++) {
        const aIdx = validIndices[i];
        if (table.street === Street.PREFLOP) {
          if (aIdx === 1 && eq >= 0.56) weights[i] *= 1 + 0.5 * conf;
          if ((aIdx === 2 || aIdx === 3) && eq >= 0.66) weights[i] *= 1 + 0.85 * conf;
          if (aIdx === 0 && eq >= 0.62) weights[i] *= Math.max(0.1, 1 - 0.75 * conf);
        } else {
          if (aIdx === 1 && eq >= 0.38) weights[i] *= 1 + 0.6 * conf;
          if ((aIdx === 2 || aIdx === 3) && eq >= 0.58) weights[i] *= 1 + 0.55 * conf;
          if ((aIdx === 2 || aIdx === 3 || aIdx === 4) && eq < 0.35 && draw.drawFlag === 0) {
            weights[i] *= Math.max(0.08, 1 - 0.7 * conf);
          }
        }
      }
    } else if (tendencies && tendencies.sampleConfidence > 0.25) {
      const conf = tendencies.sampleConfidence;
      const isLoose = tendencies.avgVpip > 0.38;
      const isTight = tendencies.avgVpip < 0.24;
      const isManiac = tendencies.avgAggression > 1.9;

      for (let i = 0; i < validIndices.length; i++) {
        const aIdx = validIndices[i];
        if (isLoose || isManiac) {
          if (aIdx === 1 && eq >= 0.45) weights[i] *= 1 + 0.35 * conf;
          if ((aIdx === 2 || aIdx === 3) && eq >= 0.62) weights[i] *= 1 + 0.4 * conf;
          if ((aIdx === 2 || aIdx === 3) && eq < 0.35 && draw.drawFlag === 0) {
            weights[i] *= 1 - 0.45 * conf;
          }
        } else if (isTight) {
          if ((aIdx === 2 || aIdx === 3) && (eq >= 0.55 || draw.drawFlag === 1)) {
            weights[i] *= 1 + 0.3 * conf;
          }
          if (aIdx === 0 && table.street !== Street.PREFLOP && eq < 0.42 && draw.drawFlag === 0) {
            weights[i] *= 1 + 0.35 * conf;
          }
        }
      }
    }

    if (
      table.street === Street.PREFLOP &&
      table.raisesThisStreet === 1 &&
      villainFolds3Bet &&
      eq >= 0.58
    ) {
      for (let i = 0; i < validIndices.length; i++) {
        if (validIndices[i] === 2 || validIndices[i] === 3) {
          weights[i] *= 1.45;
        }
      }
    }

    if (table.street !== Street.PREFLOP) {
      const handState = evaluateHeroHandState(seat.holeCards, table.communityCards);
      const lateStreet = table.street === Street.TURN || table.street === Street.RIVER;
      const pureAir = handState.effectiveCategory === 0 && draw.drawFlag === 0;
      const spr = seat.stack / Math.max(1, table.pot);
      const implied = draw.drawFlag === 1 ? 0.08 : draw.hasGutshot ? 0.03 : 0;
      const maniacDiscount = villainManiac && handState.effectiveCategory >= 1 ? 0.07 : 0;

      if (!legal.canCheck && eq + implied + maniacDiscount < potOdds - 0.01) {
        for (let i = 0; i < validIndices.length; i++) {
          const aIdx = validIndices[i];
          if (aIdx === 4) weights[i] = 0;
          if (aIdx === 1) weights[i] *= lateStreet ? 0.08 : 0.2;
          if (aIdx === 2 || aIdx === 3) {
            weights[i] *= table.street === Street.RIVER || draw.drawFlag === 0 ? 0.05 : 0.4;
          }
          if (aIdx === 0) weights[i] = Math.max(weights[i], 0.45);
        }
      }

      if (lateStreet && pureAir) {
        for (let i = 0; i < validIndices.length; i++) {
          const aIdx = validIndices[i];
          if (aIdx === 4) weights[i] = 0;
          if ((aIdx === 2 || aIdx === 3) && (!legal.canCheck || rangeCtx.potType === 2 || spr < 3.5)) {
            weights[i] *= 0.1;
          }
          if (aIdx === 1 && !legal.canCheck && toCall >= table.pot * 0.35 && eq < potOdds + 0.04) {
            weights[i] = 0;
          }
        }
      }

      if (
        lateStreet &&
        (draw.boardPaired || draw.boardMonotone) &&
        handState.effectiveCategory <= 1 &&
        !handState.hasTopPairOrBetter
      ) {
        for (let i = 0; i < validIndices.length; i++) {
          if (validIndices[i] === 4) weights[i] = 0;
          if ((validIndices[i] === 2 || validIndices[i] === 3) && !legal.canCheck) {
            weights[i] *= 0.12;
          }
        }
      }

      if (legal.canCheck && lateStreet && eq < 0.35 && draw.drawFlag === 0) {
        for (let i = 0; i < validIndices.length; i++) {
          if (validIndices[i] === 4) weights[i] = 0;
          if (validIndices[i] === 3) weights[i] *= 0.2;
        }
      }

      if (!legal.canCheck && eq >= potOdds + 0.14) {
        for (let i = 0; i < validIndices.length; i++) {
          if (validIndices[i] === 0) weights[i] = 0;
        }
      }
    }

    const maxWeight = Math.max(...weights);
    if (maxWeight >= 0.22) {
      for (let i = 0; i < weights.length; i++) {
        if (weights[i] < 0.1) weights[i] = 0;
      }
    }

    const total = weights.reduce((acc, w) => acc + w, 0);
    if (total <= 1e-9) {
      return this.fallback.act(table, seatIdx, tracker);
    }

    const pick = this.rng.next() * total;
    let acc = 0;
    let chosenIdx = validIndices[validIndices.length - 1];
    for (let i = 0; i < validIndices.length; i++) {
      acc += weights[i];
      if (pick <= acc) {
        chosenIdx = validIndices[i];
        break;
      }
    }

    return abstractToConcrete(chosenIdx, table, seatIdx, legal);
  }
}
