import { PokerTable, Street } from "../engine/game";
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

export class TAGBot implements BaseBot {
  public readonly name = "TAGBot";
  private rollouts: number;
  private rng: Rng;

  constructor(rollouts = 80, seed?: number) {
    this.rollouts = rollouts;
    this.rng = new Rng(seed);
  }

  reseedForHand(seed: number): void {
    this.rng.reseed(seed);
  }

  act(table: PokerTable, seatIdx: number, tracker?: OpponentTracker): [string, number] {
    const seat = table.seats[seatIdx];
    if (!seat) return ["fold", 0];

    const legal = table.getLegalActions(seatIdx);
    let opponents = 0;
    for (const s of table.seats) {
      if (s !== null && s.seatIdx !== seatIdx && s.inHand && !s.folded) {
        opponents += 1;
      }
    }

    const pos = positionBucket(table, seatIdx);
    const toCall = legal.callAmount;
    const potOdds = toCall / Math.max(1, table.pot + toCall);
    const tendencies = tracker?.getActiveOpponentTendencies(table, seatIdx);
    const aggressor = tracker?.getAggressorProfile(table, seatIdx) ?? null;
    const looseTable =
      tendencies && tendencies.sampleConfidence > 0.3 ? tendencies.avgVpip - 0.3 : 0;
    const aggTable =
      tendencies && tendencies.sampleConfidence > 0.3 ? tendencies.avgAggression - 1.2 : 0;

    if (table.street === Street.PREFLOP) {
      const hu = preflopStrength(seat.holeCards);
      const isBb = seatIdx === table.bbSeat;
      const callBb = toCall / Math.max(1, table.bigBlind);
      const aggConf = aggressor ? aggressor.confidence : 0;
      const heavyStealer =
        aggressor !== null && aggConf >= 0.3 && (aggressor.stealPct > 0.48 || aggressor.pfr > 0.34);
      const hyperAgg =
        aggressor !== null && aggConf >= 0.35 && (aggressor.pfr > 0.42 || aggressor.stealPct > 0.58);
      const manic3Bettor =
        aggressor !== null &&
        ((aggressor.threeBetConfidence >= 0.25 && aggressor.threeBetPct > 0.17) || hyperAgg);
      const foldsTo3Bet =
        aggressor !== null &&
        aggressor.foldTo3BetConfidence >= 0.25 &&
        aggressor.foldTo3BetPct > 0.6;

      const openThreshold =
        0.655 - 0.045 * pos - Math.max(-0.02, Math.min(0.02, -looseTable * 0.08));
      let threebetThreshold = 0.695 - 0.025 * pos;
      if (hyperAgg) threebetThreshold -= 0.075;
      else if (heavyStealer) threebetThreshold -= 0.04;
      if (foldsTo3Bet) threebetThreshold -= 0.03;
      const fourbetThreshold = manic3Bettor ? 0.69 : 0.78;

      if (legal.canRaise) {
        if (table.raisesThisStreet === 0 && hu >= openThreshold) {
          const size = Math.trunc(table.bigBlind * (pos === 2 ? 2.5 : 2.8));
          return ["raise", Math.max(legal.minRaiseTo, Math.min(legal.maxRaiseTo, size))];
        }
        if (table.raisesThisStreet === 1 && hu >= threebetThreshold) {
          const mult = isBb || pos === 0 ? 3.3 : 2.9;
          const size = Math.trunc(table.currentBet * mult);
          return ["raise", Math.max(legal.minRaiseTo, Math.min(legal.maxRaiseTo, size))];
        }
        if (
          table.raisesThisStreet === 1 &&
          (isBb || pos === 2) &&
          heavyStealer &&
          hu >= 0.59 &&
          this.rng.next() < (hyperAgg ? 0.45 : 0.24)
        ) {
          const size = Math.trunc(table.currentBet * 3.1);
          return ["raise", Math.max(legal.minRaiseTo, Math.min(legal.maxRaiseTo, size))];
        }
        if (table.raisesThisStreet >= 2 && table.raisesThisStreet < 4 && hu >= fourbetThreshold) {
          const size = Math.trunc(table.currentBet * 2.45);
          return ["raise", Math.max(legal.minRaiseTo, Math.min(legal.maxRaiseTo, size))];
        }
      }

      if (legal.canCheck) return ["check", 0];

      if (isBb && table.raisesThisStreet === 1 && callBb <= 3.5) {
        const bbThreshold = 0.54 + 0.025 * Math.max(0, callBb - 1.5) - (heavyStealer ? 0.03 : 0);
        if (hu >= bbThreshold) return ["call", 0];
      }

      if (table.raisesThisStreet >= 2) {
        const defend3Bet = (pos === 2 ? 0.63 : 0.67) - (manic3Bettor ? 0.06 : 0);
        if (hu >= defend3Bet && callBb <= 16) return ["call", 0];
        if (hu >= (manic3Bettor ? 0.71 : 0.78)) return ["call", 0];
        return ["fold", 0];
      }

      const callCap = hu >= 0.72 ? table.bigBlind * 14 : table.bigBlind * 3.4;
      if (hu >= openThreshold + 0.01 && toCall <= callCap) return ["call", 0];
      if (hu >= 0.78) return ["call", 0];
      return ["fold", 0];
    }

    const rangeCtx = estimateRangeContext(table, seatIdx, aggressor);
    const eq = estimateEquity(
      seat.holeCards,
      table.communityCards,
      opponents,
      this.rollouts,
      this.rng,
      rangeCtx.rangeTopFrac,
      rangeCtx.postflopFilter
    );
    const draw = analyzeDrawAndTexture(seat.holeCards, table.communityCards);
    const handState = evaluateHeroHandState(seat.holeCards, table.communityCards);
    const isPfa = table.preflopAggressorSeat === seatIdx;
    const effEq = eq + 0.02 * pos + draw.drawEquityBonus * 0.45 + (isPfa ? 0.025 : 0);
    const wetScale = draw.boardMonotone ? 0.7 : draw.boardPaired ? 0.42 : 0.58;
    const spr = seat.stack / Math.max(1, table.pot);
    const villainManiac =
      aggressor !== null &&
      aggressor.confidence >= 0.35 &&
      (aggressor.af > 2.4 || aggressor.pfr > 0.4);

    if (legal.canCheck) {
      if (legal.canRaise) {
        if (effEq >= 0.61 && (handState.effectiveCategory >= 1 || table.street !== Street.RIVER)) {
          const bet = Math.trunc(table.pot * (this.rng.next() < 0.7 ? wetScale : wetScale + 0.2));
          return ["raise", Math.max(legal.minRaiseTo, Math.min(legal.maxRaiseTo, bet))];
        }
        if (isPfa && table.street === Street.FLOP && opponents <= 2) {
          const cbetFreq = draw.boardPaired ? 0.74 : draw.boardMonotone ? 0.5 : 0.66;
          if ((eq >= 0.34 || draw.drawFlag === 1) && this.rng.next() < cbetFreq) {
            const cbetSize = Math.trunc(table.pot * (draw.boardPaired ? 0.36 : 0.48));
            return ["raise", Math.max(legal.minRaiseTo, Math.min(legal.maxRaiseTo, cbetSize))];
          }
        }
        if (draw.drawFlag === 1 && (pos >= 1 || isPfa || this.rng.next() < 0.5)) {
          const bet = Math.trunc(table.pot * 0.55);
          return ["raise", Math.max(legal.minRaiseTo, Math.min(legal.maxRaiseTo, bet))];
        }
        if (
          table.street === Street.RIVER &&
          opponents === 1 &&
          handState.effectiveCategory === 0 &&
          (isPfa || pos === 2) &&
          !villainManiac &&
          this.rng.next() < 0.23
        ) {
          const bet = Math.trunc(table.pot * (this.rng.next() < 0.55 ? 0.68 : 0.92));
          return ["raise", Math.max(legal.minRaiseTo, Math.min(legal.maxRaiseTo, bet))];
        }
        if (
          table.street !== Street.RIVER &&
          effEq < 0.28 &&
          pos === 2 &&
          looseTable < 0.12 &&
          !villainManiac &&
          this.rng.next() < 0.14
        ) {
          const bet = Math.trunc(table.pot * 0.45);
          return ["raise", Math.max(legal.minRaiseTo, Math.min(legal.maxRaiseTo, bet))];
        }
      }
      return ["check", 0];
    }

    const lateStreet = table.street === Street.TURN || table.street === Street.RIVER;
    const dangerousBoard = draw.boardPaired || draw.boardMonotone;
    const valueRaiseThresh = villainManiac ? 0.66 : 0.76;
    const canValueRaise =
      legal.canRaise &&
      table.raisesThisStreet < 2 &&
      effEq >= valueRaiseThresh &&
      (handState.effectiveCategory >= 2 ||
        ((!lateStreet || villainManiac) && handState.hasTopPairOrBetter)) &&
      !(lateStreet && dangerousBoard && handState.effectiveCategory <= 1 && spr > 2.5);

    if (canValueRaise) {
      const raiseTo = table.currentBet + Math.trunc((table.pot + toCall) * 0.72);
      return ["raise", Math.max(legal.minRaiseTo, Math.min(legal.maxRaiseTo, raiseTo))];
    }

    if (
      legal.canRaise &&
      villainManiac &&
      table.street === Street.FLOP &&
      table.raisesThisStreet === 1 &&
      (draw.drawFlag === 1 || (handState.effectiveCategory >= 1 && this.rng.next() < 0.35))
    ) {
      const raiseTo = table.currentBet + Math.trunc((table.pot + toCall) * 0.75);
      return ["raise", Math.max(legal.minRaiseTo, Math.min(legal.maxRaiseTo, raiseTo))];
    }

    if (
      lateStreet &&
      handState.effectiveCategory === 0 &&
      draw.drawFlag === 0 &&
      toCall >= table.pot * 0.35 &&
      !villainManiac
    ) {
      return ["fold", 0];
    }

    const bluffCallDiscount = villainManiac
      ? handState.effectiveCategory >= 1
        ? -0.09
        : -0.04
      : aggTable > 0.4
        ? -0.035
        : 0;
    const impliedBonus = draw.drawFlag === 1 ? 0.07 : draw.hasGutshot ? 0.03 : 0;
    const pairPenalty =
      lateStreet &&
      (rangeCtx.potType === 2 || dangerousBoard) &&
      handState.effectiveCategory <= 1 &&
      !handState.hasTopPairOrBetter &&
      toCall >= table.pot * 0.65 &&
      !villainManiac
        ? 0.06
        : 0;
    const weakAirPenalty =
      handState.effectiveCategory === 0 && draw.drawFlag === 0 && toCall >= table.pot * 0.35 && !villainManiac
        ? 0.06
        : 0;
    if (eq + impliedBonus >= potOdds + 0.045 + pairPenalty + weakAirPenalty + bluffCallDiscount) {
      return ["call", 0];
    }

    if (
      legal.canRaise &&
      draw.drawFlag === 1 &&
      table.street !== Street.RIVER &&
      table.raisesThisStreet === 1 &&
      seat.stack > toCall * 2 &&
      this.rng.next() < 0.24
    ) {
      const raiseTo = table.currentBet + Math.trunc((table.pot + toCall) * 0.65);
      return ["raise", Math.max(legal.minRaiseTo, Math.min(legal.maxRaiseTo, raiseTo))];
    }

    return ["fold", 0];
  }
}

export class LAGBot implements BaseBot {
  public readonly name = "LAGBot";
  private rollouts: number;
  private rng: Rng;

  constructor(rollouts = 60, seed?: number) {
    this.rollouts = rollouts;
    this.rng = new Rng(seed);
  }

  reseedForHand(seed: number): void {
    this.rng.reseed(seed);
  }

  act(table: PokerTable, seatIdx: number, tracker?: OpponentTracker): [string, number] {
    const seat = table.seats[seatIdx];
    if (!seat) return ["fold", 0];

    const legal = table.getLegalActions(seatIdx);
    let opponents = 0;
    for (const s of table.seats) {
      if (s !== null && s.seatIdx !== seatIdx && s.inHand && !s.folded) {
        opponents += 1;
      }
    }

    const pos = positionBucket(table, seatIdx);
    const toCall = legal.callAmount;
    const potOdds = toCall / Math.max(1, table.pot + toCall);
    const tendencies = tracker?.getActiveOpponentTendencies(table, seatIdx);
    const aggressor = tracker?.getAggressorProfile(table, seatIdx) ?? null;
    const tightTable =
      tendencies && tendencies.sampleConfidence > 0.3 && tendencies.avgVpip < 0.26;

    if (table.street === Street.PREFLOP) {
      const hu = preflopStrength(seat.holeCards);
      const isBb = seatIdx === table.bbSeat;
      const callBb = toCall / Math.max(1, table.bigBlind);
      const aggConf = aggressor ? aggressor.confidence : 0;
      const heavyStealer =
        aggressor !== null && aggConf >= 0.3 && (aggressor.stealPct > 0.45 || aggressor.pfr > 0.32);
      const hyperAgg =
        aggressor !== null && aggConf >= 0.35 && (aggressor.pfr > 0.4 || aggressor.stealPct > 0.56);
      const manic3Bettor =
        aggressor !== null &&
        ((aggressor.threeBetConfidence >= 0.25 && aggressor.threeBetPct > 0.16) || hyperAgg);
      const foldsTo3Bet =
        aggressor !== null &&
        aggressor.foldTo3BetConfidence >= 0.25 &&
        aggressor.foldTo3BetPct > 0.58;

      const openThreshold = (pos === 0 ? 0.64 : pos === 1 ? 0.585 : 0.53) - (tightTable ? 0.02 : 0);
      let threebetThreshold = 0.685 - 0.025 * pos;
      if (hyperAgg) threebetThreshold -= 0.075;
      else if (heavyStealer) threebetThreshold -= 0.04;
      if (foldsTo3Bet) threebetThreshold -= 0.035;

      if (legal.canRaise) {
        if (table.raisesThisStreet === 0 && hu >= openThreshold) {
          const size = Math.trunc(table.bigBlind * (pos === 2 ? 2.4 : 2.7));
          return ["raise", Math.max(legal.minRaiseTo, Math.min(legal.maxRaiseTo, size))];
        }
        if (
          table.raisesThisStreet === 1 &&
          (hu >= threebetThreshold ||
            ((pos === 2 || isBb) &&
              hu >= 0.58 &&
              this.rng.next() < (hyperAgg ? 0.4 : heavyStealer ? 0.28 : 0.18)))
        ) {
          const size = Math.trunc(table.currentBet * (isBb ? 3.2 : 2.9));
          return ["raise", Math.max(legal.minRaiseTo, Math.min(legal.maxRaiseTo, size))];
        }
        if (table.raisesThisStreet === 2) {
          const value4Bet = manic3Bettor ? 0.68 : 0.77;
          const bluff4Bet = manic3Bettor && hu >= 0.58 && hu <= 0.64 && this.rng.next() < 0.22;
          if (hu >= value4Bet || bluff4Bet) {
            const size = Math.trunc(table.currentBet * 2.45);
            return ["raise", Math.max(legal.minRaiseTo, Math.min(legal.maxRaiseTo, size))];
          }
        }
      }

      if (legal.canCheck) return ["check", 0];

      if (isBb && table.raisesThisStreet === 1 && callBb <= 3.6) {
        const bbThreshold = 0.52 + 0.025 * Math.max(0, callBb - 1.5) - (heavyStealer ? 0.03 : 0);
        if (hu >= bbThreshold) return ["call", 0];
      }

      if (table.raisesThisStreet >= 2) {
        const defend3Bet = (pos === 2 ? 0.59 : 0.64) - (manic3Bettor ? 0.055 : 0);
        if (hu >= defend3Bet && callBb <= 16) return ["call", 0];
        if (hu >= (manic3Bettor ? 0.7 : 0.77)) return ["call", 0];
        return ["fold", 0];
      }

      if (hu >= openThreshold + 0.005 && toCall <= table.bigBlind * 3.6) return ["call", 0];
      if (hu >= 0.71 && toCall <= table.bigBlind * 14) return ["call", 0];
      if (hu >= 0.77) return ["call", 0];
      return ["fold", 0];
    }

    const rangeCtx = estimateRangeContext(table, seatIdx, aggressor);
    const eq = estimateEquity(
      seat.holeCards,
      table.communityCards,
      opponents,
      this.rollouts,
      this.rng,
      rangeCtx.rangeTopFrac,
      rangeCtx.postflopFilter
    );
    const draw = analyzeDrawAndTexture(seat.holeCards, table.communityCards);
    const handState = evaluateHeroHandState(seat.holeCards, table.communityCards);
    const isPfa = table.preflopAggressorSeat === seatIdx;
    const effEq = eq + 0.03 * pos + draw.drawEquityBonus * 0.5 + (isPfa ? 0.035 : 0);
    const lateStreet = table.street === Street.TURN || table.street === Street.RIVER;
    const villainManiac =
      aggressor !== null &&
      aggressor.confidence >= 0.35 &&
      (aggressor.af > 2.4 || aggressor.pfr > 0.4);

    if (legal.canCheck) {
      if (legal.canRaise) {
        if (effEq >= 0.57 && (handState.effectiveCategory >= 1 || table.street !== Street.RIVER)) {
          const mult = this.rng.next() < 0.55 ? 0.62 : 0.82;
          const bet = Math.trunc(table.pot * mult);
          return ["raise", Math.max(legal.minRaiseTo, Math.min(legal.maxRaiseTo, bet))];
        }
        if (
          isPfa &&
          table.street === Street.FLOP &&
          (opponents === 1 ? this.rng.next() < 0.68 : opponents === 2 && (eq >= 0.42 || draw.drawFlag === 1) && this.rng.next() < 0.48)
        ) {
          const cbetMult = draw.boardPaired ? 0.38 : 0.52;
          const bet = Math.trunc(table.pot * cbetMult);
          return ["raise", Math.max(legal.minRaiseTo, Math.min(legal.maxRaiseTo, bet))];
        }
        if (
          isPfa &&
          table.street === Street.TURN &&
          opponents === 1 &&
          (draw.drawFlag === 1 || eq >= 0.42) &&
          this.rng.next() < 0.44
        ) {
          const bet = Math.trunc(table.pot * 0.64);
          return ["raise", Math.max(legal.minRaiseTo, Math.min(legal.maxRaiseTo, bet))];
        }
        if (
          table.street === Street.RIVER &&
          opponents === 1 &&
          handState.effectiveCategory === 0 &&
          (isPfa || pos === 2) &&
          !villainManiac &&
          this.rng.next() < 0.28
        ) {
          const bet = Math.trunc(table.pot * (this.rng.next() < 0.5 ? 0.7 : 0.95));
          return ["raise", Math.max(legal.minRaiseTo, Math.min(legal.maxRaiseTo, bet))];
        }
        if (
          table.street !== Street.RIVER &&
          opponents === 1 &&
          (draw.drawFlag === 1 || (pos === 2 && !villainManiac && this.rng.next() < (tightTable ? 0.28 : 0.18)))
        ) {
          const bet = Math.trunc(table.pot * 0.55);
          return ["raise", Math.max(legal.minRaiseTo, Math.min(legal.maxRaiseTo, bet))];
        }
      }
      return ["check", 0];
    }

    if (legal.canRaise && table.raisesThisStreet < 2) {
      const dangerousBoard = draw.boardPaired || draw.boardMonotone;
      const valueRaiseThresh = villainManiac ? 0.64 : 0.72;
      if (
        effEq >= valueRaiseThresh &&
        (handState.effectiveCategory >= 2 ||
          ((!lateStreet || villainManiac) && handState.hasTopPairOrBetter)) &&
        !(lateStreet && dangerousBoard && handState.effectiveCategory <= 1)
      ) {
        const target = table.currentBet + Math.trunc((table.pot + toCall) * 0.75);
        return ["raise", Math.max(legal.minRaiseTo, Math.min(legal.maxRaiseTo, target))];
      }
      if (
        villainManiac &&
        table.street === Street.FLOP &&
        table.raisesThisStreet === 1 &&
        (draw.drawFlag === 1 || (handState.effectiveCategory >= 1 && this.rng.next() < 0.42))
      ) {
        const target = table.currentBet + Math.trunc((table.pot + toCall) * 0.72);
        return ["raise", Math.max(legal.minRaiseTo, Math.min(legal.maxRaiseTo, target))];
      }
      if (draw.drawFlag === 1 && table.street !== Street.RIVER && this.rng.next() < 0.28) {
        const target = table.currentBet + Math.trunc((table.pot + toCall) * 0.66);
        return ["raise", Math.max(legal.minRaiseTo, Math.min(legal.maxRaiseTo, target))];
      }
    }

    if (
      lateStreet &&
      handState.effectiveCategory === 0 &&
      draw.drawFlag === 0 &&
      toCall >= table.pot * 0.3 &&
      !villainManiac
    ) {
      return ["fold", 0];
    }

    const implied = draw.drawFlag === 1 ? 0.08 : draw.hasGutshot ? 0.03 : 0;
    const bluffDiscount = villainManiac
      ? handState.effectiveCategory >= 1
        ? -0.09
        : -0.04
      : 0;
    const weakPenalty =
      handState.effectiveCategory === 0 && draw.drawFlag === 0 && toCall >= table.pot * 0.35 && !villainManiac
        ? 0.05
        : 0;
    if (eq + implied >= potOdds + 0.035 + weakPenalty + bluffDiscount) {
      return ["call", 0];
    }
    return ["fold", 0];
  }
}

export class RandomBot implements BaseBot {
  public readonly name = "RandomBot";
  private rng: Rng;

  constructor(seed?: number) {
    this.rng = new Rng(seed);
  }

  reseedForHand(seed: number): void {
    this.rng.reseed(seed);
  }

  act(table: PokerTable, seatIdx: number): [string, number] {
    const legal = table.getLegalActions(seatIdx);
    const choices: Array<[string, number]> = [];
    if (legal.canFold && !legal.canCheck) {
      choices.push(["fold", 0]);
    }
    if (legal.canCheck) {
      choices.push(["check", 0]);
    } else if (legal.callAmount > 0) {
      choices.push(["call", 0]);
    }
    if (legal.canRaise) {
      const cap = Math.min(legal.maxRaiseTo, legal.minRaiseTo + table.pot + table.bigBlind);
      const amt = this.rng.nextInt(legal.minRaiseTo, cap);
      choices.push(["raise", amt]);
    }
    return choices.length > 0 ? this.rng.choice(choices) : ["fold", 0];
  }
}
