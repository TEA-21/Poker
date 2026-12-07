import { cardRank, cardSuit, evaluateHand } from "../engine/cards";
import { LegalActions, PokerTable, Street } from "../engine/game";
import { Rng } from "../engine/rng";
import { OpponentProfile } from "./opponentModel";

export const ABSTRACT_ACTIONS = ["fold", "call", "bet_half", "bet_pot", "all_in"] as const;

export interface DrawInfo {
  hasFlushDraw: boolean;
  hasOesd: boolean;
  hasGutshot: boolean;
  drawFlag: number;
  drawEquityBonus: number;
  boardPaired: boolean;
  boardMonotone: boolean;
  boardFourFlush: boolean;
  boardFourStraight: boolean;
}

export interface RangeContext {
  potType: number;
  rangeTopFrac: number;
  postflopFilter: number;
  oppPostflopBets: number;
}

export interface HeroHandState {
  score: number;
  rawCategory: number;
  effectiveCategory: number;
  isBoardPairOnly: boolean;
  hasTopPairOrBetter: boolean;
}

function computePreflopStrength(c1: number, c2: number): number {
  const r1 = cardRank(c1);
  const r2 = cardRank(c2);
  const s1 = cardSuit(c1);
  const s2 = cardSuit(c2);
  const high = r1 >= r2 ? r1 : r2;
  const low = r1 >= r2 ? r2 : r1;
  const suited = s1 === s2;

  if (high === low) {
    return 0.51 + (high - 2) * (0.34 / 12.0);
  }

  const highVal = (high - 2) / 12.0;
  const lowVal = (low - 2) / 12.0;
  const gap = high - low - 1;
  let connectedBonus = 0;
  if (gap === 0) connectedBonus = 0.055;
  else if (gap === 1) connectedBonus = 0.032;
  else if (gap === 2) connectedBonus = 0.014;
  else if (high === 14 && low <= 5) connectedBonus = 0.025;

  const suitedBonus = suited ? 0.048 : 0.0;
  const broadwayBonus = high >= 12 && low >= 10 ? 0.035 : 0.0;
  const raw = 0.28 + 0.26 * highVal + 0.12 * lowVal + connectedBonus + suitedBonus + broadwayBonus;
  return Math.max(0.28, Math.min(0.79, raw));
}

const PREFLOP_PAIR_STRENGTH = new Float32Array(52 * 52);
const SORTED_PAIR_STRENGTHS: number[] = [];

for (let a = 0; a < 52; a++) {
  for (let b = a + 1; b < 52; b++) {
    const val = computePreflopStrength(a, b);
    PREFLOP_PAIR_STRENGTH[a * 52 + b] = val;
    PREFLOP_PAIR_STRENGTH[b * 52 + a] = val;
    SORTED_PAIR_STRENGTHS.push(val);
  }
}
SORTED_PAIR_STRENGTHS.sort((x, y) => x - y);

export function preflopStrength(holeCards: readonly number[]): number {
  return PREFLOP_PAIR_STRENGTH[holeCards[0] * 52 + holeCards[1]];
}

export function strengthThresholdForTopFrac(topFrac: number): number {
  if (topFrac >= 0.99) return 0;
  const clamped = Math.max(0.03, Math.min(0.99, topFrac));
  const idx = Math.floor((1 - clamped) * (SORTED_PAIR_STRENGTHS.length - 1));
  return SORTED_PAIR_STRENGTHS[idx];
}

export function evaluateHeroHandState(
  holeCards: readonly number[],
  communityCards: readonly number[]
): HeroHandState {
  if (communityCards.length < 3) {
    return {
      score: 0,
      rawCategory: 0,
      effectiveCategory: 0,
      isBoardPairOnly: false,
      hasTopPairOrBetter: false
    };
  }
  const score = evaluateHand([...holeCards, ...communityCards]);
  const rawCategory = score >> 20;
  const hr1 = cardRank(holeCards[0]);
  const hr2 = cardRank(holeCards[1]);
  const pocketPair = hr1 === hr2;

  let maxBoardRank = 0;
  let holeMatchesBoard = false;
  let matchesTopBoard = false;
  for (const c of communityCards) {
    const br = cardRank(c);
    if (br > maxBoardRank) maxBoardRank = br;
  }
  for (const c of communityCards) {
    const br = cardRank(c);
    if (br === hr1 || br === hr2) {
      holeMatchesBoard = true;
      if (br === maxBoardRank) matchesTopBoard = true;
    }
  }

  const isBoardPairOnly = rawCategory === 1 && !pocketPair && !holeMatchesBoard;
  const effectiveCategory = isBoardPairOnly ? 0 : rawCategory;
  const hasTopPairOrBetter =
    effectiveCategory >= 2 ||
    (effectiveCategory === 1 && (matchesTopBoard || (pocketPair && hr1 >= maxBoardRank)));

  return {
    score,
    rawCategory,
    effectiveCategory,
    isBoardPairOnly,
    hasTopPairOrBetter
  };
}

export function estimateRangeContext(
  table: PokerTable,
  seatIdx: number,
  aggressor?: OpponentProfile | null
): RangeContext {
  let preflopRaises = 0;
  let oppPostflopBets = 0;
  let sawPreflopCallBeforeRaise = false;
  for (const [st, sIdx, act] of table.actionHistory) {
    if (st === Street.PREFLOP) {
      if (act === "call" && preflopRaises === 0) {
        sawPreflopCallBeforeRaise = true;
      } else if (act === "raise" || act === "bet") {
        preflopRaises += 1;
      }
    } else if ((act === "raise" || act === "bet") && sIdx !== seatIdx) {
      oppPostflopBets += 1;
    }
  }

  const potType = preflopRaises === 0 ? 0 : preflopRaises === 1 ? 1 : 2;
  let rangeTopFrac =
    preflopRaises === 0 ? 0.78 : preflopRaises === 1 ? 0.44 : preflopRaises === 2 ? 0.22 : 0.13;

  const seat = table.seats[seatIdx];
  const toCall = seat ? Math.max(0, table.currentBet - seat.betThisStreet) : 0;
  const bb = Math.max(1, table.bigBlind);
  const betInBb = table.currentBet / bb;
  const potBeforeBet = Math.max(bb, table.pot - toCall);
  const isIsoOverLimp =
    table.street === Street.PREFLOP && preflopRaises === 1 && toCall > 0 && sawPreflopCallBeforeRaise;
  const isDeepPreflopShove =
    table.street === Street.PREFLOP &&
    toCall > 0 &&
    (betInBb >= 22 || (seat !== null && toCall >= seat.stack * 0.65));
  const isOversizedPreflopOpen =
    table.street === Street.PREFLOP &&
    preflopRaises === 1 &&
    toCall > 0 &&
    !isDeepPreflopShove &&
    betInBb >= 4.0;
  const facingLargeBet = toCall > 0 && toCall >= table.pot * 0.55;
  const facingBigPostflop =
    table.street !== Street.PREFLOP &&
    toCall > 0 &&
    ((seat !== null && toCall >= seat.stack * 0.6) || toCall >= potBeforeBet * 1.25);
  const facingPostflopRaise =
    table.street !== Street.PREFLOP && table.raisesThisStreet >= 2 && toCall > 0;

  let postflopFilter = 0;
  if (table.street === Street.FLOP) {
    if (facingPostflopRaise || oppPostflopBets >= 2 || facingBigPostflop) {
      postflopFilter = 2;
    } else if (oppPostflopBets >= 1 && toCall > 0) {
      postflopFilter = 1;
    }
  } else if (table.street === Street.TURN || table.street === Street.RIVER) {
    if (
      oppPostflopBets >= 2 ||
      facingPostflopRaise ||
      facingBigPostflop ||
      (table.street === Street.RIVER && facingLargeBet)
    ) {
      postflopFilter = 2;
    } else if (oppPostflopBets >= 1) {
      postflopFilter = 1;
    }
  }

  if (isDeepPreflopShove) {
    const baseShoveFrac = preflopRaises <= 1 ? 0.16 : preflopRaises === 2 ? 0.12 : 0.09;
    if (isIsoOverLimp && aggressor && aggressor.isoLimpConfidence >= 0.25) {
      const conf = Math.min(1, aggressor.isoLimpConfidence);
      const observedIso = Math.max(
        0.04,
        Math.min(0.95, Math.max(aggressor.preflopShovePct * 1.25, aggressor.largeIsoLimpPct * 1.05))
      );
      rangeTopFrac = (1 - conf) * baseShoveFrac + conf * observedIso;
    } else if (preflopRaises >= 3 && aggressor && aggressor.fourBetConfidence >= 0.25) {
      const conf = Math.min(1, aggressor.fourBetConfidence);
      const openRange = Math.max(
        0.28,
        Math.min(0.95, Math.max(aggressor.pfr * 1.45, aggressor.stealPct))
      );
      const uncond4B = Math.max(
        0.04,
        Math.min(0.92, Math.max(aggressor.preflopShovePct * 0.95, openRange * aggressor.fourBetPct * 1.15))
      );
      rangeTopFrac = (1 - conf) * baseShoveFrac + conf * uncond4B;
    } else if (preflopRaises === 2 && aggressor && aggressor.threeBetConfidence >= 0.25) {
      const conf = Math.min(1, aggressor.threeBetConfidence);
      const uncond3B = Math.max(
        0.04,
        Math.min(0.92, Math.max(aggressor.preflopShovePct * 1.1, aggressor.threeBetPct * 1.05))
      );
      rangeTopFrac = (1 - conf) * baseShoveFrac + conf * uncond3B;
    } else if (aggressor && aggressor.preflopShoveConfidence >= 0.25) {
      const conf = Math.min(1, aggressor.preflopShoveConfidence);
      const scale = preflopRaises <= 1 ? 1.25 : preflopRaises === 2 ? 1.1 : 0.95;
      const observedShove = Math.max(0.04, Math.min(0.92, aggressor.preflopShovePct * scale));
      rangeTopFrac = (1 - conf) * baseShoveFrac + conf * observedShove;
    } else {
      rangeTopFrac = baseShoveFrac;
    }
    rangeTopFrac = Math.max(0.04, Math.min(0.95, rangeTopFrac));
    return { potType: 2, rangeTopFrac, postflopFilter, oppPostflopBets };
  }

  if (isOversizedPreflopOpen) {
    const baseLargeFrac = Math.max(0.18, Math.min(0.36, 0.36 - (betInBb - 4.0) * 0.02));
    if (isIsoOverLimp && aggressor && aggressor.isoLimpConfidence >= 0.25) {
      const conf = Math.min(1, aggressor.isoLimpConfidence);
      const observedIso = Math.max(0.06, Math.min(0.95, aggressor.largeIsoLimpPct * 1.05));
      rangeTopFrac = (1 - conf) * baseLargeFrac + conf * observedIso;
    } else if (aggressor && aggressor.largeOpenConfidence >= 0.25) {
      const conf = Math.min(1, aggressor.largeOpenConfidence);
      const observedLarge = Math.max(0.06, Math.min(0.92, aggressor.largeOpenPct * 1.05));
      rangeTopFrac = (1 - conf) * baseLargeFrac + conf * observedLarge;
    } else {
      rangeTopFrac = baseLargeFrac;
    }
    rangeTopFrac = Math.max(0.06, Math.min(0.95, rangeTopFrac));
    return { potType: 1, rangeTopFrac, postflopFilter, oppPostflopBets };
  }

  if (aggressor && aggressor.confidence >= 0.3) {
    const conf = aggressor.confidence;
    if (preflopRaises >= 3) {
      if (aggressor.fourBetConfidence >= 0.25) {
        const fbConf = Math.min(1, aggressor.fourBetConfidence);
        const openRange = Math.max(
          0.28,
          Math.min(0.95, Math.max(aggressor.pfr * 1.45, aggressor.stealPct))
        );
        const uncond4Bet = Math.max(0.05, Math.min(0.92, openRange * aggressor.fourBetPct * 1.15));
        rangeTopFrac = (1 - fbConf) * rangeTopFrac + fbConf * uncond4Bet;
      }
    } else if (preflopRaises === 2) {
      if (aggressor.threeBetConfidence >= 0.25) {
        const tbConf = Math.min(1, aggressor.threeBetConfidence);
        const observed3Bet = Math.max(0.06, Math.min(0.92, aggressor.threeBetPct * 1.08));
        rangeTopFrac = (1 - tbConf) * rangeTopFrac + tbConf * observed3Bet;
      } else if (aggressor.pfr > 0.35) {
        rangeTopFrac += Math.min(0.18, (aggressor.pfr - 0.3) * 0.45 * conf);
      }
    } else if (isIsoOverLimp && aggressor.isoLimpConfidence >= 0.25) {
      const isoConf = Math.min(1, aggressor.isoLimpConfidence);
      const observedIso = Math.max(0.12, Math.min(0.95, aggressor.isoLimpPct * 1.05));
      rangeTopFrac = (1 - isoConf) * rangeTopFrac + isoConf * observedIso;
    } else {
      if (aggressor.pfr > 0.28) {
        rangeTopFrac += Math.min(0.35, (aggressor.pfr - 0.22) * 0.95 * conf);
      } else if (aggressor.pfr < 0.14) {
        rangeTopFrac -= Math.min(0.08, (0.14 - aggressor.pfr) * 0.7 * conf);
      }
    }
    const isLateRaise =
      (table.street === Street.TURN || table.street === Street.RIVER) && facingPostflopRaise;
    const hyperLateAggro =
      isLateRaise &&
      ((aggressor.checkRaisePct > 0.32 && aggressor.checkRaiseConfidence >= 0.3) ||
        (aggressor.lateRaisePct > 0.32 && aggressor.lateRaiseConfidence >= 0.3));
    const stealthLateAggro =
      isLateRaise &&
      ((aggressor.checkRaisePct > 0.2 && aggressor.checkRaiseConfidence >= 0.3) ||
        (aggressor.lateRaisePct > 0.2 && aggressor.lateRaiseConfidence >= 0.3));
    const smallFlopSpam =
      table.street === Street.FLOP &&
      toCall > 0 &&
      toCall <= potBeforeBet * 0.45 &&
      !facingPostflopRaise &&
      oppPostflopBets <= 1 &&
      ((aggressor.donkBetPct > 0.36 && aggressor.donkBetConfidence >= 0.3) ||
        (aggressor.cbetPct > 0.74 && conf >= 0.35));
    const facingRiverBig =
      table.street === Street.RIVER &&
      toCall > 0 &&
      (facingBigPostflop || toCall >= potBeforeBet * 1.1 || (seat !== null && toCall >= seat.stack * 0.45));
    const hyperRiverBigBet =
      facingRiverBig &&
      aggressor.riverBigBetConfidence >= 0.3 &&
      aggressor.riverBigBetPct > 0.4;
    const looseRiverBigBet =
      facingRiverBig &&
      aggressor.riverBigBetConfidence >= 0.3 &&
      aggressor.riverBigBetPct > 0.26;
    if (facingBigPostflop || facingRiverBig) {
      const hyperBigBet =
        hyperRiverBigBet ||
        (aggressor.postflopBigBetConfidence >= 0.3 && aggressor.postflopBigBetPct > 0.28);
      const looseBigBet =
        looseRiverBigBet ||
        (aggressor.postflopBigBetConfidence >= 0.3 && aggressor.postflopBigBetPct > 0.18);
      if (hyperBigBet || hyperLateAggro) {
        postflopFilter = 0;
      } else if (looseBigBet || stealthLateAggro) {
        postflopFilter = Math.max(0, postflopFilter - 1);
      }
    } else {
      const hyperPostflopAggro =
        hyperLateAggro ||
        smallFlopSpam ||
        (aggressor.postflopRaisePct > 0.34 && aggressor.postflopRaiseConfidence >= 0.35) ||
        (aggressor.af > 4.2 && conf >= 0.4) ||
        (aggressor.pfr > 0.52 && aggressor.af > 3.0 && conf >= 0.4);
      if (hyperPostflopAggro) {
        postflopFilter = 0;
      } else if (
        stealthLateAggro ||
        ((aggressor.af > 2.5 ||
          aggressor.pfr > 0.44 ||
          (aggressor.postflopRaisePct > 0.22 && aggressor.postflopRaiseConfidence >= 0.35)) &&
          conf >= 0.4)
      ) {
        postflopFilter = Math.max(0, postflopFilter - 1);
      }
    }
  }

  rangeTopFrac = Math.max(0.05, Math.min(0.95, rangeTopFrac));
  return { potType, rangeTopFrac, postflopFilter, oppPostflopBets };
}

function hasFourCardStraight(boardRankMask: number): boolean {
  let mask = boardRankMask;
  if ((mask & (1 << 14)) !== 0) mask |= 1 << 1;
  for (let low = 1; low <= 10; low++) {
    let cnt = 0;
    for (let offset = 0; offset < 5; offset++) {
      if ((mask & (1 << (low + offset))) !== 0) cnt += 1;
    }
    if (cnt >= 4) return true;
  }
  return false;
}

export function analyzeDrawAndTexture(
  holeCards: readonly number[],
  communityCards: readonly number[]
): DrawInfo {
  if (communityCards.length < 3 || communityCards.length >= 5) {
    const boardSuitCounts = [0, 0, 0, 0];
    const boardRankCounts = new Int32Array(15);
    let boardRankMask = 0;
    for (const c of communityCards) {
      boardSuitCounts[cardSuit(c)] += 1;
      const r = cardRank(c);
      boardRankCounts[r] += 1;
      boardRankMask |= 1 << r;
    }
    let boardPaired = false;
    for (let r = 2; r <= 14; r++) {
      if (boardRankCounts[r] >= 2) boardPaired = true;
    }
    const boardMonotone = boardSuitCounts.some((cnt) => cnt >= 3);
    const boardFourFlush = boardSuitCounts.some((cnt) => cnt >= 4);
    const boardFourStraight = communityCards.length >= 4 && hasFourCardStraight(boardRankMask);
    return {
      hasFlushDraw: false,
      hasOesd: false,
      hasGutshot: false,
      drawFlag: 0,
      drawEquityBonus: 0,
      boardPaired,
      boardMonotone,
      boardFourFlush,
      boardFourStraight
    };
  }

  const suitCounts = [0, 0, 0, 0];
  const holeSuitCounts = [0, 0, 0, 0];
  const boardSuitCounts = [0, 0, 0, 0];
  const boardRankCounts = new Int32Array(15);
  let allRankMask = 0;
  let boardRankMask = 0;

  for (const c of holeCards) {
    const s = cardSuit(c);
    suitCounts[s] += 1;
    holeSuitCounts[s] += 1;
    allRankMask |= 1 << cardRank(c);
  }
  for (const c of communityCards) {
    const s = cardSuit(c);
    const r = cardRank(c);
    suitCounts[s] += 1;
    boardSuitCounts[s] += 1;
    boardRankCounts[r] += 1;
    allRankMask |= 1 << r;
    boardRankMask |= 1 << r;
  }

  if ((allRankMask & (1 << 14)) !== 0) allRankMask |= 1 << 1;
  if ((boardRankMask & (1 << 14)) !== 0) boardRankMask |= 1 << 1;

  let hasFlushDraw = false;
  for (let s = 0; s < 4; s++) {
    if (suitCounts[s] === 4 && holeSuitCounts[s] >= 1) {
      hasFlushDraw = true;
      break;
    }
  }

  let straightOutMask = 0;
  for (let low = 1; low <= 10; low++) {
    let count = 0;
    let missingRank = 0;
    let boardOnlyCount = 0;
    for (let offset = 0; offset < 5; offset++) {
      const bit = 1 << (low + offset);
      if ((allRankMask & bit) !== 0) {
        count += 1;
        if ((boardRankMask & bit) !== 0) boardOnlyCount += 1;
      } else {
        missingRank = low + offset;
      }
    }
    if (count === 4 && boardOnlyCount < 4) {
      const normalized = missingRank === 1 ? 14 : missingRank;
      straightOutMask |= 1 << normalized;
    }
  }

  let straightOutCount = 0;
  for (let r = 2; r <= 14; r++) {
    if ((straightOutMask & (1 << r)) !== 0) straightOutCount += 1;
  }

  const hasOesd = straightOutCount >= 2;
  const hasGutshot = straightOutCount === 1;
  const isTurn = communityCards.length === 4;
  const streetScale = isTurn ? 0.55 : 1.0;

  let drawEquityBonus = 0;
  if (hasFlushDraw) drawEquityBonus += 0.14 * streetScale;
  if (hasOesd) drawEquityBonus += 0.11 * streetScale;
  else if (hasGutshot) drawEquityBonus += 0.05 * streetScale;

  let boardPaired = false;
  for (let r = 2; r <= 14; r++) {
    if (boardRankCounts[r] >= 2) {
      boardPaired = true;
      break;
    }
  }
  const boardMonotone = boardSuitCounts.some((cnt) => cnt >= 3);
  const boardFourFlush = boardSuitCounts.some((cnt) => cnt >= 4);
  const boardFourStraight = communityCards.length >= 4 && hasFourCardStraight(boardRankMask);
  const drawFlag = hasFlushDraw || hasOesd ? 1 : 0;

  return {
    hasFlushDraw,
    hasOesd,
    hasGutshot,
    drawFlag,
    drawEquityBonus,
    boardPaired,
    boardMonotone,
    boardFourFlush,
    boardFourStraight
  };
}

function drawWeightedPair(
  deck: number[],
  availableCount: number,
  minStrength: number,
  maxTries: number,
  rng: Rng
): [number, number, number] {
  let bestI = 0;
  let bestJ = 1;
  let bestStr = -1;

  for (let t = 0; t < maxTries; t++) {
    const i = rng.nextInt(0, availableCount - 1);
    let j = rng.nextInt(0, availableCount - 2);
    if (j >= i) j += 1;
    const str = PREFLOP_PAIR_STRENGTH[deck[i] * 52 + deck[j]];
    if (str >= minStrength) {
      bestI = i;
      bestJ = j;
      bestStr = str;
      break;
    }
    if (str > bestStr) {
      bestI = i;
      bestJ = j;
      bestStr = str;
    }
  }

  const c1 = deck[bestI];
  const c2 = deck[bestJ];
  const hi = bestI > bestJ ? bestI : bestJ;
  const lo = bestI > bestJ ? bestJ : bestI;
  let nextCount = availableCount - 1;
  deck[hi] = deck[nextCount];
  nextCount -= 1;
  deck[lo] = deck[nextCount];
  return [c1, c2, nextCount];
}

export function estimateEquity(
  holeCards: readonly number[],
  communityCards: readonly number[],
  numOpponents: number,
  rollouts = 60,
  rng?: Rng,
  rangeTopFrac = 1.0,
  postflopFilter = 0
): number {
  if (communityCards.length === 0 && rangeTopFrac >= 0.95) {
    const huEq = preflopStrength(holeCards);
    const opp = Math.max(1, numOpponents);
    if (opp === 1) return huEq;
    return Math.max(0.12, Math.min(0.84, Math.pow(huEq, 1.0 + 0.26 * (opp - 1))));
  }

  const r = rng ?? new Rng();
  const dead = new Uint8Array(52);
  for (const c of holeCards) dead[c] = 1;
  for (const c of communityCards) dead[c] = 1;

  const baseDeck: number[] = [];
  for (let c = 0; c < 52; c++) {
    if (dead[c] === 0) baseDeck.push(c);
  }
  const boardNeeded = 5 - communityCards.length;
  const oppCount = Math.max(1, numOpponents);
  const minPreflopStr = strengthThresholdForTopFrac(rangeTopFrac);
  const usePreflopFilter = rangeTopFrac < 0.99;
  const deck = baseDeck.slice();
  const board = new Array<number>(5);
  for (let b = 0; b < communityCards.length; b++) {
    board[b] = communityCards[b];
  }
  const evalBuf = new Array<number>(7);
  const curEvalBuf = new Array<number>(communityCards.length + 2);
  for (let b = 0; b < communityCards.length; b++) {
    curEvalBuf[b + 2] = communityCards[b];
  }

  let wins = 0;
  for (let i = 0; i < rollouts; i++) {
    let avail = baseDeck.length;
    for (let k = 0; k < avail; k++) deck[k] = baseDeck[k];

    const oppCards: number[] = [];
    const pairTries = Math.min(24, Math.max(7, Math.ceil(2.5 / Math.max(0.08, rangeTopFrac))));
    for (let j = 0; j < oppCount; j++) {
      const doPostFilter =
        communityCards.length >= 3 && j === 0 && postflopFilter > 0 && r.next() > 0.16;
      if (doPostFilter) {
        const candCount = 1 + postflopFilter;
        let chosenC1 = -1;
        let chosenC2 = -1;
        let bestCurScore = -1;
        const candPool: Array<[number, number]> = [];
        for (let c = 0; c < candCount && avail >= 2; c++) {
          const tries = usePreflopFilter ? Math.min(12, pairTries) : 1;
          const [p1, p2, nextAvail] = drawWeightedPair(deck, avail, minPreflopStr, tries, r);
          avail = nextAvail;
          candPool.push([p1, p2]);
          curEvalBuf[0] = p1;
          curEvalBuf[1] = p2;
          const sc = evaluateHand(curEvalBuf);
          if (sc > bestCurScore) {
            bestCurScore = sc;
            chosenC1 = p1;
            chosenC2 = p2;
          }
        }
        for (const [p1, p2] of candPool) {
          if (p1 === chosenC1 && p2 === chosenC2) continue;
          deck[avail++] = p1;
          deck[avail++] = p2;
        }
        oppCards.push(chosenC1, chosenC2);
      } else if (usePreflopFilter) {
        const [p1, p2, nextAvail] = drawWeightedPair(deck, avail, minPreflopStr, pairTries, r);
        avail = nextAvail;
        oppCards.push(p1, p2);
      } else {
        const i1 = r.nextInt(0, avail - 1);
        const p1 = deck[i1];
        deck[i1] = deck[--avail];
        const i2 = r.nextInt(0, avail - 1);
        const p2 = deck[i2];
        deck[i2] = deck[--avail];
        oppCards.push(p1, p2);
      }
    }

    for (let b = 0; b < boardNeeded; b++) {
      const pick = r.nextInt(0, avail - 1);
      board[communityCards.length + b] = deck[pick];
      deck[pick] = deck[--avail];
    }

    evalBuf[0] = holeCards[0];
    evalBuf[1] = holeCards[1];
    evalBuf[2] = board[0];
    evalBuf[3] = board[1];
    evalBuf[4] = board[2];
    evalBuf[5] = board[3];
    evalBuf[6] = board[4];
    const heroScore = evaluateHand(evalBuf);

    let bestOpp = -1;
    for (let j = 0; j < oppCount; j++) {
      evalBuf[0] = oppCards[j * 2];
      evalBuf[1] = oppCards[j * 2 + 1];
      const oppScore = evaluateHand(evalBuf);
      if (oppScore > bestOpp) bestOpp = oppScore;
    }

    if (heroScore > bestOpp) {
      wins += 1;
    } else if (heroScore === bestOpp) {
      wins += 0.5;
    }
  }

  return wins / rollouts;
}

export function strengthBucket(equity: number, numBuckets = 8): number {
  const idx = Math.floor(equity * numBuckets);
  return Math.max(0, Math.min(numBuckets - 1, idx));
}

export function preflopBucket(holeCards: readonly number[], numBuckets = 8): number {
  const hu = preflopStrength(holeCards);
  const scaled = (hu - 0.3) / (0.84 - 0.3);
  const idx = Math.floor(scaled * numBuckets);
  return Math.max(0, Math.min(numBuckets - 1, idx));
}

export function positionBucket(table: PokerTable, seatIdx: number): number {
  const active = table.seats
    .filter((s) => s !== null && s.inHand && !s.folded)
    .map((s) => s!.seatIdx);
  if (active.length <= 2) {
    return seatIdx === table.dealerSeat ? 2 : 0;
  }
  const order = active.sort(
    (a, b) =>
      ((a - table.dealerSeat - 1 + table.maxSeats * 2) % table.maxSeats) -
      ((b - table.dealerSeat - 1 + table.maxSeats * 2) % table.maxSeats)
  );
  const pos = Math.max(0, order.indexOf(seatIdx));
  const ratio = pos / Math.max(1, order.length - 1);
  if (ratio < 0.34) return 0;
  if (ratio < 0.67) return 1;
  return 2;
}

export function facingBetBucket(toCall: number, pot: number): number {
  if (toCall <= 0) return 0;
  const odds = toCall / Math.max(1, pot + toCall);
  if (odds < 0.22) return 1;
  return 2;
}

export function sprBucket(stack: number, pot: number): number {
  const spr = stack / Math.max(1, pot);
  if (spr < 2.5) return 0;
  if (spr < 7.0) return 1;
  return 2;
}

export function buildInfosetKey(
  table: PokerTable,
  seatIdx: number,
  rollouts = 40,
  rng?: Rng,
  aggressor?: OpponentProfile | null
): [string, number, DrawInfo, RangeContext] {
  const seat = table.seats[seatIdx];
  if (!seat) {
    throw new Error("Empty seat for infoset.");
  }
  let opponents = 0;
  for (const s of table.seats) {
    if (s !== null && s.seatIdx !== seatIdx && s.inHand && !s.folded) {
      opponents += 1;
    }
  }

  const drawInfo = analyzeDrawAndTexture(seat.holeCards, table.communityCards);
  const rangeCtx = estimateRangeContext(table, seatIdx, aggressor);
  let eq: number;
  let sBkt: number;
  if (table.street === Street.PREFLOP) {
    eq = preflopStrength(seat.holeCards);
    sBkt = preflopBucket(seat.holeCards);
  } else {
    eq = estimateEquity(
      seat.holeCards,
      table.communityCards,
      opponents,
      rollouts,
      rng,
      rangeCtx.rangeTopFrac,
      rangeCtx.postflopFilter
    );
    sBkt = strengthBucket(eq);
  }

  const posBkt = positionBucket(table, seatIdx);
  const toCall = Math.max(0, table.currentBet - seat.betThisStreet);
  const fbBkt = facingBetBucket(toCall, table.pot);
  const sprBkt = sprBucket(seat.stack, table.pot);
  const raisesCap = Math.min(2, table.raisesThisStreet);
  const roleFlag =
    table.street === Street.PREFLOP
      ? seatIdx === table.bbSeat
        ? 1
        : 0
      : table.preflopAggressorSeat === seatIdx
        ? 1
        : 0;
  const potTypeTag = table.street === Street.PREFLOP ? 0 : rangeCtx.potType;

  const key = `${table.street[0]}|${sBkt}|${drawInfo.drawFlag}|${roleFlag}|${potTypeTag}|${posBkt}|${fbBkt}|${sprBkt}|${raisesCap}`;
  return [key, eq, drawInfo, rangeCtx];
}

export function legalAbstractIndices(
  legal: LegalActions,
  table?: PokerTable,
  seatIdx?: number
): number[] {
  const indices: number[] = [];
  if (legal.canFold && !legal.canCheck) {
    indices.push(0);
  }
  if (legal.canCheck || legal.callAmount > 0) {
    indices.push(1);
  }
  if (legal.canRaise) {
    indices.push(2, 3);
    let allowAllIn = true;
    if (table && seatIdx !== undefined) {
      const seat = table.seats[seatIdx];
      if (seat) {
        const spr = seat.stack / Math.max(1, table.pot);
        const shortStack = legal.minRaiseTo >= legal.maxRaiseTo * 0.72;
        const deepPreflop =
          table.street === Street.PREFLOP && table.raisesThisStreet < 2 && spr > 6.0;
        const deepPostflop =
          table.street !== Street.PREFLOP && spr > 5.5 && table.raisesThisStreet < 2;
        allowAllIn = shortStack || (!deepPreflop && !deepPostflop);
      }
    }
    if (allowAllIn) {
      indices.push(4);
    }
  }
  if (indices.length === 0) {
    indices.push(1);
  }
  return indices;
}

export function abstractToConcrete(
  abstractIdx: number,
  table: PokerTable,
  _seatIdx: number,
  legal: LegalActions
): [string, number] {
  if (abstractIdx === 0) {
    return legal.canCheck ? ["check", 0] : ["fold", 0];
  }
  if (abstractIdx === 1) {
    return legal.canCheck ? ["check", 0] : ["call", 0];
  }
  if (!legal.canRaise) {
    return legal.canCheck ? ["check", 0] : ["call", 0];
  }

  const potAfterCall = table.pot + legal.callAmount;
  let desired: number;
  if (abstractIdx === 2) {
    if (table.street === Street.PREFLOP && table.raisesThisStreet === 0) {
      desired = Math.trunc(table.bigBlind * 2.5);
    } else if (table.street === Street.PREFLOP) {
      desired = Math.trunc(table.currentBet * 2.8);
    } else {
      desired = table.currentBet + Math.max(table.bigBlind, Math.trunc(potAfterCall * 0.5));
    }
  } else if (abstractIdx === 3) {
    if (table.street === Street.PREFLOP && table.raisesThisStreet === 0) {
      desired = Math.trunc(table.bigBlind * 3.2);
    } else if (table.street === Street.PREFLOP) {
      desired = Math.trunc(table.currentBet * 3.5);
    } else {
      desired = table.currentBet + Math.max(table.bigBlind, Math.trunc(potAfterCall * 0.9));
    }
  } else {
    desired = legal.maxRaiseTo;
  }

  const clamped = Math.max(legal.minRaiseTo, Math.min(legal.maxRaiseTo, desired));
  return ["raise", clamped];
}
