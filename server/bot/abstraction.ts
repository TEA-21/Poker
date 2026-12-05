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
  for (const [st, sIdx, act] of table.actionHistory) {
    if (act === "raise" || act === "bet") {
      if (st === Street.PREFLOP) {
        preflopRaises += 1;
      } else if (sIdx !== seatIdx) {
        oppPostflopBets += 1;
      }
    }
  }

  const potType = preflopRaises === 0 ? 0 : preflopRaises === 1 ? 1 : 2;
  let rangeTopFrac =
    preflopRaises === 0 ? 0.78 : preflopRaises === 1 ? 0.44 : preflopRaises === 2 ? 0.22 : 0.13;

  const seat = table.seats[seatIdx];
  const toCall = seat ? Math.max(0, table.currentBet - seat.betThisStreet) : 0;
  const facingLargeBet = toCall > 0 && toCall >= table.pot * 0.55;
  const facingPostflopRaise =
    table.street !== Street.PREFLOP && table.raisesThisStreet >= 2 && toCall > 0;

  let postflopFilter = 0;
  if (table.street === Street.FLOP) {
    if (facingPostflopRaise || oppPostflopBets >= 2) postflopFilter = 2;
    else if (oppPostflopBets >= 1 && toCall > 0) postflopFilter = 1;
  } else if (table.street === Street.TURN || table.street === Street.RIVER) {
    if (
      oppPostflopBets >= 2 ||
      facingPostflopRaise ||
      (table.street === Street.RIVER && facingLargeBet)
    ) {
      postflopFilter = 2;
    } else if (oppPostflopBets >= 1) {
      postflopFilter = 1;
    }
  }

  if (aggressor && aggressor.confidence >= 0.3) {
    const conf = aggressor.confidence;
    if (aggressor.pfr > 0.28) {
      rangeTopFrac += Math.min(0.3, (aggressor.pfr - 0.22) * 0.9 * conf);
    } else if (aggressor.pfr < 0.14) {
      rangeTopFrac -= Math.min(0.08, (0.14 - aggressor.pfr) * 0.7 * conf);
    }
    if (potType === 2 && aggressor.threeBetPct > 0.14 && aggressor.threeBetConfidence >= 0.25) {
      rangeTopFrac += Math.min(
        0.28,
        (aggressor.threeBetPct - 0.12) * 0.9 * aggressor.threeBetConfidence
      );
    }
    if ((aggressor.af > 2.5 || aggressor.pfr > 0.44) && conf >= 0.4) {
      postflopFilter = Math.max(0, postflopFilter - 1);
    }
  }

  rangeTopFrac = Math.max(0.1, Math.min(0.95, rangeTopFrac));
  return { potType, rangeTopFrac, postflopFilter, oppPostflopBets };
}

export function analyzeDrawAndTexture(
  holeCards: readonly number[],
  communityCards: readonly number[]
): DrawInfo {
  if (communityCards.length < 3 || communityCards.length >= 5) {
    const boardSuitCounts = [0, 0, 0, 0];
    const boardRankCounts = new Int32Array(15);
    for (const c of communityCards) {
      boardSuitCounts[cardSuit(c)] += 1;
      boardRankCounts[cardRank(c)] += 1;
    }
    let boardPaired = false;
    for (let r = 2; r <= 14; r++) {
      if (boardRankCounts[r] >= 2) boardPaired = true;
    }
    const boardMonotone = boardSuitCounts.some((cnt) => cnt >= 3);
    return {
      hasFlushDraw: false,
      hasOesd: false,
      hasGutshot: false,
      drawFlag: 0,
      drawEquityBonus: 0,
      boardPaired,
      boardMonotone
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
  const drawFlag = hasFlushDraw || hasOesd ? 1 : 0;

  return {
    hasFlushDraw,
    hasOesd,
    hasGutshot,
    drawFlag,
    drawEquityBonus,
    boardPaired,
    boardMonotone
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
  if (communityCards.length === 0) {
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
    for (let j = 0; j < oppCount; j++) {
      const doPostFilter = j === 0 && postflopFilter > 0 && r.next() > 0.16;
      if (doPostFilter) {
        const candCount = 1 + postflopFilter;
        let chosenC1 = -1;
        let chosenC2 = -1;
        let bestCurScore = -1;
        const candPool: Array<[number, number]> = [];
        for (let c = 0; c < candCount && avail >= 2; c++) {
          const tries = usePreflopFilter ? 6 : 1;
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
        const [p1, p2, nextAvail] = drawWeightedPair(deck, avail, minPreflopStr, 7, r);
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
