import path from "node:path";
import { cardRank, cardSuit, evaluateHand } from "../engine/cards";
import { LegalActions, PokerTable, Street } from "../engine/game";
import { Rng } from "../engine/rng";
import { preflopStrength } from "./abstraction";
import { OpponentProfile, OpponentTracker } from "./opponentModel";
import {
  ActionLikelihoodNet,
  RANGE_MODEL_IN_DIM,
  RANGE_MODEL_OUT_DIM,
  classifyActionBucket,
  fillRangeFeatures,
  loadRangeModelCached
} from "./rangeModel";
import {
  RIVER_VAL_IN_DIM,
  RiverBoardTexture,
  RiverValueNet,
  extractRiverBoardTexture,
  loadRiverValueNetCached
} from "./riverValueNet";
import { loadTurnValueNetCached } from "./turnValueNet";
import { COMBO_TO_CANONICAL, NUM_CANONICAL_HANDS, loadPreflopTableCached } from "./preflopTable";
import { loadNativeDcfrAddon } from "./nativeKernel";

export const NUM_COMBOS = 1326;

const COMBO_C1 = new Uint8Array(NUM_COMBOS);
const COMBO_C2 = new Uint8Array(NUM_COMBOS);
const PAIR_TO_COMBO = new Int16Array(52 * 52).fill(-1);
const COMBO_PRE_STR = new Float32Array(NUM_COMBOS);
const COMBO_IS_PAIR = new Uint8Array(NUM_COMBOS);
const COMBO_IS_SUITED = new Uint8Array(NUM_COMBOS);
const COMBO_HIGH_RANK = new Uint8Array(NUM_COMBOS);
const COMBO_LOW_RANK = new Uint8Array(NUM_COMBOS);

{
  let idx = 0;
  for (let c1 = 0; c1 < 52; c1++) {
    for (let c2 = c1 + 1; c2 < 52; c2++) {
      COMBO_C1[idx] = c1;
      COMBO_C2[idx] = c2;
      PAIR_TO_COMBO[c1 * 52 + c2] = idx;
      PAIR_TO_COMBO[c2 * 52 + c1] = idx;
      COMBO_PRE_STR[idx] = preflopStrength([c1, c2]);
      const r1 = cardRank(c1);
      const r2 = cardRank(c2);
      COMBO_IS_PAIR[idx] = r1 === r2 ? 1 : 0;
      COMBO_IS_SUITED[idx] = cardSuit(c1) === cardSuit(c2) ? 1 : 0;
      COMBO_HIGH_RANK[idx] = r1 >= r2 ? r1 : r2;
      COMBO_LOW_RANK[idx] = r1 >= r2 ? r2 : r1;
      idx += 1;
    }
  }
}

export function comboIndex(c1: number, c2: number): number {
  return PAIR_TO_COMBO[c1 * 52 + c2];
}

export interface SubgameSolution {
  street: Street;
  heroComboIdx: number;
  actions: Array<{
    kind: "fold" | "check" | "call" | "raise";
    amount: number;
    prob: number;
    evBb: number;
    neuralIdx: number;
  }>;
  chosenAction: [string, number];
  chosenNeuralIdx: number;
  iterations: number;
  activeCombos: number;
}

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

function sigmoid(x: number): number {
  if (x > 12) return 1;
  if (x < -12) return 0;
  return 1 / (1 + Math.exp(-x));
}

function evaluateComboBoardStrength(
  c1: number,
  c2: number,
  board: readonly number[],
  maxBoardRank: number,
  boardSuitCounts: readonly number[],
  boardRankMask: number
): number {
  const evalBuf = new Array<number>(board.length + 2);
  evalBuf[0] = c1;
  evalBuf[1] = c2;
  for (let i = 0; i < board.length; i++) evalBuf[i + 2] = board[i];
  const score = evaluateHand(evalBuf);
  const rawCat = score >> 20;

  const r1 = cardRank(c1);
  const r2 = cardRank(c2);
  const s1 = cardSuit(c1);
  const s2 = cardSuit(c2);
  const isPair = r1 === r2;

  let matchesBoard = false;
  let matchesTop = false;
  for (let i = 0; i < board.length; i++) {
    const br = cardRank(board[i]);
    if (br === r1 || br === r2) {
      matchesBoard = true;
      if (br === maxBoardRank) matchesTop = true;
    }
  }

  const isBoardPairOnly = rawCat === 1 && !isPair && !matchesBoard;
  const effCat = isBoardPairOnly ? 0 : rawCat;

  let strength = 0.08;
  if (effCat >= 6) {
    strength = 0.99;
  } else if (effCat === 5) {
    strength = 0.94;
  } else if (effCat === 4) {
    strength = 0.9;
  } else if (effCat === 3) {
    strength = 0.85;
  } else if (effCat === 2) {
    strength = 0.77;
  } else if (effCat === 1) {
    if (isPair && r1 > maxBoardRank) {
      strength = 0.68 + 0.06 * ((r1 - 2) / 12);
    } else if (matchesTop) {
      const kicker = r1 === maxBoardRank ? r2 : r1;
      strength = 0.56 + 0.12 * ((kicker - 2) / 12);
    } else {
      const hi = r1 >= r2 ? r1 : r2;
      strength = 0.34 + 0.16 * ((hi - 2) / 12);
    }
  } else {
    const hi = r1 >= r2 ? r1 : r2;
    strength = 0.08 + 0.12 * ((hi - 2) / 12);
  }

  if (board.length < 5) {
    let hasFlushDraw = false;
    if (s1 === s2 && boardSuitCounts[s1] === 2) hasFlushDraw = true;
    else if (boardSuitCounts[s1] === 3 || boardSuitCounts[s2] === 3) hasFlushDraw = true;
    if (hasFlushDraw) {
      strength = Math.max(strength, 0.52) + 0.08;
    } else {
      let mask = boardRankMask | (1 << r1) | (1 << r2);
      if ((mask & (1 << 14)) !== 0) mask |= 1 << 1;
      let straightOuts = 0;
      for (let low = 1; low <= 10; low++) {
        let cnt = 0;
        let bCnt = 0;
        for (let off = 0; off < 5; off++) {
          const bit = 1 << (low + off);
          if ((mask & bit) !== 0) {
            cnt += 1;
            if ((boardRankMask & bit) !== 0) bCnt += 1;
          }
        }
        if (cnt === 4 && bCnt < 4) straightOuts += 1;
      }
      if (straightOuts >= 2) strength = Math.max(strength, 0.48) + 0.05;
      else if (straightOuts === 1) strength = Math.max(strength, 0.32) + 0.03;
    }
  }

  return clamp(strength, 0.04, 0.99);
}

export function computeComboStrengthAndDraw(
  c1: number,
  c2: number,
  board: readonly number[]
): { strength: number; isDraw: number } {
  if (board.length < 3) {
    return { strength: preflopStrength([c1, c2]), isDraw: 0 };
  }
  let maxR = 0;
  const suits = [0, 0, 0, 0];
  let rankMask = 0;
  for (let i = 0; i < board.length; i++) {
    const br = cardRank(board[i]);
    if (br > maxR) maxR = br;
    suits[cardSuit(board[i])] += 1;
    rankMask |= 1 << br;
  }
  const s = evaluateComboBoardStrength(c1, c2, board, maxR, suits, rankMask);
  let isDraw = 0;
  if (board.length < 5) {
    const s1 = cardSuit(c1);
    const s2 = cardSuit(c2);
    if ((s1 === s2 && suits[s1] === 2) || suits[s1] === 3 || suits[s2] === 3) {
      isDraw = 1;
    } else {
      let mask = rankMask | (1 << cardRank(c1)) | (1 << cardRank(c2));
      if ((mask & (1 << 14)) !== 0) mask |= 1 << 1;
      for (let low = 1; low <= 10; low++) {
        let cnt = 0;
        let bCnt = 0;
        for (let off = 0; off < 5; off++) {
          const bit = 1 << (low + off);
          if ((mask & bit) !== 0) {
            cnt += 1;
            if ((rankMask & bit) !== 0) bCnt += 1;
          }
        }
        if (cnt === 4 && bCnt < 4) {
          isDraw = 1;
          break;
        }
      }
    }
  }
  return { strength: s, isDraw };
}

function preflopThresholdForTopFrac(topFrac: number): number {
  const f = clamp(topFrac, 0.04, 0.98);
  return clamp(0.76 - 0.44 * f, 0.3, 0.75);
}

function applyPreflopActionWeight(
  weights: Float64Array,
  liveCombos: Int16Array,
  act: string,
  amt: number,
  raisesBefore: number,
  sawLimpBefore: boolean,
  bb: number,
  profile: OpponentProfile | null
): void {
  const isAgg = act === "raise" || act === "bet";
  const betBb = amt / Math.max(1, bb);

  if (isAgg) {
    let topFrac = 0.44;
    let polarBluff = 0.08;
    if (raisesBefore === 0) {
      if (betBb >= 22) {
        const conf = profile ? profile.preflopShoveConfidence : 0;
        const obs = profile ? clamp(profile.preflopShovePct * 1.25, 0.05, 0.92) : 0.16;
        topFrac = (1 - conf) * 0.16 + conf * obs;
        polarBluff = topFrac > 0.35 ? 0.25 : 0.05;
      } else if (sawLimpBefore && betBb >= 4.0) {
        const conf = profile ? profile.isoLimpConfidence : 0;
        const obs = profile ? clamp(profile.largeIsoLimpPct * 1.05, 0.08, 0.95) : 0.28;
        topFrac = (1 - conf) * 0.28 + conf * obs;
        polarBluff = topFrac > 0.45 ? 0.35 : 0.12;
      } else if (betBb >= 4.0) {
        const conf = profile ? profile.largeOpenConfidence : 0;
        const obs = profile ? clamp(profile.largeOpenPct * 1.05, 0.08, 0.92) : 0.3;
        topFrac = (1 - conf) * 0.3 + conf * obs;
        polarBluff = topFrac > 0.45 ? 0.3 : 0.1;
      } else {
        const pfr = profile && profile.confidence >= 0.3 ? Math.max(profile.pfr * 1.35, profile.stealPct) : 0.52;
        topFrac = clamp(pfr, 0.18, 0.88);
        polarBluff = 0.12;
      }
    } else if (raisesBefore === 1) {
      const conf = profile ? profile.threeBetConfidence : 0;
      const obs = profile ? clamp(profile.threeBetPct * 1.08, 0.07, 0.9) : 0.2;
      topFrac = (1 - conf) * 0.2 + conf * obs;
      polarBluff = 0.16;
    } else {
      const conf = profile ? profile.fourBetConfidence : 0;
      const openR = profile ? clamp(Math.max(profile.pfr * 1.45, profile.stealPct), 0.28, 0.95) : 0.5;
      const obs = profile ? clamp(openR * profile.fourBetPct * 1.15, 0.05, 0.9) : 0.12;
      topFrac = (1 - conf) * 0.12 + conf * obs;
      polarBluff = 0.14;
    }

    const thresh = preflopThresholdForTopFrac(topFrac);
    for (let i = 0; i < liveCombos.length; i++) {
      const c = liveCombos[i];
      const str = COMBO_PRE_STR[c];
      let like = sigmoid((str - thresh) * 16);
      if (COMBO_IS_SUITED[c] === 1 && COMBO_HIGH_RANK[c] === 14 && COMBO_LOW_RANK[c] <= 5) {
        like = Math.max(like, polarBluff + 0.22);
      } else if (COMBO_IS_SUITED[c] === 1 && Math.abs(COMBO_HIGH_RANK[c] - COMBO_LOW_RANK[c]) <= 2) {
        like = Math.max(like, polarBluff + 0.12);
      } else {
        like = Math.max(like, polarBluff * 0.65);
      }
      weights[i] *= like;
    }
  } else if (act === "call") {
    const loose = profile && profile.confidence >= 0.3 ? clamp(profile.vpip, 0.25, 0.92) : 0.56;
    const lowCut = preflopThresholdForTopFrac(clamp(loose * 1.15, 0.3, 0.94));
    const capTop = raisesBefore >= 2 ? 0.78 : 0.71;
    for (let i = 0; i < liveCombos.length; i++) {
      const c = liveCombos[i];
      const str = COMBO_PRE_STR[c];
      let like = sigmoid((str - lowCut) * 12);
      if (str > capTop) {
        like *= 0.42;
      }
      weights[i] *= Math.max(0.08, like);
    }
  } else if (act === "check") {
    for (let i = 0; i < liveCombos.length; i++) {
      const str = COMBO_PRE_STR[liveCombos[i]];
      const like = str > 0.68 ? 0.32 : 0.92;
      weights[i] *= like;
    }
  }
}

function applyPostflopActionWeight(
  weights: Float64Array,
  strengths: Float32Array,
  street: Street,
  act: string,
  putIn: number,
  potBefore: number,
  raisesBefore: number,
  profile: OpponentProfile | null
): void {
  const isAgg = act === "raise" || act === "bet";
  const ratio = putIn / Math.max(1, potBefore);

  if (act === "check") {
    for (let i = 0; i < weights.length; i++) {
      const s = strengths[i];
      let like: number;
      if (s >= 0.78) like = 0.88;
      else if (s >= 0.42) like = 0.96;
      else like = 0.9;
      weights[i] *= like;
    }
    return;
  }

  if (act === "call") {
    const tightShift = clamp((ratio - 0.5) * 0.16, -0.05, 0.16);
    for (let i = 0; i < weights.length; i++) {
      const s = strengths[i];
      let like: number;
      if (s >= 0.85) like = 0.88;
      else if (s >= 0.46 + tightShift) like = 1.0;
      else if (s >= 0.28 + tightShift * 0.6) like = 0.68;
      else like = 0.28;
      weights[i] *= like;
    }
    return;
  }

  if (isAgg) {
    let bluffFloor = 0.24;
    if (profile && profile.confidence >= 0.3) {
      if (street === Street.RIVER && ratio >= 0.95 && profile.riverBigBetConfidence >= 0.3) {
        bluffFloor = clamp(0.05 + Math.max(0, profile.riverBigBetPct - 0.14) * 1.45, 0.05, 0.85);
      } else if (ratio >= 1.25 && profile.postflopBigBetConfidence >= 0.3) {
        bluffFloor = clamp(0.14 + Math.max(0, profile.postflopBigBetPct - 0.14) * 1.4, 0.14, 0.82);
      } else if (raisesBefore >= 1 && (street === Street.TURN || street === Street.RIVER)) {
        const lr = Math.max(profile.lateRaisePct, profile.checkRaisePct);
        bluffFloor = clamp(0.16 + Math.max(0, lr - 0.12) * 1.5, 0.16, 0.8);
      } else if (raisesBefore >= 1) {
        bluffFloor = clamp(0.18 + Math.max(0, profile.postflopRaisePct - 0.14) * 1.35, 0.18, 0.78);
      } else {
        const aggFactor = clamp((profile.af - 1.2) * 0.12, -0.06, 0.38);
        bluffFloor = clamp(0.24 + aggFactor, 0.16, 0.72);
      }
    }

    const isRaise = raisesBefore >= 1;
    const isOverbet = ratio >= 1.1;
    const isSmall = ratio <= 0.45 && !isRaise;

    for (let i = 0; i < weights.length; i++) {
      const s = strengths[i];
      let like: number;
      if (isSmall) {
        like = s >= 0.48 ? 0.92 : Math.max(bluffFloor + 0.12, 0.38);
      } else if (isOverbet || isRaise) {
        if (s >= 0.74) like = 1.0;
        else if (s >= 0.56) like = isOverbet ? 0.52 : 0.72;
        else if (s >= 0.38) like = 0.24 + bluffFloor * 0.35;
        else like = bluffFloor;
      } else {
        if (s >= 0.62) like = 0.98;
        else if (s >= 0.44) like = 0.66;
        else like = bluffFloor;
      }
      weights[i] *= clamp(like, 0.06, 1.0);
    }
  }
}

const RANGE_FEAT_BUF = new Float64Array(RANGE_MODEL_IN_DIM);
const RANGE_PROB_BUF = new Float64Array(RANGE_MODEL_OUT_DIM);
const RANGE_LUT_32 = new Float64Array(32);

function applyLearnedActionLikelihood(
  weights: Float64Array,
  liveCombos: Int16Array,
  strengths: Float32Array | null,
  draws: Uint8Array | null,
  street: string,
  act: string,
  putIn: number,
  potBefore: number,
  betBb: number,
  raisesBefore: number,
  facingBet: number,
  callRatio: number,
  bb: number,
  profile: OpponentProfile | null,
  model: ActionLikelihoodNet,
  blendWeight: number
): void {
  const bucket = classifyActionBucket(street, act, putIn, potBefore, betBb, raisesBefore);
  const potBb = potBefore / Math.max(1, bb);

  if (street === Street.PREFLOP) {
    for (let bin = 0; bin < 16; bin++) {
      const s = (bin + 0.5) / 16;
      for (let sp = 0; sp < 2; sp++) {
        fillRangeFeatures(
          RANGE_FEAT_BUF,
          street,
          s,
          0,
          sp,
          0,
          facingBet,
          callRatio,
          raisesBefore,
          potBb,
          profile
        );
        model.predictProbsInto(RANGE_FEAT_BUF, RANGE_PROB_BUF);
        RANGE_LUT_32[bin * 2 + sp] = clamp(RANGE_PROB_BUF[bucket], 0.04, 0.98);
      }
    }
    let maxP = 0.05;
    for (let i = 0; i < 32; i++) if (RANGE_LUT_32[i] > maxP) maxP = RANGE_LUT_32[i];
    const invMax = 1 / maxP;
    for (let i = 0; i < 32; i++) RANGE_LUT_32[i] = clamp(RANGE_LUT_32[i] * invMax, 0.08, 1.0);

    for (let i = 0; i < liveCombos.length; i++) {
      const c = liveCombos[i];
      const bin = Math.min(15, Math.max(0, Math.floor(COMBO_PRE_STR[c] * 16)));
      const sp = COMBO_IS_SUITED[c] | COMBO_IS_PAIR[c];
      const learned = RANGE_LUT_32[bin * 2 + sp];
      weights[i] *= (1 - blendWeight) + blendWeight * learned;
    }
    return;
  }

  if (!strengths) return;
  for (let bin = 0; bin < 16; bin++) {
    const s = (bin + 0.5) / 16;
    for (let dr = 0; dr < 2; dr++) {
      fillRangeFeatures(
        RANGE_FEAT_BUF,
        street,
        s,
        dr,
        0,
        0,
        facingBet,
        callRatio,
        raisesBefore,
        potBb,
        profile
      );
      model.predictProbsInto(RANGE_FEAT_BUF, RANGE_PROB_BUF);
      RANGE_LUT_32[bin * 2 + dr] = clamp(RANGE_PROB_BUF[bucket], 0.04, 0.98);
    }
  }
  let maxP = 0.05;
  for (let i = 0; i < 32; i++) if (RANGE_LUT_32[i] > maxP) maxP = RANGE_LUT_32[i];
  const invMax = 1 / maxP;
  for (let i = 0; i < 32; i++) RANGE_LUT_32[i] = clamp(RANGE_LUT_32[i] * invMax, 0.18, 1.0);

  for (let i = 0; i < liveCombos.length; i++) {
    const bin = Math.min(15, Math.max(0, Math.floor(strengths[i] * 16)));
    const dr = draws ? draws[i] : 0;
    const learned = RANGE_LUT_32[bin * 2 + dr];
    weights[i] *= (1 - blendWeight) + blendWeight * learned;
  }
}

export function buildPublicBeliefRanges(
  table: PokerTable,
  seat0: number,
  seat1: number,
  tracker?: OpponentTracker,
  useRangeModel = true,
  checkpointDir?: string
): {
  liveCombos: Int16Array;
  range0: Float64Array;
  range1: Float64Array;
} {
  const rangeModel = useRangeModel
    ? loadRangeModelCached(
        checkpointDir ? path.join(checkpointDir, "range_model.json") : undefined
      )
    : null;
  const preflopTable = useRangeModel
    ? loadPreflopTableCached(
        checkpointDir ? path.join(checkpointDir, "preflop_mccfr.json") : undefined
      )
    : null;
  const preflopLike169 = new Float64Array(NUM_CANONICAL_HANDS);
  const boardDead = new Uint8Array(52);
  for (const c of table.communityCards) boardDead[c] = 1;

  let activeAtStart = 0;
  for (const s of table.seats) {
    if (s && s.inHand) activeAtStart += 1;
  }
  const isHuPreflop = activeAtStart <= 2;
  const s0Seat = table.seats[seat0];
  const s1Seat = table.seats[seat1];
  const effStackBb = Math.min(
    s0Seat ? s0Seat.stack + s0Seat.totalContributed : table.startingStack,
    s1Seat ? s1Seat.stack + s1Seat.totalContributed : table.startingStack
  ) / Math.max(1, table.bigBlind);

  const liveList: number[] = [];
  for (let c = 0; c < NUM_COMBOS; c++) {
    if (boardDead[COMBO_C1[c]] === 0 && boardDead[COMBO_C2[c]] === 0) {
      liveList.push(c);
    }
  }
  const liveCombos = Int16Array.from(liveList);
  const k = liveCombos.length;
  const range0 = new Float64Array(k).fill(1.0);
  const range1 = new Float64Array(k).fill(1.0);

  const p0Id = table.seats[seat0]?.playerId ?? "";
  const p1Id = table.seats[seat1]?.playerId ?? "";
  const prof0 = tracker && p0Id ? tracker.getOpponentProfile(p0Id) : null;
  const prof1 = tracker && p1Id ? tracker.getOpponentProfile(p1Id) : null;

  const computeBoardStrengthsAndDraws = (
    boardSlice: readonly number[]
  ): { strengths: Float32Array; draws: Uint8Array } => {
    const out = new Float32Array(k);
    const draws = new Uint8Array(k);
    let maxR = 0;
    const suits = [0, 0, 0, 0];
    let rankMask = 0;
    for (let i = 0; i < boardSlice.length; i++) {
      const br = cardRank(boardSlice[i]);
      if (br > maxR) maxR = br;
      suits[cardSuit(boardSlice[i])] += 1;
      rankMask |= 1 << br;
    }
    for (let i = 0; i < k; i++) {
      const c = liveCombos[i];
      const c1 = COMBO_C1[c];
      const c2 = COMBO_C2[c];
      out[i] = evaluateComboBoardStrength(c1, c2, boardSlice, maxR, suits, rankMask);
      if (boardSlice.length < 5) {
        const s1 = cardSuit(c1);
        const s2 = cardSuit(c2);
        if ((s1 === s2 && suits[s1] === 2) || suits[s1] === 3 || suits[s2] === 3) {
          draws[i] = 1;
        }
      }
    }
    return { strengths: out, draws };
  };

  let flopInfo: { strengths: Float32Array; draws: Uint8Array } | null = null;
  let turnInfo: { strengths: Float32Array; draws: Uint8Array } | null = null;
  let riverInfo: { strengths: Float32Array; draws: Uint8Array } | null = null;

  let curStreet: string = Street.PREFLOP;
  let raisesOnStreet = 0;
  let sawPreflopLimp = false;
  let bigRiverAgg0 = false;
  let bigRiverAgg1 = false;
  let estPot = table.smallBlind + table.bigBlind;
  const streetBet = new Map<number, number>();
  streetBet.set(table.sbSeat, table.smallBlind);
  streetBet.set(table.bbSeat, table.bigBlind);
  let curBet = table.bigBlind;

  for (let i = 0; i < table.actionHistory.length; i++) {
    const [st, sIdx, act, amt] = table.actionHistory[i];
    if (st !== curStreet) {
      curStreet = st;
      raisesOnStreet = 0;
      curBet = 0;
      streetBet.clear();
    }

    const prevBet = streetBet.get(sIdx) ?? 0;
    const toCallHere = Math.max(0, curBet - prevBet);
    const putIn =
      act === "call"
        ? toCallHere
        : act === "raise" || act === "bet"
          ? Math.max(0, amt - prevBet)
          : 0;
    const potBefore = Math.max(table.bigBlind, estPot);
    const callRatio = toCallHere / potBefore;
    const betBb = amt / Math.max(1, table.bigBlind);

    if (sIdx === seat0 || sIdx === seat1) {
      const targetRange = sIdx === seat0 ? range0 : range1;
      const prof = sIdx === seat0 ? prof0 : prof1;
      if (st === Street.PREFLOP) {
        applyPreflopActionWeight(
          targetRange,
          liveCombos,
          act,
          amt,
          raisesOnStreet,
          sawPreflopLimp,
          table.bigBlind,
          prof
        );
        if (preflopTable) {
          // Policy-consistent exact preflop GTO Bayes update (attenuated if opponent is a known extreme deviant)
          const isExtremeDeviant =
            prof !== null &&
            prof.confidence >= 0.4 &&
            (prof.preflopShovePct > 0.28 || prof.fourBetPct > 0.38 || prof.largeIsoLimpPct > 0.4);
          const pfWeight = isExtremeDeviant ? 0.14 : 0.34;
          const ok = preflopTable.getComboLikelihoods(
            isHuPreflop,
            effStackBb,
            act,
            betBb,
            raisesOnStreet,
            sawPreflopLimp,
            sIdx === table.sbSeat,
            preflopLike169
          );
          if (ok) {
            for (let j = 0; j < liveCombos.length; j++) {
              const canon = COMBO_TO_CANONICAL[liveCombos[j]];
              targetRange[j] *= (1 - pfWeight) + pfWeight * preflopLike169[canon];
            }
          }
        }
        if (rangeModel) {
          applyLearnedActionLikelihood(
            targetRange,
            liveCombos,
            null,
            null,
            st,
            act,
            putIn,
            potBefore,
            betBb,
            raisesOnStreet,
            toCallHere > 0 ? 1 : 0,
            callRatio,
            table.bigBlind,
            prof,
            rangeModel,
            0.22
          );
        }
      } else if (st === Street.FLOP && table.communityCards.length >= 3) {
        if (!flopInfo) flopInfo = computeBoardStrengthsAndDraws(table.communityCards.slice(0, 3));
        applyPostflopActionWeight(
          targetRange,
          flopInfo.strengths,
          st,
          act,
          putIn,
          potBefore,
          raisesOnStreet,
          prof
        );
        if (rangeModel) {
          applyLearnedActionLikelihood(
            targetRange,
            liveCombos,
            flopInfo.strengths,
            flopInfo.draws,
            st,
            act,
            putIn,
            potBefore,
            betBb,
            raisesOnStreet,
            toCallHere > 0 ? 1 : 0,
            callRatio,
            table.bigBlind,
            prof,
            rangeModel,
            0.28
          );
        }
      } else if (st === Street.TURN && table.communityCards.length >= 4) {
        if (!turnInfo) turnInfo = computeBoardStrengthsAndDraws(table.communityCards.slice(0, 4));
        applyPostflopActionWeight(
          targetRange,
          turnInfo.strengths,
          st,
          act,
          putIn,
          potBefore,
          raisesOnStreet,
          prof
        );
        if (rangeModel) {
          applyLearnedActionLikelihood(
            targetRange,
            liveCombos,
            turnInfo.strengths,
            turnInfo.draws,
            st,
            act,
            putIn,
            potBefore,
            betBb,
            raisesOnStreet,
            toCallHere > 0 ? 1 : 0,
            callRatio,
            table.bigBlind,
            prof,
            rangeModel,
            0.28
          );
        }
      } else if (st === Street.RIVER && table.communityCards.length >= 5) {
        if (!riverInfo) riverInfo = computeBoardStrengthsAndDraws(table.communityCards);
        const isBigRiv = (act === "raise" || act === "bet") && putIn / potBefore >= 0.95;
        if (isBigRiv) {
          if (sIdx === seat0) bigRiverAgg0 = true;
          else if (sIdx === seat1) bigRiverAgg1 = true;
        }
        applyPostflopActionWeight(
          targetRange,
          riverInfo.strengths,
          st,
          act,
          putIn,
          potBefore,
          raisesOnStreet,
          prof
        );
        if (rangeModel && !isBigRiv) {
          applyLearnedActionLikelihood(
            targetRange,
            liveCombos,
            riverInfo.strengths,
            riverInfo.draws,
            st,
            act,
            putIn,
            potBefore,
            betBb,
            raisesOnStreet,
            toCallHere > 0 ? 1 : 0,
            callRatio,
            table.bigBlind,
            prof,
            rangeModel,
            0.28
          );
        }
      }
    }

    if (st === Street.PREFLOP && act === "call" && raisesOnStreet === 0) {
      sawPreflopLimp = true;
    }
    if (act === "raise" || act === "bet") {
      raisesOnStreet += 1;
      curBet = Math.max(curBet, amt);
      streetBet.set(sIdx, amt);
      estPot += putIn;
    } else if (act === "call") {
      streetBet.set(sIdx, prevBet + putIn);
      estPot += putIn;
    }
  }

  const normalizeWithFloor = (arr: Float64Array, floorMass: number) => {
    let sum = 0;
    for (let i = 0; i < arr.length; i++) sum += arr[i];
    if (sum <= 1e-12) {
      const u = 1 / Math.max(1, arr.length);
      for (let i = 0; i < arr.length; i++) arr[i] = u;
      return;
    }
    const inv = 1 / sum;
    const keep = 1 - floorMass;
    const floor = floorMass / Math.max(1, arr.length);
    let sum2 = 0;
    for (let i = 0; i < arr.length; i++) {
      arr[i] = arr[i] * inv * keep + floor;
      sum2 += arr[i];
    }
    const inv2 = 1 / sum2;
    for (let i = 0; i < arr.length; i++) arr[i] *= inv2;
  };

  normalizeWithFloor(range0, bigRiverAgg0 ? 0.05 : 0.12);
  normalizeWithFloor(range1, bigRiverAgg1 ? 0.05 : 0.12);
  return { liveCombos, range0, range1 };
}

interface RankedBoardView {
  order: Int16Array;
  groupStart: Int16Array;
  groupEnd: Int16Array;
  groupCount: number;
}

function buildRankedBoardView(
  liveCombos: Int16Array,
  board5: readonly number[],
  extraDeadCard = -1
): RankedBoardView {
  const k = liveCombos.length;
  const scores = new Int32Array(k);
  const buf = [0, 0, board5[0], board5[1], board5[2], board5[3], board5[4]];
  const orderArr: number[] = [];
  for (let i = 0; i < k; i++) {
    const c = liveCombos[i];
    const c1 = COMBO_C1[c];
    const c2 = COMBO_C2[c];
    if (extraDeadCard >= 0 && (c1 === extraDeadCard || c2 === extraDeadCard)) {
      continue;
    }
    buf[0] = c1;
    buf[1] = c2;
    scores[i] = evaluateHand(buf);
    orderArr.push(i);
  }
  orderArr.sort((a, b) => scores[a] - scores[b]);
  const order = Int16Array.from(orderArr);
  const n = order.length;

  const gStarts: number[] = [];
  const gEnds: number[] = [];
  let i = 0;
  while (i < n) {
    const sc = scores[order[i]];
    let j = i + 1;
    while (j < n && scores[order[j]] === sc) j += 1;
    gStarts.push(i);
    gEnds.push(j);
    i = j;
  }
  return {
    order,
    groupStart: Int16Array.from(gStarts),
    groupEnd: Int16Array.from(gEnds),
    groupCount: gStarts.length
  };
}

const SCRATCH_CARD_MASS = new Float64Array(52);
const SCRATCH_WIN_MASS = new Float64Array(52);
const SCRATCH_TIE_MASS = new Float64Array(52);
const SCRATCH_TOP15_OPP_CARD = new Float64Array(52);
const SCRATCH_TOT_K = new Float64Array(NUM_COMBOS);
const SCRATCH_WIN_K = new Float64Array(NUM_COMBOS);
const SCRATCH_TIE_K = new Float64Array(NUM_COMBOS);
const SCRATCH_SELF_PCT_K = new Float64Array(NUM_COMBOS);
const SCRATCH_DELTA_LUT_64 = new Float64Array(64);

interface RnrBias {
  foldShift: number;
  raiseShift: number;
  strength: number;
}

interface LeafEvalContext {
  stack0: number;
  stack1: number;
  heroIsIp: boolean;
  viewTextures: readonly RiverBoardTexture[];
  riverNet: RiverValueNet | null;
}

function accumulateShowdownValues(
  view: RankedBoardView,
  liveCombos: Int16Array,
  oppReach: Float64Array,
  winPayoff: number,
  tiePayoff: number,
  lossPayoff: number,
  outVals: Float64Array,
  scale: number
): void {
  const n = view.order.length;
  SCRATCH_CARD_MASS.fill(0);
  SCRATCH_WIN_MASS.fill(0);
  SCRATCH_TIE_MASS.fill(0);

  let totalOpp = 0;
  for (let pos = 0; pos < n; pos++) {
    const idx = view.order[pos];
    const w = oppReach[idx];
    if (w === 0) continue;
    const c = liveCombos[idx];
    totalOpp += w;
    SCRATCH_CARD_MASS[COMBO_C1[c]] += w;
    SCRATCH_CARD_MASS[COMBO_C2[c]] += w;
  }

  let winMass = 0;
  for (let g = 0; g < view.groupCount; g++) {
    const gs = view.groupStart[g];
    const ge = view.groupEnd[g];
    let tieMass = 0;
    for (let pos = gs; pos < ge; pos++) {
      const idx = view.order[pos];
      const w = oppReach[idx];
      if (w === 0) continue;
      const c = liveCombos[idx];
      tieMass += w;
      SCRATCH_TIE_MASS[COMBO_C1[c]] += w;
      SCRATCH_TIE_MASS[COMBO_C2[c]] += w;
    }

    for (let pos = gs; pos < ge; pos++) {
      const idx = view.order[pos];
      const c = liveCombos[idx];
      const a = COMBO_C1[c];
      const b = COMBO_C2[c];
      const selfW = oppReach[idx];
      const tot = totalOpp - SCRATCH_CARD_MASS[a] - SCRATCH_CARD_MASS[b] + selfW;
      const win = winMass - SCRATCH_WIN_MASS[a] - SCRATCH_WIN_MASS[b];
      const tie = tieMass - SCRATCH_TIE_MASS[a] - SCRATCH_TIE_MASS[b] + selfW;
      const loss = tot - win - tie;
      outVals[idx] += scale * (win * winPayoff + tie * tiePayoff + loss * lossPayoff);
    }

    winMass += tieMass;
    for (let pos = gs; pos < ge; pos++) {
      const idx = view.order[pos];
      const w = oppReach[idx];
      if (w === 0) continue;
      const c = liveCombos[idx];
      SCRATCH_WIN_MASS[COMBO_C1[c]] += w;
      SCRATCH_WIN_MASS[COMBO_C2[c]] += w;
      SCRATCH_TIE_MASS[COMBO_C1[c]] = 0;
      SCRATCH_TIE_MASS[COMBO_C2[c]] = 0;
    }
  }
}

function accumulateRiverNetLeafValues(
  view: RankedBoardView,
  liveCombos: Int16Array,
  selfReach: Float64Array,
  oppReach: Float64Array,
  curPot: number,
  actorPut: number,
  effStackRem: number,
  isInPosition: number,
  tex: RiverBoardTexture,
  net: RiverValueNet,
  outVals: Float64Array,
  scale: number
): void {
  const n = view.order.length;
  SCRATCH_CARD_MASS.fill(0);
  SCRATCH_WIN_MASS.fill(0);
  SCRATCH_TIE_MASS.fill(0);
  SCRATCH_TOP15_OPP_CARD.fill(0);

  let totalOpp = 0;
  let totalSelf = 0;
  for (let pos = 0; pos < n; pos++) {
    const idx = view.order[pos];
    const w = oppReach[idx];
    if (w > 0) {
      const c = liveCombos[idx];
      totalOpp += w;
      SCRATCH_CARD_MASS[COMBO_C1[c]] += w;
      SCRATCH_CARD_MASS[COMBO_C2[c]] += w;
    }
    totalSelf += selfReach[idx];
  }

  const invTotalSelf = totalSelf > 1e-12 ? 1 / totalSelf : 0;
  const invTotalOpp = totalOpp > 1e-12 ? 1 / totalOpp : 0;
  const top15StartPos = Math.floor(n * 0.85);
  let selfTop15Mass = 0;
  let oppTop15Mass = 0;

  let selfCum = 0;
  let winMass = 0;
  let eqWeightedSum = 0;
  let weightSum = 0;

  for (let g = 0; g < view.groupCount; g++) {
    const gs = view.groupStart[g];
    const ge = view.groupEnd[g];
    let tieMass = 0;
    let selfGroupMass = 0;
    for (let pos = gs; pos < ge; pos++) {
      const idx = view.order[pos];
      selfGroupMass += selfReach[idx];
      const w = oppReach[idx];
      if (w > 0) {
        const c = liveCombos[idx];
        tieMass += w;
        SCRATCH_TIE_MASS[COMBO_C1[c]] += w;
        SCRATCH_TIE_MASS[COMBO_C2[c]] += w;
      }
      if (pos >= top15StartPos) {
        selfTop15Mass += selfReach[idx];
        if (w > 0) {
          oppTop15Mass += w;
          const c = liveCombos[idx];
          SCRATCH_TOP15_OPP_CARD[COMBO_C1[c]] += w;
          SCRATCH_TOP15_OPP_CARD[COMBO_C2[c]] += w;
        }
      }
    }

    const groupSelfPct = (selfCum + 0.5 * selfGroupMass) * invTotalSelf;
    for (let pos = gs; pos < ge; pos++) {
      const idx = view.order[pos];
      const c = liveCombos[idx];
      const a = COMBO_C1[c];
      const b = COMBO_C2[c];
      const selfW = oppReach[idx];
      const tot = totalOpp - SCRATCH_CARD_MASS[a] - SCRATCH_CARD_MASS[b] + selfW;
      const win = winMass - SCRATCH_WIN_MASS[a] - SCRATCH_WIN_MASS[b];
      const tie = tieMass - SCRATCH_TIE_MASS[a] - SCRATCH_TIE_MASS[b] + selfW;
      SCRATCH_TOT_K[idx] = tot;
      SCRATCH_WIN_K[idx] = win;
      SCRATCH_TIE_K[idx] = tie;
      SCRATCH_SELF_PCT_K[idx] = groupSelfPct;
      if (tot > 1e-12 && selfReach[idx] > 0) {
        eqWeightedSum += selfReach[idx] * ((win + 0.5 * tie) / tot);
        weightSum += selfReach[idx];
      }
    }

    selfCum += selfGroupMass;
    winMass += tieMass;
    for (let pos = gs; pos < ge; pos++) {
      const idx = view.order[pos];
      const w = oppReach[idx];
      if (w > 0) {
        const c = liveCombos[idx];
        SCRATCH_WIN_MASS[COMBO_C1[c]] += w;
        SCRATCH_WIN_MASS[COMBO_C2[c]] += w;
        SCRATCH_TIE_MASS[COMBO_C1[c]] = 0;
        SCRATCH_TIE_MASS[COMBO_C2[c]] = 0;
      }
    }
  }

  const spr = effStackRem / Math.max(1, curPot);
  const sprScale = Math.min(1, spr / 0.25);
  const sprNorm = Math.log1p(Math.min(12, spr)) / Math.log1p(12);
  const rangeAdv = clamp((weightSum > 1e-12 ? eqWeightedSum / weightSum : 0.5) - 0.5, -0.5, 0.5);
  const sTopFrac = clamp(selfTop15Mass * invTotalSelf, 0, 1);
  const oTopFrac = clamp(oppTop15Mass * invTotalOpp, 0, 1);
  const nutAdv = clamp(sTopFrac - oTopFrac, -1, 1);
  const invOppTop15 = oppTop15Mass > 1e-12 ? 1 / oppTop15Mass : 0;

  net.prepareContext(sprNorm, isInPosition, rangeAdv, nutAdv, sTopFrac, oTopFrac, tex);

  const deltaLut = SCRATCH_DELTA_LUT_64;
  if (sprScale > 1e-4) {
    for (let eb = 0; eb < 16; eb++) {
      const eqMid = (eb + 0.5) / 16;
      const pctApprox = eqMid;
      for (let bb = 0; bb < 4; bb++) {
        const blkMid = (bb + 0.5) / 4;
        deltaLut[eb * 4 + bb] =
          sprScale * net.predictDeltaFast(eqMid, eqMid, 0.01, pctApprox, blkMid);
      }
    }
  } else {
    deltaLut.fill(0);
  }

  const maxExtraFrac = Math.min(1.25, spr);
  for (let pos = 0; pos < n; pos++) {
    const idx = view.order[pos];
    const tot = SCRATCH_TOT_K[idx];
    if (tot <= 1e-12) continue;
    const invTot = 1 / tot;
    const eq = (SCRATCH_WIN_K[idx] + 0.5 * SCRATCH_TIE_K[idx]) * invTot;
    let delta = 0;
    if (sprScale > 1e-4) {
      const c = liveCombos[idx];
      const blocked =
        (SCRATCH_TOP15_OPP_CARD[COMBO_C1[c]] + SCRATCH_TOP15_OPP_CARD[COMBO_C2[c]]) *
        invOppTop15;
      const eb = Math.min(15, Math.max(0, Math.floor(eq * 16)));
      const bb = Math.min(3, Math.max(0, Math.floor(blocked * 4)));
      delta = deltaLut[eb * 4 + bb];
    }
    const evFrac = clamp(eq + delta, -maxExtraFrac, 1 + maxExtraFrac);
    outVals[idx] += scale * tot * (evFrac * curPot - actorPut);
  }
}

function computeFoldValues(
  liveCombos: Int16Array,
  oppReach: Float64Array,
  payoff: number,
  outVals: Float64Array
): void {
  const k = liveCombos.length;
  SCRATCH_CARD_MASS.fill(0);
  let totalOpp = 0;
  for (let i = 0; i < k; i++) {
    const w = oppReach[i];
    if (w === 0) continue;
    const c = liveCombos[i];
    totalOpp += w;
    SCRATCH_CARD_MASS[COMBO_C1[c]] += w;
    SCRATCH_CARD_MASS[COMBO_C2[c]] += w;
  }
  for (let i = 0; i < k; i++) {
    const c = liveCombos[i];
    const tot = totalOpp - SCRATCH_CARD_MASS[COMBO_C1[c]] - SCRATCH_CARD_MASS[COMBO_C2[c]] + oppReach[i];
    outVals[i] = tot * payoff;
  }
}

interface TreeActionSpec {
  kind: "fold" | "check" | "call" | "raise";
  amount: number;
  neuralIdx: number;
  child: SubgameNode;
}

interface SubgameNode {
  terminal: boolean;
  termType?: "fold" | "showdown";
  folder?: 0 | 1;
  put0: number;
  put1: number;
  actor: 0 | 1;
  actions: TreeActionSpec[];
  regretSum?: Float64Array;
  stratSum?: Float64Array;
}

function buildStreetTree(
  actor: 0 | 1,
  put0: number,
  put1: number,
  stack0: number,
  stack1: number,
  pot0: number,
  bb: number,
  curBet: number,
  lastRaiseSize: number,
  raisesLeft: number,
  checkedOnce: boolean,
  isRoot: boolean,
  rootLegal?: LegalActions,
  rootSeatBet = 0,
  compactTree = false
): SubgameNode {
  const actorPut = actor === 0 ? put0 : put1;
  const oppPut = actor === 0 ? put1 : put0;
  const actorStack = actor === 0 ? stack0 : stack1;
  const oppStack = actor === 0 ? stack1 : stack0;
  const toCall = Math.min(actorStack, Math.max(0, oppPut - actorPut));
  const curPot = pot0 + put0 + put1;
  const nextActor: 0 | 1 = actor === 0 ? 1 : 0;
  const actions: TreeActionSpec[] = [];

  const pushTerminalFold = () => {
    actions.push({
      kind: "fold",
      amount: 0,
      neuralIdx: 0,
      child: {
        terminal: true,
        termType: "fold",
        folder: actor,
        put0,
        put1,
        actor: nextActor,
        actions: []
      }
    });
  };

  const pushShowdown = (nPut0: number, nPut1: number, kind: "check" | "call", neuralIdx: number) => {
    actions.push({
      kind,
      amount: 0,
      neuralIdx,
      child: {
        terminal: true,
        termType: "showdown",
        put0: nPut0,
        put1: nPut1,
        actor: nextActor,
        actions: []
      }
    });
  };

  if (toCall > 0) {
    pushTerminalFold();
    const callPut0 = actor === 0 ? put0 + toCall : put0;
    const callPut1 = actor === 1 ? put1 + toCall : put1;
    pushShowdown(callPut0, callPut1, "call", 1);
  } else if (checkedOnce) {
    pushShowdown(put0, put1, "check", 1);
  } else {
    actions.push({
      kind: "check",
      amount: 0,
      neuralIdx: 1,
      child: buildStreetTree(
        nextActor,
        put0,
        put1,
        stack0,
        stack1,
        pot0,
        bb,
        curBet,
        lastRaiseSize,
        raisesLeft,
        true,
        false,
        undefined,
        0,
        compactTree
      )
    });
  }

  const maxExtra = Math.min(actorStack, toCall + oppStack);
  const canRaiseHere =
    raisesLeft > 0 &&
    maxExtra > toCall &&
    (!isRoot || (rootLegal !== undefined && rootLegal.canRaise));

  if (canRaiseHere) {
    const minExtra = isRoot && rootLegal
      ? Math.max(toCall + 1, rootLegal.minRaiseTo - rootSeatBet)
      : Math.min(maxExtra, toCall + Math.max(bb, lastRaiseSize));
    const potAfterCall = curPot + toCall;

    const candidates: Array<{ extra: number; neuralIdx: number }> = [];
    const allowShove = maxExtra <= potAfterCall * 2.2 || toCall >= actorStack * 0.48;
    if (isRoot && toCall === 0) {
      candidates.push(
        { extra: Math.max(bb, Math.trunc(potAfterCall * 0.45)), neuralIdx: 2 },
        { extra: Math.max(bb, Math.trunc(potAfterCall * 0.95)), neuralIdx: 4 }
      );
      if (allowShove) candidates.push({ extra: maxExtra, neuralIdx: 5 });
    } else if (isRoot && toCall > 0) {
      candidates.push(
        { extra: toCall + Math.max(bb, Math.trunc(potAfterCall * 0.75)), neuralIdx: 3 }
      );
      if (allowShove) candidates.push({ extra: maxExtra, neuralIdx: 5 });
    } else if (toCall === 0) {
      candidates.push(
        { extra: Math.max(bb, Math.trunc(potAfterCall * 0.72)), neuralIdx: 3 }
      );
      if (allowShove && !compactTree) candidates.push({ extra: maxExtra, neuralIdx: 5 });
    } else {
      if (!compactTree) {
        candidates.push(
          { extra: toCall + Math.max(bb, Math.trunc(potAfterCall * 0.85)), neuralIdx: 3 }
        );
      }
      if (allowShove || compactTree) candidates.push({ extra: maxExtra, neuralIdx: 5 });
    }

    const usedExtras: number[] = [];
    for (const cand of candidates) {
      let extra = Math.max(minExtra, Math.min(maxExtra, cand.extra));
      if (extra >= maxExtra * 0.88) extra = maxExtra;
      if (usedExtras.some((u) => Math.abs(u - extra) <= Math.max(bb * 0.5, extra * 0.14))) {
        continue;
      }
      usedExtras.push(extra);

      const nPut0 = actor === 0 ? put0 + extra : put0;
      const nPut1 = actor === 1 ? put1 + extra : put1;
      const nStack0 = actor === 0 ? stack0 - extra : stack0;
      const nStack1 = actor === 1 ? stack1 - extra : stack1;
      const raiseInc = Math.max(bb, extra - toCall);
      const concreteAmt = isRoot ? rootSeatBet + extra : curBet + raiseInc;

      actions.push({
        kind: "raise",
        amount: concreteAmt,
        neuralIdx: cand.neuralIdx,
        child: buildStreetTree(
          nextActor,
          nPut0,
          nPut1,
          nStack0,
          nStack1,
          pot0,
          bb,
          curBet + raiseInc,
          raiseInc,
          raisesLeft - 1,
          false,
          false,
          undefined,
          0,
          compactTree
        )
      });
    }
  }

  return {
    terminal: false,
    put0,
    put1,
    actor,
    actions
  };
}

function initNodeTables(node: SubgameNode, k: number): void {
  if (node.terminal) return;
  const m = node.actions.length;
  node.regretSum = new Float64Array(k * m);
  node.stratSum = new Float64Array(k * m);
  for (let a = 0; a < m; a++) {
    initNodeTables(node.actions[a].child, k);
  }
}

function applyRnrBiasToStrategy(
  strategy: Float64Array,
  node: SubgameNode,
  k: number,
  rnr: RnrBias
): void {
  const m = node.actions.length;
  if (m < 2 || rnr.strength <= 1e-6) return;
  let foldIdx = -1;
  let callIdx = -1;
  let raiseCount = 0;
  for (let a = 0; a < m; a++) {
    const kd = node.actions[a].kind;
    if (kd === "fold") foldIdx = a;
    else if (kd === "call" || kd === "check") callIdx = a;
    else if (kd === "raise") raiseCount += 1;
  }
  const s = rnr.strength;
  for (let i = 0; i < k; i++) {
    const base = i * m;
    let sum = 0;
    for (let a = 0; a < m; a++) {
      let p = strategy[base + a];
      const kd = node.actions[a].kind;
      if (kd === "fold" && foldIdx >= 0) {
        const edge = p > 0.02 && p < 0.98 ? 1 : 0.25;
        p = Math.max(0, p + s * rnr.foldShift * edge);
      } else if (kd === "raise" && raiseCount > 0) {
        p = Math.max(0, p + (s * rnr.raiseShift) / raiseCount);
      } else if ((kd === "call" || kd === "check") && callIdx >= 0) {
        p = Math.max(0, p - s * (rnr.foldShift * 0.65 + rnr.raiseShift * 0.5));
      }
      strategy[base + a] = p;
      sum += p;
    }
    if (sum > 1e-12) {
      const inv = 1 / sum;
      for (let a = 0; a < m; a++) strategy[base + a] *= inv;
    } else {
      const u = 1 / m;
      for (let a = 0; a < m; a++) strategy[base + a] = u;
    }
  }
}

function deriveRnrBias(profile: OpponentProfile | null): RnrBias | null {
  if (!profile) return null;
  const fConf = profile.foldToPostRaiseConfidence;
  const rConf = Math.max(profile.lateRaiseConfidence, profile.checkRaiseConfidence);
  const conf = Math.max(fConf, rConf, profile.confidence * 0.5);
  if (conf < 0.28) return null;

  let foldShift = 0;
  if (fConf >= 0.28) {
    foldShift = clamp((profile.foldToPostRaisePct - 0.48) * 1.1, -0.3, 0.3);
  } else if (profile.confidence >= 0.4) {
    foldShift = clamp((0.36 - profile.vpip) * 0.65, -0.2, 0.2);
  }

  let raiseShift = 0;
  if (rConf >= 0.28) {
    const obsRaise = Math.max(profile.lateRaisePct, profile.checkRaisePct);
    raiseShift = clamp((obsRaise - 0.14) * 1.1, -0.14, 0.28);
  }

  if (Math.abs(foldShift) < 0.03 && Math.abs(raiseShift) < 0.03) return null;
  return {
    foldShift,
    raiseShift,
    strength: clamp(conf * 0.28, 0, 0.28)
  };
}

function cfrTraverse(
  node: SubgameNode,
  reach0: Float64Array,
  reach1: Float64Array,
  traverser: 0 | 1,
  pot0: number,
  liveCombos: Int16Array,
  views: readonly RankedBoardView[],
  iterWeight: number,
  dcfrPosDiscount: number,
  dcfrNegDiscount: number,
  rnrBias: RnrBias | null,
  leafCtx: LeafEvalContext | null
): Float64Array {
  const k = liveCombos.length;
  const vals = new Float64Array(k);

  if (node.terminal) {
    const selfReach = traverser === 0 ? reach0 : reach1;
    const oppReach = traverser === 0 ? reach1 : reach0;
    if (node.termType === "fold") {
      const winner = node.folder === 0 ? 1 : 0;
      const payoff =
        traverser === winner
          ? pot0 + (traverser === 0 ? node.put1 : node.put0)
          : -(traverser === 0 ? node.put0 : node.put1);
      computeFoldValues(liveCombos, oppReach, payoff, vals);
    } else if (leafCtx && leafCtx.riverNet) {
      const heroPut = traverser === 0 ? node.put0 : node.put1;
      const curPot = pot0 + node.put0 + node.put1;
      const rem0 = Math.max(0, leafCtx.stack0 - node.put0);
      const rem1 = Math.max(0, leafCtx.stack1 - node.put1);
      const effStackRem = Math.min(rem0, rem1);
      const isIp = traverser === 0 ? (leafCtx.heroIsIp ? 1 : 0) : leafCtx.heroIsIp ? 0 : 1;
      const scale = (46 / 44) / views.length;
      for (let v = 0; v < views.length; v++) {
        accumulateRiverNetLeafValues(
          views[v],
          liveCombos,
          selfReach,
          oppReach,
          curPot,
          heroPut,
          effStackRem,
          isIp,
          leafCtx.viewTextures[v],
          leafCtx.riverNet,
          vals,
          scale
        );
      }
    } else {
      const heroPut = traverser === 0 ? node.put0 : node.put1;
      const oppPut = traverser === 0 ? node.put1 : node.put0;
      const winPayoff = pot0 + oppPut;
      const tiePayoff = 0.5 * (pot0 + oppPut - heroPut);
      const lossPayoff = -heroPut;
      const scale = (views.length > 1 ? 46 / 44 : 1) / views.length;
      for (let v = 0; v < views.length; v++) {
        accumulateShowdownValues(
          views[v],
          liveCombos,
          oppReach,
          winPayoff,
          tiePayoff,
          lossPayoff,
          vals,
          scale
        );
      }
    }
    return vals;
  }

  const m = node.actions.length;
  const reg = node.regretSum!;
  const stratSum = node.stratSum!;
  const strategy = new Float64Array(k * m);

  for (let i = 0; i < k; i++) {
    const base = i * m;
    let posSum = 0;
    for (let a = 0; a < m; a++) {
      const r = reg[base + a];
      if (r > 0) posSum += r;
    }
    if (posSum > 1e-12) {
      const inv = 1 / posSum;
      for (let a = 0; a < m; a++) {
        const r = reg[base + a];
        strategy[base + a] = r > 0 ? r * inv : 0;
      }
    } else {
      const u = 1 / m;
      for (let a = 0; a < m; a++) strategy[base + a] = u;
    }
  }

  if (node.actor === 1 && rnrBias) {
    applyRnrBiasToStrategy(strategy, node, k, rnrBias);
  }

  const actorReach = node.actor === 0 ? reach0 : reach1;
  const childVals: Float64Array[] = new Array(m);

  for (let a = 0; a < m; a++) {
    const nextReach = new Float64Array(k);
    for (let i = 0; i < k; i++) {
      nextReach[i] = actorReach[i] * strategy[i * m + a];
    }
    childVals[a] = cfrTraverse(
      node.actions[a].child,
      node.actor === 0 ? nextReach : reach0,
      node.actor === 1 ? nextReach : reach1,
      traverser,
      pot0,
      liveCombos,
      views,
      iterWeight,
      dcfrPosDiscount,
      dcfrNegDiscount,
      rnrBias,
      leafCtx
    );
  }

  if (node.actor === traverser) {
    for (let i = 0; i < k; i++) {
      const base = i * m;
      let nodeV = 0;
      for (let a = 0; a < m; a++) {
        nodeV += strategy[base + a] * childVals[a][i];
      }
      vals[i] = nodeV;
      const wSelf = actorReach[i];
      for (let a = 0; a < m; a++) {
        const oldR = reg[base + a];
        const disc = oldR >= 0 ? dcfrPosDiscount : dcfrNegDiscount;
        reg[base + a] = oldR * disc + (childVals[a][i] - nodeV);
        stratSum[base + a] += iterWeight * wSelf * strategy[base + a];
      }
    }
  } else {
    for (let a = 0; a < m; a++) {
      const cv = childVals[a];
      for (let i = 0; i < k; i++) {
        vals[i] += cv[i];
      }
    }
  }

  return vals;
}

function flattenSubgameTree(root: SubgameNode): {
  nodeType: Uint8Array;
  nodeActor: Uint8Array;
  nodeFolder: Uint8Array;
  nodePut0: Float64Array;
  nodePut1: Float64Array;
  nodeActStart: Int32Array;
  nodeActCount: Int32Array;
  childNode: Int32Array;
  actionKind: Uint8Array;
} {
  const nodes: SubgameNode[] = [];
  const nodeId = new Map<SubgameNode, number>();
  const queue: SubgameNode[] = [root];
  nodeId.set(root, 0);
  while (queue.length > 0) {
    const n = queue.shift()!;
    nodes.push(n);
    if (!n.terminal) {
      for (const a of n.actions) {
        if (!nodeId.has(a.child)) {
          nodeId.set(a.child, nodeId.size);
          queue.push(a.child);
        }
      }
    }
  }

  const numNodes = nodes.length;
  let totalActs = 0;
  for (const n of nodes) if (!n.terminal) totalActs += n.actions.length;

  const nodeType = new Uint8Array(numNodes);
  const nodeActor = new Uint8Array(numNodes);
  const nodeFolder = new Uint8Array(numNodes);
  const nodePut0 = new Float64Array(numNodes);
  const nodePut1 = new Float64Array(numNodes);
  const nodeActStart = new Int32Array(numNodes);
  const nodeActCount = new Int32Array(numNodes);
  const childNode = new Int32Array(totalActs);
  const actionKind = new Uint8Array(totalActs);

  let actCursor = 0;
  for (let i = 0; i < numNodes; i++) {
    const n = nodes[i];
    nodeType[i] = n.terminal ? (n.termType === "fold" ? 1 : 2) : 0;
    nodeActor[i] = n.actor;
    nodeFolder[i] = n.folder ?? 0;
    nodePut0[i] = n.put0;
    nodePut1[i] = n.put1;
    nodeActStart[i] = actCursor;
    nodeActCount[i] = n.terminal ? 0 : n.actions.length;
    if (!n.terminal) {
      for (const a of n.actions) {
        childNode[actCursor] = nodeId.get(a.child)!;
        actionKind[actCursor] =
          a.kind === "fold" ? 0 : a.kind === "check" ? 1 : a.kind === "call" ? 2 : 3;
        actCursor += 1;
      }
    }
  }

  return {
    nodeType,
    nodeActor,
    nodeFolder,
    nodePut0,
    nodePut1,
    nodeActStart,
    nodeActCount,
    childNode,
    actionKind
  };
}

export function solveHeadsUpSubgame(
  table: PokerTable,
  heroSeatIdx: number,
  tracker?: OpponentTracker,
  rng?: Rng,
  options?: {
    riverIterations?: number;
    turnIterations?: number;
    turnRunoutSamples?: number;
    flopIterations?: number;
    flopRunoutSamples?: number;
    enableTurn?: boolean;
    enableFlop?: boolean;
    enableRnr?: boolean;
    useRangeModel?: boolean;
    useRiverValueNet?: boolean;
    useTurnValueNet?: boolean;
    useSafeGadget?: boolean;
    multiContWeight?: number;
    forceJsFallback?: boolean;
    checkpointDir?: string;
  }
): SubgameSolution | null {
  const street = table.street;
  const allowTurn = Boolean(options?.enableTurn && street === Street.TURN);
  const allowFlop = Boolean(options?.enableFlop && street === Street.FLOP);
  if (street !== Street.RIVER && !allowTurn && !allowFlop) {
    return null;
  }
  const heroSeat = table.seats[heroSeatIdx];
  if (!heroSeat || heroSeat.holeCards.length < 2) return null;

  let oppSeatIdx = -1;
  let activeCount = 0;
  for (const s of table.seats) {
    if (s && s.inHand && !s.folded) {
      activeCount += 1;
      if (s.seatIdx !== heroSeatIdx) oppSeatIdx = s.seatIdx;
    }
  }
  if (activeCount !== 2 || oppSeatIdx < 0) return null;
  const oppSeat = table.seats[oppSeatIdx];
  if (!oppSeat) return null;

  const legal = table.getLegalActions(heroSeatIdx);
  const { liveCombos, range0, range1 } = buildPublicBeliefRanges(
    table,
    heroSeatIdx,
    oppSeatIdx,
    tracker,
    options?.useRangeModel ?? true,
    options?.checkpointDir
  );
  const heroCombo = comboIndex(heroSeat.holeCards[0], heroSeat.holeCards[1]);
  let heroLiveIdx = -1;
  for (let i = 0; i < liveCombos.length; i++) {
    if (liveCombos[i] === heroCombo) {
      heroLiveIdx = i;
      break;
    }
  }
  if (heroLiveIdx < 0) return null;
  if (range0[heroLiveIdx] < 1e-4) {
    range0[heroLiveIdx] = 1e-3;
  }

  const nativeAddon = options?.forceJsFallback ? null : loadNativeDcfrAddon();
  const heroIsIp =
    heroSeatIdx === table.dealerSeat ||
    (table.maxSeats > 2 &&
      ((heroSeatIdx - table.dealerSeat + table.maxSeats) % table.maxSeats) >
        ((oppSeatIdx - table.dealerSeat + table.maxSeats) % table.maxSeats));

  let activeValueNet: RiverValueNet | null = null;
  const runoutCardsList: number[] = [];
  let runoutNorm = 1.0;

  if (street === Street.RIVER) {
    if (table.communityCards.length < 5) return null;
  } else if (street === Street.TURN) {
    if (table.communityCards.length < 4) return null;
    activeValueNet =
      options?.useRiverValueNet !== false
        ? loadRiverValueNetCached(
            options?.checkpointDir
              ? path.join(options.checkpointDir, "river_value_net.json")
              : undefined
          )
        : null;
    if (!activeValueNet && options?.useRiverValueNet !== false) {
      return null;
    }
    const dead = new Uint8Array(52);
    for (const c of table.communityCards) dead[c] = 1;
    for (const c of heroSeat.holeCards) dead[c] = 1;
    const rem: number[] = [];
    for (let c = 0; c < 52; c++) {
      if (dead[c] === 0) rem.push(c);
    }
    // With native C++ kernel, default to ALL 46 exact river runouts (zero Monte Carlo variance!)
    const defaultTurnSamples = nativeAddon ? rem.length : 4;
    const sampleCount = Math.min(rem.length, options?.turnRunoutSamples ?? defaultTurnSamples);
    if (sampleCount >= rem.length) {
      for (let i = 0; i < rem.length; i++) runoutCardsList.push(rem[i]);
    } else {
      const localRng = rng ?? new Rng(table.handNumber * 131 + heroCombo * 17 + 97);
      const bucketSize = rem.length / sampleCount;
      for (let s = 0; s < sampleCount; s++) {
        const lo = Math.floor(s * bucketSize);
        const hi = Math.max(lo, Math.min(rem.length - 1, Math.floor((s + 1) * bucketSize) - 1));
        runoutCardsList.push(rem[localRng.nextInt(lo, hi)]);
      }
    }
    runoutNorm = 46 / 44;
  } else {
    // Street.FLOP depth-limited subgame solving with TurnValueNet at the Turn leaf
    if (table.communityCards.length < 3) return null;
    activeValueNet =
      options?.useTurnValueNet !== false
        ? loadTurnValueNetCached(
            options?.checkpointDir
              ? path.join(options.checkpointDir, "turn_value_net.json")
              : undefined
          )
        : null;
    if (!activeValueNet) return null;
    const dead = new Uint8Array(52);
    for (const c of table.communityCards) dead[c] = 1;
    for (const c of heroSeat.holeCards) dead[c] = 1;
    const rem: number[] = [];
    for (let c = 0; c < 52; c++) {
      if (dead[c] === 0) rem.push(c);
    }
    const defaultFlopSamples = nativeAddon ? 12 : 4;
    const sampleCount = Math.min(rem.length, options?.flopRunoutSamples ?? defaultFlopSamples);
    const localRng = rng ?? new Rng(table.handNumber * 173 + heroCombo * 29 + 53);
    const bucketSize = rem.length / sampleCount;
    for (let s = 0; s < sampleCount; s++) {
      const lo = Math.floor(s * bucketSize);
      const hi = Math.max(lo, Math.min(rem.length - 1, Math.floor((s + 1) * bucketSize) - 1));
      runoutCardsList.push(rem[localRng.nextInt(lo, hi)]);
    }
    runoutNorm = 47 / 45;
  }

  const toCall = legal.callAmount;
  const pot0 = Math.max(table.bigBlind, table.pot - toCall);
  const put0 = 0;
  const put1 = toCall;
  const alreadyCheckedOnStreet =
    toCall === 0 &&
    table.actionHistory.some(
      ([st, sIdx, act]) => st === street && sIdx === oppSeatIdx && act === "check"
    );

  const raisesLeft = toCall === 0 ? 2 : Math.max(0, Math.min(1, 2 - table.raisesThisStreet));
  const root = buildStreetTree(
    0,
    put0,
    put1,
    heroSeat.stack,
    oppSeat.stack,
    pot0,
    table.bigBlind,
    table.currentBet,
    Math.max(table.bigBlind, table.minRaise),
    raisesLeft,
    alreadyCheckedOnStreet,
    true,
    legal,
    heroSeat.betThisStreet,
    street !== Street.RIVER
  );
  if (root.actions.length === 0) return null;

  const k = liveCombos.length;
  const oppProf = tracker && oppSeat.playerId ? tracker.getOpponentProfile(oppSeat.playerId) : null;
  const rnrBias = options?.enableRnr ? deriveRnrBias(oppProf) : null;

  const iters =
    street === Street.RIVER
      ? (options?.riverIterations ?? (nativeAddon ? 56 : 28))
      : street === Street.TURN
        ? (options?.turnIterations ?? (nativeAddon ? 18 : 10))
        : (options?.flopIterations ?? (nativeAddon ? 14 : 8));

  const m = root.actions.length;
  let probs: number[];
  let heroEvChips: number[];

  if (nativeAddon) {
    const flat = flattenSubgameTree(root);
    const res = nativeAddon.solveSubgame({
      ...flat,
      liveCombos,
      range0,
      range1,
      boardPrefix: Int32Array.from(table.communityCards),
      runoutCards: Int32Array.from(runoutCardsList),
      runoutStride: 1,
      runoutNorm,
      pot0,
      stack0: heroSeat.stack,
      stack1: oppSeat.stack,
      bb: table.bigBlind,
      heroIsIp,
      iters,
      heroLiveIdx,
      computeFullEv: false,
      valueNet: activeValueNet
        ? {
            inDim: activeValueNet.inDim,
            h1Dim: activeValueNet.h1Dim,
            h2Dim: activeValueNet.h2Dim,
            w1: activeValueNet.w1,
            b1: activeValueNet.b1,
            w2: activeValueNet.w2,
            b2: activeValueNet.b2,
            w3: activeValueNet.w3,
            b3: activeValueNet.b3
          }
        : null,
      multiContWeight: options?.multiContWeight ?? (street !== Street.RIVER ? 0.15 : 0.0),
      hasRnr: rnrBias !== null,
      rnrFoldShift: rnrBias?.foldShift ?? 0,
      rnrRaiseShift: rnrBias?.raiseShift ?? 0,
      rnrStrength: rnrBias?.strength ?? 0,
      useSafeGadget: options?.useSafeGadget ?? false,
      gadgetSafetyMargin: 0
    });
    probs = res.heroProbs ?? new Array<number>(m).fill(1 / m);
    heroEvChips = res.heroEvBb ?? new Array<number>(m).fill(0);
  } else {
    // Pure TypeScript fallback path
    const views: RankedBoardView[] = [];
    const viewTextures: RiverBoardTexture[] = [];
    if (street === Street.RIVER) {
      views.push(buildRankedBoardView(liveCombos, table.communityCards));
    } else {
      for (const rc of runoutCardsList) {
        const bNext = [...table.communityCards, rc];
        views.push(buildRankedBoardView(liveCombos, bNext, rc));
        viewTextures.push(extractRiverBoardTexture(bNext));
      }
    }
    const leafCtx: LeafEvalContext | null =
      street === Street.RIVER
        ? null
        : {
            stack0: heroSeat.stack,
            stack1: oppSeat.stack,
            heroIsIp,
            viewTextures,
            riverNet: activeValueNet
          };

    initNodeTables(root, k);
    for (let t = 1; t <= iters; t++) {
      const tPos = Math.pow(t, 1.5);
      const posDisc = tPos / (tPos + 1);
      const negDisc = 0.0;
      const iterW = t * t;
      cfrTraverse(root, range0, range1, 0, pot0, liveCombos, views, iterW, posDisc, negDisc, rnrBias, leafCtx);
      cfrTraverse(root, range0, range1, 1, pot0, liveCombos, views, iterW, posDisc, negDisc, rnrBias, leafCtx);
    }

    const stratSum = root.stratSum!;
    const base = heroLiveIdx * m;
    let totalW = 0;
    for (let a = 0; a < m; a++) totalW += Math.max(0, stratSum[base + a]);
    probs = new Array<number>(m);
    if (totalW > 1e-12) {
      for (let a = 0; a < m; a++) probs[a] = Math.max(0, stratSum[base + a]) / totalW;
    } else {
      for (let a = 0; a < m; a++) probs[a] = 1 / m;
    }

    heroEvChips = new Array<number>(m);
    let heroOppMass = 0;
    {
      const hc1 = COMBO_C1[heroCombo];
      const hc2 = COMBO_C2[heroCombo];
      for (let i = 0; i < k; i++) {
        const c = liveCombos[i];
        if (
          COMBO_C1[c] === hc1 ||
          COMBO_C1[c] === hc2 ||
          COMBO_C2[c] === hc1 ||
          COMBO_C2[c] === hc2
        ) {
          continue;
        }
        heroOppMass += range1[i];
      }
    }
    const evNorm = Math.max(1e-9, heroOppMass) * Math.max(1, table.bigBlind);

    const evalAvgStrategy = (
      node: SubgameNode,
      reach0: Float64Array,
      reach1: Float64Array
    ): Float64Array => {
      const vals = new Float64Array(k);
      if (node.terminal) {
        if (node.termType === "fold") {
          const winner = node.folder === 0 ? 1 : 0;
          const payoff = winner === 0 ? pot0 + node.put1 : -node.put0;
          computeFoldValues(liveCombos, reach1, payoff, vals);
        } else if (leafCtx && leafCtx.riverNet) {
          const curPot = pot0 + node.put0 + node.put1;
          const rem0 = Math.max(0, leafCtx.stack0 - node.put0);
          const rem1 = Math.max(0, leafCtx.stack1 - node.put1);
          const effStackRem = Math.min(rem0, rem1);
          const scale = runoutNorm / views.length;
          for (let v = 0; v < views.length; v++) {
            accumulateRiverNetLeafValues(
              views[v],
              liveCombos,
              reach0,
              reach1,
              curPot,
              node.put0,
              effStackRem,
              leafCtx.heroIsIp ? 1 : 0,
              leafCtx.viewTextures[v],
              leafCtx.riverNet,
              vals,
              scale
            );
          }
        } else {
          const winPayoff = pot0 + node.put1;
          const tiePayoff = 0.5 * (pot0 + node.put1 - node.put0);
          const lossPayoff = -node.put0;
          const scale = runoutNorm / views.length;
          for (let v = 0; v < views.length; v++) {
            accumulateShowdownValues(
              views[v],
              liveCombos,
              reach1,
              winPayoff,
              tiePayoff,
              lossPayoff,
              vals,
              scale
            );
          }
        }
        return vals;
      }
      const nm = node.actions.length;
      const sSum = node.stratSum!;
      const avgStrat = new Float64Array(k * nm);
      for (let i = 0; i < k; i++) {
        const b = i * nm;
        let sum = 0;
        for (let a = 0; a < nm; a++) sum += Math.max(0, sSum[b + a]);
        if (sum > 1e-12) {
          const inv = 1 / sum;
          for (let a = 0; a < nm; a++) avgStrat[b + a] = Math.max(0, sSum[b + a]) * inv;
        } else {
          const u = 1 / nm;
          for (let a = 0; a < nm; a++) avgStrat[b + a] = u;
        }
      }
      if (node.actor === 1 && rnrBias) {
        applyRnrBiasToStrategy(avgStrat, node, k, rnrBias);
      }
      const actorReach = node.actor === 0 ? reach0 : reach1;
      for (let a = 0; a < nm; a++) {
        const nextR = new Float64Array(k);
        for (let i = 0; i < k; i++) nextR[i] = actorReach[i] * avgStrat[i * nm + a];
        const cv = evalAvgStrategy(
          node.actions[a].child,
          node.actor === 0 ? nextR : reach0,
          node.actor === 1 ? nextR : reach1
        );
        if (node.actor === 0) {
          for (let i = 0; i < k; i++) vals[i] += avgStrat[i * nm + a] * cv[i];
        } else {
          for (let i = 0; i < k; i++) vals[i] += cv[i];
        }
      }
      return vals;
    };

    for (let a = 0; a < m; a++) {
      const cv = evalAvgStrategy(root.actions[a].child, range0, range1);
      heroEvChips[a] = cv[heroLiveIdx] / evNorm;
    }
  }

  const localRng = rng ?? new Rng(table.handNumber * 997 + heroCombo * 31 + 7);
  const pick = localRng.next();
  let acc = 0;
  let chosenIdx = 0;
  for (let a = 0; a < m; a++) {
    acc += probs[a];
    if (pick <= acc) {
      chosenIdx = a;
      break;
    }
  }

  const spec = root.actions[chosenIdx];
  const concreteAmt =
    spec.kind === "raise"
      ? Math.max(legal.minRaiseTo, Math.min(legal.maxRaiseTo, spec.amount))
      : 0;

  return {
    street,
    heroComboIdx: heroCombo,
    actions: root.actions.map((a, idx) => ({
      kind: a.kind,
      amount:
        a.kind === "raise"
          ? Math.max(legal.minRaiseTo, Math.min(legal.maxRaiseTo, a.amount))
          : 0,
      prob: probs[idx],
      evBb: heroEvChips[idx],
      neuralIdx: a.neuralIdx
    })),
    chosenAction: [spec.kind, concreteAmt],
    chosenNeuralIdx: spec.neuralIdx,
    iterations: iters,
    activeCombos: k
  };
}

export interface RiverValueTrainingRow {
  features: Float64Array;
  targetDelta: number;
  weight: number;
}

function extractValueTrainingRowsFromEv(
  board: readonly number[],
  liveCombos: Int16Array,
  range0: Float64Array,
  range1: Float64Array,
  ev0: Float64Array,
  ev1: Float64Array,
  pot: number,
  effStack: number
): RiverValueTrainingRow[] {
  const k = liveCombos.length;
  const view = buildRankedBoardView(liveCombos, board);
  const tex = extractRiverBoardTexture(board);
  const spr = effStack / Math.max(1, pot);
  const sprNorm = Math.log1p(Math.min(12, spr)) / Math.log1p(12);
  const rows: RiverValueTrainingRow[] = [];

  const extractPlayerRows = (
    selfReach: Float64Array,
    oppReach: Float64Array,
    evArr: Float64Array,
    isIp: number
  ) => {
    SCRATCH_CARD_MASS.fill(0);
    SCRATCH_WIN_MASS.fill(0);
    SCRATCH_TIE_MASS.fill(0);
    SCRATCH_TOP15_OPP_CARD.fill(0);
    let totalOpp = 0;
    let totalSelf = 0;
    for (let i = 0; i < k; i++) {
      const w = oppReach[i];
      if (w > 0) {
        const c = liveCombos[i];
        totalOpp += w;
        SCRATCH_CARD_MASS[COMBO_C1[c]] += w;
        SCRATCH_CARD_MASS[COMBO_C2[c]] += w;
      }
      totalSelf += selfReach[i];
    }
    const invSelf = 1 / Math.max(1e-12, totalSelf);
    const invOpp = 1 / Math.max(1e-12, totalOpp);
    const top15Start = Math.floor(k * 0.85);
    let selfTop15 = 0;
    let oppTop15 = 0;
    let selfCum = 0;
    let winMass = 0;
    let eqSum = 0;
    let wSum = 0;

    for (let g = 0; g < view.groupCount; g++) {
      const gs = view.groupStart[g];
      const ge = view.groupEnd[g];
      let tieMass = 0;
      let selfGM = 0;
      for (let pos = gs; pos < ge; pos++) {
        const idx = view.order[pos];
        selfGM += selfReach[idx];
        const w = oppReach[idx];
        if (w > 0) {
          const c = liveCombos[idx];
          tieMass += w;
          SCRATCH_TIE_MASS[COMBO_C1[c]] += w;
          SCRATCH_TIE_MASS[COMBO_C2[c]] += w;
        }
        if (pos >= top15Start) {
          selfTop15 += selfReach[idx];
          if (w > 0) {
            oppTop15 += w;
            const c = liveCombos[idx];
            SCRATCH_TOP15_OPP_CARD[COMBO_C1[c]] += w;
            SCRATCH_TOP15_OPP_CARD[COMBO_C2[c]] += w;
          }
        }
      }
      const pct = (selfCum + 0.5 * selfGM) * invSelf;
      for (let pos = gs; pos < ge; pos++) {
        const idx = view.order[pos];
        const c = liveCombos[idx];
        const a = COMBO_C1[c];
        const b = COMBO_C2[c];
        const selfW = oppReach[idx];
        const tot = totalOpp - SCRATCH_CARD_MASS[a] - SCRATCH_CARD_MASS[b] + selfW;
        const win = winMass - SCRATCH_WIN_MASS[a] - SCRATCH_WIN_MASS[b];
        const tie = tieMass - SCRATCH_TIE_MASS[a] - SCRATCH_TIE_MASS[b] + selfW;
        SCRATCH_TOT_K[idx] = tot;
        SCRATCH_WIN_K[idx] = win;
        SCRATCH_TIE_K[idx] = tie;
        SCRATCH_SELF_PCT_K[idx] = pct;
        if (tot > 1e-12 && selfReach[idx] > 0) {
          eqSum += selfReach[idx] * ((win + 0.5 * tie) / tot);
          wSum += selfReach[idx];
        }
      }
      selfCum += selfGM;
      winMass += tieMass;
      for (let pos = gs; pos < ge; pos++) {
        const idx = view.order[pos];
        const w = oppReach[idx];
        if (w > 0) {
          const c = liveCombos[idx];
          SCRATCH_WIN_MASS[COMBO_C1[c]] += w;
          SCRATCH_WIN_MASS[COMBO_C2[c]] += w;
          SCRATCH_TIE_MASS[COMBO_C1[c]] = 0;
          SCRATCH_TIE_MASS[COMBO_C2[c]] = 0;
        }
      }
    }

    const rangeAdv = clamp((wSum > 1e-12 ? eqSum / wSum : 0.5) - 0.5, -0.5, 0.5);
    const sTopF = clamp(selfTop15 * invSelf, 0, 1);
    const oTopF = clamp(oppTop15 * invOpp, 0, 1);
    const nutAdv = clamp(sTopF - oTopF, -1, 1);
    const invOppTop15 = oppTop15 > 1e-12 ? 1 / oppTop15 : 0;

    for (let i = 0; i < k; i++) {
      const tot = SCRATCH_TOT_K[i];
      if (tot <= 1e-9 || selfReach[i] <= 1e-7) continue;
      const invT = 1 / tot;
      const winF = SCRATCH_WIN_K[i] * invT;
      const tieF = SCRATCH_TIE_K[i] * invT;
      const eq = winF + 0.5 * tieF;
      const trueEvFrac = evArr[i] / (tot * Math.max(1, pot));
      const delta = clamp(trueEvFrac - eq, -0.85, 0.85);
      const c = liveCombos[i];
      const blocked = clamp(
        (SCRATCH_TOP15_OPP_CARD[COMBO_C1[c]] + SCRATCH_TOP15_OPP_CARD[COMBO_C2[c]]) * invOppTop15,
        0,
        1
      );
      const feat = new Float64Array(RIVER_VAL_IN_DIM);
      feat[0] = eq;
      feat[1] = eq * eq;
      feat[2] = winF;
      feat[3] = tieF;
      feat[4] = SCRATCH_SELF_PCT_K[i];
      feat[5] = blocked;
      feat[6] = sprNorm;
      feat[7] = isIp;
      feat[8] = rangeAdv;
      feat[9] = nutAdv;
      feat[10] = sTopF;
      feat[11] = oTopF;
      feat[12] = tex.flush3;
      feat[13] = tex.flush4;
      feat[14] = tex.paired;
      feat[15] = tex.straight4;
      rows.push({
        features: feat,
        targetDelta: delta,
        weight: Math.max(0.15, Math.min(4.0, selfReach[i] * k))
      });
    }
  };

  extractPlayerRows(range0, range1, ev0, 0);
  extractPlayerRows(range1, range0, ev1, 1);
  return rows;
}

export function solveRiverForValueNetTraining(
  board5: readonly number[],
  pot: number,
  effStack: number,
  bb: number,
  range0In: Float64Array,
  range1In: Float64Array,
  iters = 44
): RiverValueTrainingRow[] {
  const boardDead = new Uint8Array(52);
  for (const c of board5) boardDead[c] = 1;
  const liveList: number[] = [];
  for (let c = 0; c < NUM_COMBOS; c++) {
    if (boardDead[COMBO_C1[c]] === 0 && boardDead[COMBO_C2[c]] === 0) {
      liveList.push(c);
    }
  }
  const liveCombos = Int16Array.from(liveList);
  const k = liveCombos.length;
  const range0 = new Float64Array(k);
  const range1 = new Float64Array(k);
  let s0 = 0;
  let s1 = 0;
  for (let i = 0; i < k; i++) {
    range0[i] = range0In[i];
    range1[i] = range1In[i];
    s0 += range0[i];
    s1 += range1[i];
  }
  for (let i = 0; i < k; i++) {
    range0[i] /= Math.max(1e-12, s0);
    range1[i] /= Math.max(1e-12, s1);
  }

  const root = buildStreetTree(0, 0, 0, effStack, effStack, pot, bb, 0, bb, 2, false, false);
  if (root.actions.length === 0) return [];

  const nativeAddon = loadNativeDcfrAddon();
  if (nativeAddon) {
    const flat = flattenSubgameTree(root);
    const res = nativeAddon.solveSubgame({
      ...flat,
      liveCombos,
      range0,
      range1,
      boardPrefix: Int32Array.from(board5),
      runoutCards: new Int32Array(0),
      runoutStride: 1,
      runoutNorm: 1.0,
      pot0: pot,
      stack0: effStack,
      stack1: effStack,
      bb,
      heroIsIp: false,
      iters,
      heroLiveIdx: -1,
      computeFullEv: true,
      useSafeGadget: false
    });
    if (res.ev0 && res.ev1) {
      return extractValueTrainingRowsFromEv(board5, liveCombos, range0, range1, res.ev0, res.ev1, pot, effStack);
    }
  }

  const view = buildRankedBoardView(liveCombos, board5);
  const views = [view];
  initNodeTables(root, k);

  for (let t = 1; t <= iters; t++) {
    const tPos = Math.pow(t, 1.5);
    const posDisc = tPos / (tPos + 1);
    const iterW = t * t;
    cfrTraverse(root, range0, range1, 0, pot, liveCombos, views, iterW, posDisc, 0, null, null);
    cfrTraverse(root, range0, range1, 1, pot, liveCombos, views, iterW, posDisc, 0, null, null);
  }

  const evalPlayerEv = (
    node: SubgameNode,
    r0: Float64Array,
    r1: Float64Array,
    player: 0 | 1
  ): Float64Array => {
    const vals = new Float64Array(k);
    if (node.terminal) {
      const oppR = player === 0 ? r1 : r0;
      if (node.termType === "fold") {
        const winner = node.folder === 0 ? 1 : 0;
        const payoff =
          player === winner
            ? pot + (player === 0 ? node.put1 : node.put0)
            : -(player === 0 ? node.put0 : node.put1);
        computeFoldValues(liveCombos, oppR, payoff, vals);
      } else {
        const heroPut = player === 0 ? node.put0 : node.put1;
        const oppPut = player === 0 ? node.put1 : node.put0;
        accumulateShowdownValues(
          view,
          liveCombos,
          oppR,
          pot + oppPut,
          0.5 * (pot + oppPut - heroPut),
          -heroPut,
          vals,
          1
        );
      }
      return vals;
    }
    const nm = node.actions.length;
    const sSum = node.stratSum!;
    const avg = new Float64Array(k * nm);
    for (let i = 0; i < k; i++) {
      const b = i * nm;
      let sum = 0;
      for (let a = 0; a < nm; a++) sum += Math.max(0, sSum[b + a]);
      if (sum > 1e-12) {
        const inv = 1 / sum;
        for (let a = 0; a < nm; a++) avg[b + a] = Math.max(0, sSum[b + a]) * inv;
      } else {
        const u = 1 / nm;
        for (let a = 0; a < nm; a++) avg[b + a] = u;
      }
    }
    const actR = node.actor === 0 ? r0 : r1;
    for (let a = 0; a < nm; a++) {
      const nextR = new Float64Array(k);
      for (let i = 0; i < k; i++) nextR[i] = actR[i] * avg[i * nm + a];
      const cv = evalPlayerEv(
        node.actions[a].child,
        node.actor === 0 ? nextR : r0,
        node.actor === 1 ? nextR : r1,
        player
      );
      if (node.actor === player) {
        for (let i = 0; i < k; i++) vals[i] += avg[i * nm + a] * cv[i];
      } else {
        for (let i = 0; i < k; i++) vals[i] += cv[i];
      }
    }
    return vals;
  };

  const ev0 = evalPlayerEv(root, range0, range1, 0);
  const ev1 = evalPlayerEv(root, range0, range1, 1);
  return extractValueTrainingRowsFromEv(board5, liveCombos, range0, range1, ev0, ev1, pot, effStack);
}

// ReBeL recursive Turn subgame solver for training TurnValueNet:
// Solves the Turn street over all 48 remaining river cards using RiverValueNet at the River leaves,
// then extracts exact counterfactual value residuals for each 6-card Turn state!
export function solveTurnForValueNetTraining(
  board4: readonly number[],
  pot: number,
  effStack: number,
  bb: number,
  range0In: Float64Array,
  range1In: Float64Array,
  riverNet: RiverValueNet,
  iters = 16
): RiverValueTrainingRow[] {
  const nativeAddon = loadNativeDcfrAddon();
  if (!nativeAddon) return [];

  const boardDead = new Uint8Array(52);
  for (const c of board4) boardDead[c] = 1;
  const liveList: number[] = [];
  for (let c = 0; c < NUM_COMBOS; c++) {
    if (boardDead[COMBO_C1[c]] === 0 && boardDead[COMBO_C2[c]] === 0) {
      liveList.push(c);
    }
  }
  const liveCombos = Int16Array.from(liveList);
  const k = liveCombos.length;
  const range0 = new Float64Array(k);
  const range1 = new Float64Array(k);
  let s0 = 0;
  let s1 = 0;
  for (let i = 0; i < k; i++) {
    range0[i] = range0In[i];
    range1[i] = range1In[i];
    s0 += range0[i];
    s1 += range1[i];
  }
  for (let i = 0; i < k; i++) {
    range0[i] /= Math.max(1e-12, s0);
    range1[i] /= Math.max(1e-12, s1);
  }

  const runouts: number[] = [];
  for (let c = 0; c < 52; c++) {
    if (boardDead[c] === 0) runouts.push(c);
  }

  const root = buildStreetTree(0, 0, 0, effStack, effStack, pot, bb, 0, bb, 2, false, false, undefined, 0, true);
  if (root.actions.length === 0) return [];
  const flat = flattenSubgameTree(root);

  // Average over all 48 remaining river cards; for any fixed (hero, opp) pair, 44 of 48 don't collide -> norm = 48/44
  const res = nativeAddon.solveSubgame({
    ...flat,
    liveCombos,
    range0,
    range1,
    boardPrefix: Int32Array.from(board4),
    runoutCards: Int32Array.from(runouts),
    runoutStride: 1,
    runoutNorm: 48 / 44,
    pot0: pot,
    stack0: effStack,
    stack1: effStack,
    bb,
    heroIsIp: false,
    iters,
    heroLiveIdx: -1,
    computeFullEv: true,
    valueNet: {
      inDim: riverNet.inDim,
      h1Dim: riverNet.h1Dim,
      h2Dim: riverNet.h2Dim,
      w1: riverNet.w1,
      b1: riverNet.b1,
      w2: riverNet.w2,
      b2: riverNet.b2,
      w3: riverNet.w3,
      b3: riverNet.b3
    },
    multiContWeight: 0.1,
    useSafeGadget: false
  });
  if (!res.ev0 || !res.ev1) return [];
  return extractValueTrainingRowsFromEv(board4, liveCombos, range0, range1, res.ev0, res.ev1, pot, effStack);
}


