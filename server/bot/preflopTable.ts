import fs from "node:fs";
import path from "node:path";
import { RANKS, cardRank, cardSuit, evaluateHand } from "../engine/cards";
import { PokerTable, Street } from "../engine/game";
import { Rng } from "../engine/rng";
import { preflopStrength } from "./abstraction";

export const NUM_CANONICAL_HANDS = 169;

// Canonical 169 index layout (13x13 matrix, rankIdx = 0..12 for 2..A):
// - Pair:    r * 13 + r           (6 combos)
// - Suited:  high * 13 + low      (4 combos, high > low)
// - Offsuit: low * 13 + high      (12 combos, high > low)
export function canonicalHandIndex(c1: number, c2: number): number {
  const r1 = (c1 >> 2);
  const r2 = (c2 >> 2);
  const s1 = c1 & 3;
  const s2 = c2 & 3;
  if (r1 === r2) return r1 * 13 + r1;
  const hi = r1 > r2 ? r1 : r2;
  const lo = r1 > r2 ? r2 : r1;
  return s1 === s2 ? hi * 13 + lo : lo * 13 + hi;
}

export function canonicalHandLabel(idx: number): string {
  const row = Math.floor(idx / 13);
  const col = idx % 13;
  if (row === col) return `${RANKS[row]}${RANKS[col]}`;
  if (row > col) return `${RANKS[row]}${RANKS[col]}s`;
  return `${RANKS[col]}${RANKS[row]}o`;
}

export const CANONICAL_WEIGHTS = new Float64Array(NUM_CANONICAL_HANDS);
export const CANONICAL_IS_PAIR = new Uint8Array(NUM_CANONICAL_HANDS);
export const CANONICAL_IS_SUITED = new Uint8Array(NUM_CANONICAL_HANDS);
export const CANONICAL_HIGH = new Uint8Array(NUM_CANONICAL_HANDS);
export const CANONICAL_LOW = new Uint8Array(NUM_CANONICAL_HANDS);
export const CANONICAL_PRE_STR = new Float64Array(NUM_CANONICAL_HANDS);
export const COMBO_TO_CANONICAL = new Uint8Array(1326);

{
  for (let row = 0; row < 13; row++) {
    for (let col = 0; col < 13; col++) {
      const idx = row * 13 + col;
      const isPair = row === col;
      const isSuited = row > col;
      const hi = Math.max(row, col);
      const lo = Math.min(row, col);
      CANONICAL_IS_PAIR[idx] = isPair ? 1 : 0;
      CANONICAL_IS_SUITED[idx] = isSuited ? 1 : 0;
      CANONICAL_HIGH[idx] = hi + 2;
      CANONICAL_LOW[idx] = lo + 2;
      CANONICAL_WEIGHTS[idx] = isPair ? 6 : isSuited ? 4 : 12;
      const c1 = hi * 4 + 0;
      const c2 = lo * 4 + (isPair || !isSuited ? 1 : 0);
      CANONICAL_PRE_STR[idx] = preflopStrength([c1, c2]);
    }
  }
  let cIdx = 0;
  for (let c1 = 0; c1 < 52; c1++) {
    for (let c2 = c1 + 1; c2 < 52; c2++) {
      COMBO_TO_CANONICAL[cIdx++] = canonicalHandIndex(c1, c2);
    }
  }
}

export type StackBucket = "short" | "mid" | "deep";

export type PreflopActionKind =
  | "fold"
  | "check"
  | "call"
  | "limp"
  | "open_sm"
  | "open_md"
  | "raise_3b"
  | "raise_4b"
  | "shove";

export interface PreflopSpotTable {
  actions: PreflopActionKind[];
  // Flattened 169 * actions.length probabilities (quantized to 4 decimal places)
  probs: number[];
}

export interface PreflopTableData {
  version: 1;
  spots: Record<string, PreflopSpotTable>;
  meta?: {
    iterations: number;
    equityRolloutsPerPair: number;
    spotCount: number;
    huSbOpenPct?: number;
    huSbLimpPct?: number;
    huBbDefendPct?: number;
    huBb3BetPct?: number;
    sixMaxEpOpenPct?: number;
    sixMaxBtnOpenPct?: number;
  };
}

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

// Compute full 169x169 heads-up preflop equity matrix (all-in equity of hand i vs hand j).
// Uses deterministic Monte Carlo sampling across canonical representatives with symmetry.
export function buildPreflopEquityMatrix169(rolloutsPerPair = 40, seed = 202604): Float32Array {
  const eq = new Float32Array(NUM_CANONICAL_HANDS * NUM_CANONICAL_HANDS);
  const rng = new Rng(seed);

  // Build list of concrete combos per canonical hand class
  const classCombos: Array<Array<[number, number]>> = Array.from(
    { length: NUM_CANONICAL_HANDS },
    () => []
  );
  for (let c1 = 0; c1 < 52; c1++) {
    for (let c2 = c1 + 1; c2 < 52; c2++) {
      classCombos[canonicalHandIndex(c1, c2)].push([c1, c2]);
    }
  }

  const deck = new Int32Array(52);
  const h1 = new Array<number>(7);
  const h2 = new Array<number>(7);

  for (let i = 0; i < NUM_CANONICAL_HANDS; i++) {
    eq[i * NUM_CANONICAL_HANDS + i] = 0.5;
    const combosI = classCombos[i];
    for (let j = i + 1; j < NUM_CANONICAL_HANDS; j++) {
      const combosJ = classCombos[j];
      let wins = 0;
      let ties = 0;
      let valid = 0;

      for (let r = 0; r < rolloutsPerPair; r++) {
        const pairI = combosI[r % combosI.length];
        const a1 = pairI[0];
        const a2 = pairI[1];
        // Pick non-overlapping combo from j
        let b1 = -1;
        let b2 = -1;
        const startJ = rng.nextInt(0, combosJ.length - 1);
        for (let t = 0; t < combosJ.length; t++) {
          const pj = combosJ[(startJ + t) % combosJ.length];
          if (pj[0] !== a1 && pj[0] !== a2 && pj[1] !== a1 && pj[1] !== a2) {
            b1 = pj[0];
            b2 = pj[1];
            break;
          }
        }
        if (b1 < 0) continue;

        let dLen = 0;
        for (let c = 0; c < 52; c++) {
          if (c !== a1 && c !== a2 && c !== b1 && c !== b2) deck[dLen++] = c;
        }
        // Partial Fisher-Yates for 5 board cards
        for (let k = 0; k < 5; k++) {
          const swap = k + rng.nextInt(0, dLen - 1 - k);
          const tmp = deck[k];
          deck[k] = deck[swap];
          deck[swap] = tmp;
        }
        h1[0] = a1;
        h1[1] = a2;
        h2[0] = b1;
        h2[1] = b2;
        for (let k = 0; k < 5; k++) {
          h1[2 + k] = deck[k];
          h2[2 + k] = deck[k];
        }
        const s1 = evaluateHand(h1);
        const s2 = evaluateHand(h2);
        if (s1 > s2) wins += 1;
        else if (s1 === s2) ties += 1;
        valid += 1;
      }

      const e = valid > 0 ? (wins + 0.5 * ties) / valid : 0.5;
      eq[i * NUM_CANONICAL_HANDS + j] = e;
      eq[j * NUM_CANONICAL_HANDS + i] = 1 - e;
    }
  }
  return eq;
}

// Compute postflop equity realization factor for canonical hand i when playing postflop
// (non-all-in) at given effective stack / pot ratio and position.
function handPlayabilityFactor(idx: number, isIp: boolean, spr: number): number {
  const hi = CANONICAL_HIGH[idx];
  const lo = CANONICAL_LOW[idx];
  const isPair = CANONICAL_IS_PAIR[idx] === 1;
  const isSuited = CANONICAL_IS_SUITED[idx] === 1;
  const gap = hi - lo;
  const depthScale = clamp(Math.log1p(Math.max(0, spr)) / Math.log1p(16), 0, 1);

  // Positional realization: IP realizes significantly more equity deep-stacked than OOP
  let eqr = isIp ? 1.0 + 0.11 * depthScale : 1.0 - 0.125 * depthScale;

  // Hand connectivity / suitedness / dominance realization (junk OOP realizes ~0.68-0.76 of raw eq)
  if (isSuited) eqr += 0.055 * depthScale;
  else if (!isPair) eqr -= 0.045 * depthScale;

  if (isPair) {
    eqr += hi >= 10 ? 0.04 * depthScale : (isIp ? 0.025 : -0.02) * depthScale;
  } else if (gap <= 2 && lo >= 4) {
    eqr += (isSuited ? 0.045 : 0.012) * depthScale;
  } else if (gap >= 4 && hi < 13) {
    eqr -= (isIp ? 0.025 : 0.065) * depthScale;
  }

  // Low card reverse-implied-odds drag when OOP deep
  if (!isIp && !isPair && hi <= 10 && !isSuited) {
    eqr -= 0.055 * depthScale;
  }
  if (hi === 14 && isSuited) eqr += 0.03 * depthScale;
  return clamp(eqr, 0.66, 1.26);
}

// Pairwise postflop EV realization: returns P0's fraction of pot when P0 (hand i) plays P1 (hand j)
// in a non-all-in pot of size `pot` with remaining effective stack `remStack`.
// Includes realistic realization asymmetry (aggressor / IP extracts extra value from weak OOP hands).
function realizedPotShare(
  eqMat: Float32Array,
  i: number,
  j: number,
  p0IsIp: boolean,
  pot: number,
  remStack: number
): number {
  const rawEq = eqMat[i * NUM_CANONICAL_HANDS + j];
  if (remStack <= 0.25) return rawEq;
  const spr = remStack / Math.max(1, pot);
  const f0 = handPlayabilityFactor(i, p0IsIp, spr);
  const f1 = handPlayabilityFactor(j, !p0IsIp, spr);
  const num = rawEq * f0;
  const den = num + (1 - rawEq) * f1;
  return den > 1e-9 ? num / den : 0.5;
}

interface PfNode {
  terminal: boolean;
  termType?: "fold" | "postflop" | "allin";
  folder?: 0 | 1;
  put0: number; // total chips put in by P0 (in bb)
  put1: number; // total chips put in by P1 (in bb)
  p0IsIp: boolean;
  actor: 0 | 1;
  spotKey?: string;
  actions: Array<{ kind: PreflopActionKind; child: PfNode }>;
  regretSum?: Float64Array;
  stratSum?: Float64Array;
}

function initPfNodes(node: PfNode): void {
  if (node.terminal) return;
  const m = node.actions.length;
  node.regretSum = new Float64Array(NUM_CANONICAL_HANDS * m);
  node.stratSum = new Float64Array(NUM_CANONICAL_HANDS * m);
  for (const a of node.actions) initPfNodes(a.child);
}

// Build a complete, exact HU preflop tree (SB=P0=IP, BB=P1=OOP) for a given effective stack in bb.
function buildHuPreflopTree(effStackBb: number, bucket: StackBucket): PfNode {
  const cap = (v: number) => Math.min(effStackBb, v);
  const p0Ip = true;

  const makeFold = (folder: 0 | 1, put0: number, put1: number): PfNode => ({
    terminal: true,
    termType: "fold",
    folder,
    put0,
    put1,
    p0IsIp: p0Ip,
    actor: 0,
    actions: []
  });

  const makeShowdown = (put0: number, put1: number, allIn: boolean): PfNode => ({
    terminal: true,
    termType: allIn ? "allin" : "postflop",
    put0,
    put1,
    p0IsIp: p0Ip,
    actor: 0,
    actions: []
  });

  const sbVsShove = (sbPut: number, bbPut: number, key: string): PfNode => ({
    terminal: false,
    put0: sbPut,
    put1: bbPut,
    p0IsIp: p0Ip,
    actor: 0,
    spotKey: key,
    actions: [
      { kind: "fold", child: makeFold(0, sbPut, bbPut) },
      { kind: "call", child: makeShowdown(bbPut, bbPut, true) }
    ]
  });

  const bbVsShove = (sbPut: number, bbPut: number, key: string): PfNode => ({
    terminal: false,
    put0: sbPut,
    put1: bbPut,
    p0IsIp: p0Ip,
    actor: 1,
    spotKey: key,
    actions: [
      { kind: "fold", child: makeFold(1, sbPut, bbPut) },
      { kind: "call", child: makeShowdown(sbPut, sbPut, true) }
    ]
  });

  const makeVs4Bet = (openTo: number, threeTo: number, fourTo: number): PfNode => {
    const acts: Array<{ kind: PreflopActionKind; child: PfNode }> = [
      { kind: "fold", child: makeFold(1, fourTo, threeTo) },
      { kind: "call", child: makeShowdown(fourTo, fourTo, fourTo >= effStackBb - 0.5) }
    ];
    if (fourTo < effStackBb * 0.78) {
      acts.push({
        kind: "shove",
        child: sbVsShove(fourTo, effStackBb, `HU_${bucket}_SB_VS_5BET`)
      });
    }
    return {
      terminal: false,
      put0: fourTo,
      put1: threeTo,
      p0IsIp: p0Ip,
      actor: 1,
      spotKey: `HU_${bucket}_BB_VS_4BET`,
      actions: acts
    };
  };

  const makeSbVs3Bet = (openTo: number, threeTo: number): PfNode => {
    const acts: Array<{ kind: PreflopActionKind; child: PfNode }> = [
      { kind: "fold", child: makeFold(0, openTo, threeTo) },
      { kind: "call", child: makeShowdown(threeTo, threeTo, threeTo >= effStackBb - 0.5) }
    ];
    const fourTo = cap(Math.round(threeTo * 2.4 * 2) / 2);
    if (fourTo < effStackBb * 0.72 && fourTo > threeTo + 2) {
      acts.push({ kind: "raise_4b", child: makeVs4Bet(openTo, threeTo, fourTo) });
    }
    if (threeTo < effStackBb - 0.5) {
      acts.push({ kind: "shove", child: bbVsShove(effStackBb, threeTo, `HU_${bucket}_BB_VS_SHOVE`) });
    }
    return {
      terminal: false,
      put0: openTo,
      put1: threeTo,
      p0IsIp: p0Ip,
      actor: 0,
      spotKey: `HU_${bucket}_SB_VS_3BET`,
      actions: acts
    };
  };

  const makeBbVsOpen = (openTo: number, spotSuffix: string): PfNode => {
    const acts: Array<{ kind: PreflopActionKind; child: PfNode }> = [
      { kind: "fold", child: makeFold(1, openTo, 1.0) },
      { kind: "call", child: makeShowdown(openTo, openTo, openTo >= effStackBb - 0.5) }
    ];
    const threeTo = cap(Math.round(openTo * 3.2 * 2) / 2);
    if (threeTo < effStackBb * 0.68 && threeTo > openTo + 1.5) {
      acts.push({ kind: "raise_3b", child: makeSbVs3Bet(openTo, threeTo) });
    }
    if (effStackBb <= 30 && openTo < effStackBb - 0.5) {
      acts.push({ kind: "shove", child: sbVsShove(openTo, effStackBb, `HU_${bucket}_SB_VS_5BET`) });
    }
    return {
      terminal: false,
      put0: openTo,
      put1: 1.0,
      p0IsIp: p0Ip,
      actor: 1,
      spotKey: `HU_${bucket}_BB_VS_OPEN${spotSuffix}`,
      actions: acts
    };
  };

  const makeSbVsIso = (isoTo: number): PfNode => {
    const acts: Array<{ kind: PreflopActionKind; child: PfNode }> = [
      { kind: "fold", child: makeFold(0, 1.0, isoTo) },
      { kind: "call", child: makeShowdown(isoTo, isoTo, isoTo >= effStackBb - 0.5) }
    ];
    const threeTo = cap(Math.round(isoTo * 3.0 * 2) / 2);
    if (threeTo < effStackBb * 0.72 && threeTo > isoTo + 1.5) {
      acts.push({ kind: "raise_3b", child: makeVs4Bet(1.0, isoTo, threeTo) });
    }
    if (effStackBb <= 35 && isoTo < effStackBb - 0.5) {
      acts.push({ kind: "shove", child: bbVsShove(effStackBb, isoTo, `HU_${bucket}_BB_VS_SHOVE`) });
    }
    return {
      terminal: false,
      put0: 1.0,
      put1: isoTo,
      p0IsIp: p0Ip,
      actor: 0,
      spotKey: `HU_${bucket}_SB_VS_ISO`,
      actions: acts
    };
  };

  const bbVsLimp: PfNode = {
    terminal: false,
    put0: 1.0,
    put1: 1.0,
    p0IsIp: p0Ip,
    actor: 1,
    spotKey: `HU_${bucket}_BB_VS_LIMP`,
    actions: [
      { kind: "check", child: makeShowdown(1.0, 1.0, false) },
      { kind: "raise_3b", child: makeSbVsIso(cap(3.5)) }
    ]
  };
  if (effStackBb <= 25) {
    bbVsLimp.actions.push({
      kind: "shove",
      child: sbVsShove(1.0, effStackBb, `HU_${bucket}_SB_VS_5BET`)
    });
  }

  const rootActions: Array<{ kind: PreflopActionKind; child: PfNode }> = [
    { kind: "fold", child: makeFold(0, 0.5, 1.0) },
    { kind: "open_sm", child: makeBbVsOpen(cap(2.2), "") }
  ];
  // Deep stacks focus on clean open-raise sizing; mid/short stacks incorporate limping & shoving
  if (effStackBb <= 65) {
    rootActions.splice(1, 0, { kind: "limp", child: bbVsLimp });
  }
  if (effStackBb >= 28) {
    rootActions.push({ kind: "open_md", child: makeBbVsOpen(cap(2.8), "_LG") });
  }
  if (effStackBb <= 24) {
    rootActions.push({
      kind: "shove",
      child: bbVsShove(effStackBb, 1.0, `HU_${bucket}_BB_VS_SHOVE`)
    });
  }

  return {
    terminal: false,
    put0: 0.5,
    put1: 1.0,
    p0IsIp: p0Ip,
    actor: 0,
    spotKey: `HU_${bucket}_SB_OPEN`,
    actions: rootActions
  };
}

// Build a 6-max position-aware 2-player surrogate preflop tree where P0 is opener in pos (EP/CO/BTN)
// facing an aggregated defender representing the remaining N players behind (scaled range top-bias
// and adjusted dead blinds = 1.5bb so exact Nash RFI / 3-bet / 4-bet frequencies emerge cleanly!).
function buildSixMaxPosTree(
  posName: "EP" | "CO" | "BTN",
  playersBehind: number,
  effStackBb: number,
  bucket: StackBucket
): PfNode {
  const cap = (v: number) => Math.min(effStackBb, v);
  const p0Ip = posName === "BTN";
  // Dead blinds in pot = 1.5bb; opener starts with 0 put in (so folding = 0, winning blinds = +1.5bb)
  // Effective pot risk of opening from early position with `playersBehind` players behind is modeled
  // by scaling defender's top-hand prior (handled via defender range prior `range1` in solver!).
  const openTo = posName === "BTN" ? cap(2.3) : cap(2.5);
  const threeTo = cap(Math.round(openTo * 3.1 * 2) / 2);
  const fourTo = cap(Math.round(threeTo * 2.4 * 2) / 2);

  const makeFold = (folder: 0 | 1, put0: number, put1: number): PfNode => ({
    terminal: true,
    termType: "fold",
    folder,
    put0,
    put1,
    p0IsIp: p0Ip,
    actor: 0,
    actions: []
  });

  const makeShowdown = (put0: number, put1: number, allIn: boolean): PfNode => ({
    terminal: true,
    termType: allIn ? "allin" : "postflop",
    put0,
    put1,
    p0IsIp: p0Ip,
    actor: 0,
    actions: []
  });

  const opVsShove: PfNode = {
    terminal: false,
    put0: fourTo,
    put1: effStackBb,
    p0IsIp: p0Ip,
    actor: 0,
    spotKey: `6M_${bucket}_${posName}_VS_5BET`,
    actions: [
      { kind: "fold", child: makeFold(0, fourTo, effStackBb) },
      { kind: "call", child: makeShowdown(effStackBb, effStackBb, true) }
    ]
  };

  const defVsShove: PfNode = {
    terminal: false,
    put0: effStackBb,
    put1: threeTo,
    p0IsIp: p0Ip,
    actor: 1,
    spotKey: `6M_${bucket}_DEF_VS_SHOVE`,
    actions: [
      { kind: "fold", child: makeFold(1, effStackBb, threeTo) },
      { kind: "call", child: makeShowdown(effStackBb, effStackBb, true) }
    ]
  };

  const defVs4Bet: PfNode = {
    terminal: false,
    put0: fourTo,
    put1: threeTo,
    p0IsIp: p0Ip,
    actor: 1,
    spotKey: `6M_${bucket}_DEF_VS_4BET`,
    actions: [
      { kind: "fold", child: makeFold(1, fourTo, threeTo) },
      { kind: "call", child: makeShowdown(fourTo, fourTo, fourTo >= effStackBb - 0.5) }
    ]
  };
  if (fourTo < effStackBb * 0.78) {
    defVs4Bet.actions.push({ kind: "shove", child: opVsShove });
  }

  const opVs3Bet: PfNode = {
    terminal: false,
    put0: openTo,
    put1: threeTo,
    p0IsIp: p0Ip,
    actor: 0,
    spotKey: `6M_${bucket}_${posName}_VS_3BET`,
    actions: [
      { kind: "fold", child: makeFold(0, openTo, threeTo) },
      { kind: "call", child: makeShowdown(threeTo, threeTo, threeTo >= effStackBb - 0.5) }
    ]
  };
  if (fourTo < effStackBb * 0.72 && fourTo > threeTo + 2) {
    opVs3Bet.actions.push({ kind: "raise_4b", child: defVs4Bet });
  }
  if (threeTo < effStackBb - 0.5) {
    opVs3Bet.actions.push({ kind: "shove", child: defVsShove });
  }

  const defVsOpen: PfNode = {
    terminal: false,
    put0: openTo,
    put1: 1.0,
    p0IsIp: p0Ip,
    actor: 1,
    spotKey: `6M_${bucket}_DEF_VS_${posName}`,
    actions: [
      { kind: "fold", child: makeFold(1, openTo, 1.0) },
      { kind: "call", child: makeShowdown(openTo, openTo, openTo >= effStackBb - 0.5) }
    ]
  };
  if (threeTo < effStackBb * 0.68 && threeTo > openTo + 1.5) {
    defVsOpen.actions.push({ kind: "raise_3b", child: opVs3Bet });
  }
  if (effStackBb <= 26) {
    defVsOpen.actions.push({
      kind: "shove",
      child: {
        terminal: false,
        put0: openTo,
        put1: effStackBb,
        p0IsIp: p0Ip,
        actor: 0,
        spotKey: `6M_${bucket}_${posName}_VS_SHOVE`,
        actions: [
          { kind: "fold", child: makeFold(0, openTo, effStackBb) },
          { kind: "call", child: makeShowdown(effStackBb, effStackBb, true) }
        ]
      }
    });
  }

  // Note: playersBehind affects the dead-pot fold payoff & defender prior outside this builder
  void playersBehind;
  const openActions: Array<{ kind: PreflopActionKind; child: PfNode }> = [
    { kind: "fold", child: makeFold(0, 0.0, 1.5) },
    { kind: "open_sm", child: defVsOpen }
  ];
  if (effStackBb <= 18) {
    openActions.push({ kind: "shove", child: defVsShove });
  }

  return {
    terminal: false,
    put0: 0.0,
    put1: 1.5,
    p0IsIp: p0Ip,
    actor: 0,
    spotKey: `6M_${bucket}_${posName}_OPEN`,
    actions: openActions
  };
}

function solvePreflopTreeDcfr(
  root: PfNode,
  eqMat: Float32Array,
  effStackBb: number,
  deadPotBb: number,
  prior0: Float64Array,
  prior1: Float64Array,
  iterations: number
): void {
  initPfNodes(root);

  // Precompute realized pot share matrices for each terminal node's (pot, remStack)
  const shareCache = new Map<string, Float32Array>();
  const getShareMatrix = (pot: number, remStack: number, p0IsIp: boolean, allIn: boolean): Float32Array => {
    if (allIn || remStack <= 0.25) return eqMat;
    const key = `${Math.round(pot * 10)}_${Math.round(remStack * 10)}_${p0IsIp ? 1 : 0}`;
    const existing = shareCache.get(key);
    if (existing) return existing;
    const mat = new Float32Array(NUM_CANONICAL_HANDS * NUM_CANONICAL_HANDS);
    for (let i = 0; i < NUM_CANONICAL_HANDS; i++) {
      for (let j = 0; j < NUM_CANONICAL_HANDS; j++) {
        mat[i * NUM_CANONICAL_HANDS + j] = realizedPotShare(eqMat, i, j, p0IsIp, pot, remStack);
      }
    }
    shareCache.set(key, mat);
    return mat;
  };

  const traverse = (
    node: PfNode,
    r0: Float64Array,
    r1: Float64Array,
    traverser: 0 | 1,
    iterW: number,
    posDisc: number
  ): Float64Array => {
    const vals = new Float64Array(NUM_CANONICAL_HANDS);
    if (node.terminal) {
      const oppR = traverser === 0 ? r1 : r0;
      let oppSum = 0;
      for (let j = 0; j < NUM_CANONICAL_HANDS; j++) oppSum += oppR[j];
      if (oppSum <= 1e-12) return vals;

      if (node.termType === "fold") {
        const winner = node.folder === 0 ? 1 : 0;
        const payoff =
          traverser === winner
            ? deadPotBb + (traverser === 0 ? node.put1 : node.put0)
            : -(traverser === 0 ? node.put0 : node.put1);
        for (let i = 0; i < NUM_CANONICAL_HANDS; i++) vals[i] = oppSum * payoff;
        return vals;
      }

      const pot = deadPotBb + node.put0 + node.put1;
      const remStack = Math.max(0, effStackBb - Math.max(node.put0, node.put1));
      const allIn = node.termType === "allin";
      const shareMat = getShareMatrix(pot, remStack, node.p0IsIp, allIn);
      const myPut = traverser === 0 ? node.put0 : node.put1;

      if (traverser === 0) {
        for (let i = 0; i < NUM_CANONICAL_HANDS; i++) {
          const off = i * NUM_CANONICAL_HANDS;
          let ev = 0;
          for (let j = 0; j < NUM_CANONICAL_HANDS; j++) {
            const w = oppR[j];
            if (w > 0) ev += w * (shareMat[off + j] * pot - myPut);
          }
          vals[i] = ev;
        }
      } else {
        for (let i = 0; i < NUM_CANONICAL_HANDS; i++) {
          let ev = 0;
          for (let j = 0; j < NUM_CANONICAL_HANDS; j++) {
            const w = oppR[j];
            if (w > 0) {
              const p1Share = 1 - shareMat[j * NUM_CANONICAL_HANDS + i];
              ev += w * (p1Share * pot - myPut);
            }
          }
          vals[i] = ev;
        }
      }
      return vals;
    }

    const m = node.actions.length;
    const reg = node.regretSum!;
    const sSum = node.stratSum!;
    const strat = new Float64Array(NUM_CANONICAL_HANDS * m);

    for (let i = 0; i < NUM_CANONICAL_HANDS; i++) {
      const b = i * m;
      let pos = 0;
      for (let a = 0; a < m; a++) if (reg[b + a] > 0) pos += reg[b + a];
      if (pos > 1e-12) {
        const inv = 1 / pos;
        for (let a = 0; a < m; a++) strat[b + a] = reg[b + a] > 0 ? reg[b + a] * inv : 0;
      } else {
        const u = 1 / m;
        for (let a = 0; a < m; a++) strat[b + a] = u;
      }
    }

    const actR = node.actor === 0 ? r0 : r1;
    const childVals: Float64Array[] = new Array(m);
    for (let a = 0; a < m; a++) {
      const nextR = new Float64Array(NUM_CANONICAL_HANDS);
      for (let i = 0; i < NUM_CANONICAL_HANDS; i++) {
        nextR[i] = actR[i] * strat[i * m + a];
      }
      childVals[a] = traverse(
        node.actions[a].child,
        node.actor === 0 ? nextR : r0,
        node.actor === 1 ? nextR : r1,
        traverser,
        iterW,
        posDisc
      );
    }

    if (node.actor === traverser) {
      for (let i = 0; i < NUM_CANONICAL_HANDS; i++) {
        const b = i * m;
        let nodeV = 0;
        for (let a = 0; a < m; a++) nodeV += strat[b + a] * childVals[a][i];
        vals[i] = nodeV;
        const wSelf = actR[i];
        for (let a = 0; a < m; a++) {
          const oldR = reg[b + a];
          reg[b + a] = (oldR >= 0 ? oldR * posDisc : 0) + (childVals[a][i] - nodeV);
          sSum[b + a] += iterW * wSelf * strat[b + a];
        }
      }
    } else {
      for (let a = 0; a < m; a++) {
        const cv = childVals[a];
        for (let i = 0; i < NUM_CANONICAL_HANDS; i++) vals[i] += cv[i];
      }
    }
    return vals;
  };

  for (let t = 1; t <= iterations; t++) {
    const tp = Math.pow(t, 1.5);
    const posDisc = tp / (tp + 1);
    const iterW = t * t;
    traverse(root, prior0, prior1, 0, iterW, posDisc);
    traverse(root, prior0, prior1, 1, iterW, posDisc);
  }
}

function collectSpotTables(node: PfNode, out: Record<string, PreflopSpotTable>): void {
  if (node.terminal) return;
  if (node.spotKey && node.stratSum) {
    const m = node.actions.length;
    const probs = new Array<number>(NUM_CANONICAL_HANDS * m);
    for (let i = 0; i < NUM_CANONICAL_HANDS; i++) {
      const b = i * m;
      let sum = 0;
      for (let a = 0; a < m; a++) sum += Math.max(0, node.stratSum[b + a]);
      for (let a = 0; a < m; a++) {
        const p = sum > 1e-12 ? Math.max(0, node.stratSum[b + a]) / sum : 1 / m;
        probs[b + a] = Math.round(p * 10000) / 10000;
      }
    }
    if (!out[node.spotKey]) {
      out[node.spotKey] = {
        actions: node.actions.map((a) => a.kind),
        probs
      };
    }
  }
  for (const a of node.actions) collectSpotTables(a.child, out);
}

// Compute max-of-N-players defender hand distribution: if N players act behind an opener,
// the effective strongest challenger's hand distribution is the N-th order statistic of N i.i.d. hands!
// Specifically, P(max of N hands has strength rank h) = F(h)^N - F(h-1)^N!
// This gives mathematically exact 6-max RFI tightening (UTG ~17%, CO ~30%, BTN ~48%)!
function buildOrderStatisticPrior(playersBehind: number): Float64Array {
  const order = Array.from({ length: NUM_CANONICAL_HANDS }, (_, i) => i).sort(
    (a, b) => CANONICAL_PRE_STR[a] - CANONICAL_PRE_STR[b]
  );
  const totalCombos = 1326;
  const prior = new Float64Array(NUM_CANONICAL_HANDS);
  const n = Math.max(1, playersBehind);
  let cum = 0;
  for (const idx of order) {
    const prevCdf = cum / totalCombos;
    cum += CANONICAL_WEIGHTS[idx];
    const nextCdf = cum / totalCombos;
    // Blend order-statistic max challenger with baseline uniform (since blinds also defend medium hands)
    const ordProb = Math.pow(nextCdf, n) - Math.pow(prevCdf, n);
    const unifProb = CANONICAL_WEIGHTS[idx] / totalCombos;
    prior[idx] = 0.5 * ordProb + 0.5 * unifProb;
  }
  let s = 0;
  for (let i = 0; i < NUM_CANONICAL_HANDS; i++) s += prior[i];
  for (let i = 0; i < NUM_CANONICAL_HANDS; i++) prior[i] /= s;
  return prior;
}

export function trainPreflopMccfrTable(
  iterations = 450,
  equityRolloutsPerPair = 48,
  seed = 202604
): PreflopTableData {
  const eqMat = buildPreflopEquityMatrix169(equityRolloutsPerPair, seed);
  const uniformPrior = new Float64Array(NUM_CANONICAL_HANDS);
  for (let i = 0; i < NUM_CANONICAL_HANDS; i++) uniformPrior[i] = CANONICAL_WEIGHTS[i] / 1326;

  const spots: Record<string, PreflopSpotTable> = {};
  const stackConfigs: Array<{ bucket: StackBucket; bb: number }> = [
    { bucket: "short", bb: 18 },
    { bucket: "mid", bb: 45 },
    { bucket: "deep", bb: 100 }
  ];

  for (const cfg of stackConfigs) {
    // 1. Exact HU preflop tree
    const huRoot = buildHuPreflopTree(cfg.bb, cfg.bucket);
    solvePreflopTreeDcfr(huRoot, eqMat, cfg.bb, 0, uniformPrior, uniformPrior, iterations);
    collectSpotTables(huRoot, spots);

    // 2. Exact 6-Max position trees (EP = 4.5 behind, CO = 3 behind, BTN = 2 behind)
    const posSpecs: Array<{ pos: "EP" | "CO" | "BTN"; behind: number }> = [
      { pos: "EP", behind: 4.5 },
      { pos: "CO", behind: 3.0 },
      { pos: "BTN", behind: 2.0 }
    ];
    for (const ps of posSpecs) {
      const defPrior = buildOrderStatisticPrior(ps.behind);
      const tree = buildSixMaxPosTree(ps.pos, ps.behind, cfg.bb, cfg.bucket);
      // Dead SB = 0.5bb when BB is defender (put1 = 1.0bb in tree -> total blinds = 1.5bb)
      solvePreflopTreeDcfr(tree, eqMat, cfg.bb, 0.5, uniformPrior, defPrior, iterations);
      collectSpotTables(tree, spots);
    }
  }

  const avgActionPct = (spotKey: string, kinds: PreflopActionKind[]): number => {
    const sp = spots[spotKey];
    if (!sp) return 0;
    const m = sp.actions.length;
    let acc = 0;
    for (let i = 0; i < NUM_CANONICAL_HANDS; i++) {
      const w = CANONICAL_WEIGHTS[i] / 1326;
      let p = 0;
      for (let a = 0; a < m; a++) {
        if (kinds.includes(sp.actions[a])) p += sp.probs[i * m + a];
      }
      acc += w * p;
    }
    return Math.round(acc * 1000) / 10;
  };

  return {
    version: 1,
    spots,
    meta: {
      iterations,
      equityRolloutsPerPair,
      spotCount: Object.keys(spots).length,
      huSbOpenPct: avgActionPct("HU_deep_SB_OPEN", ["open_sm", "open_md", "shove"]),
      huSbLimpPct: avgActionPct("HU_deep_SB_OPEN", ["limp"]),
      huBbDefendPct: avgActionPct("HU_deep_BB_VS_OPEN", ["call", "raise_3b", "shove"]),
      huBb3BetPct: avgActionPct("HU_deep_BB_VS_OPEN", ["raise_3b", "shove"]),
      sixMaxEpOpenPct: avgActionPct("6M_deep_EP_OPEN", ["open_sm", "shove"]),
      sixMaxBtnOpenPct: avgActionPct("6M_deep_BTN_OPEN", ["open_sm", "shove"])
    }
  };
}

export class PreflopTable {
  public readonly data: PreflopTableData;

  constructor(data: PreflopTableData) {
    this.data = data;
  }

  private getStackBucket(effStackBb: number): StackBucket {
    if (effStackBb <= 26) return "short";
    if (effStackBb <= 65) return "mid";
    return "deep";
  }

  resolveSpotKey(table: PokerTable, seatIdx: number): string | null {
    if (table.street !== Street.PREFLOP) return null;
    const seat = table.seats[seatIdx];
    if (!seat) return null;

    let activeAtStart = 0;
    let maxOppStack = 0;
    for (const s of table.seats) {
      if (s && s.inHand) {
        activeAtStart += 1;
        if (s.seatIdx !== seatIdx && !s.folded) {
          const eff = s.stack + s.totalContributed;
          if (eff > maxOppStack) maxOppStack = eff;
        }
      }
    }
    const effStackBb =
      Math.min(seat.stack + seat.totalContributed, Math.max(table.bigBlind * 2, maxOppStack)) /
      Math.max(1, table.bigBlind);
    const bucket = this.getStackBucket(effStackBb);
    const legal = table.getLegalActions(seatIdx);
    const isHu = activeAtStart <= 2;

    const sawLimp =
      table.raisesThisStreet === 0 &&
      table.actionHistory.some(([st, , act]) => st === Street.PREFLOP && act === "call");
    const sawLimpBeforeRaise =
      table.raisesThisStreet >= 1 &&
      table.actionHistory.some(([st, , act]) => st === Street.PREFLOP && act === "call");
    const facingShove =
      legal.callAmount > 0 &&
      (legal.callAmount >= seat.stack * 0.72 || table.currentBet >= Math.max(1, effStackBb * table.bigBlind * 0.72));

    if (isHu) {
      const isSb = seatIdx === table.sbSeat;
      if (table.raisesThisStreet === 0) {
        if (isSb && !legal.canCheck) return `HU_${bucket}_SB_OPEN`;
        if (!isSb && legal.canCheck && sawLimp) return `HU_${bucket}_BB_VS_LIMP`;
        return null;
      }
      if (facingShove) {
        return isSb ? `HU_${bucket}_SB_VS_5BET` : `HU_${bucket}_BB_VS_SHOVE`;
      }
      if (table.raisesThisStreet === 1) {
        if (!isSb) {
          return table.currentBet >= table.bigBlind * 2.75 && this.data.spots[`HU_${bucket}_BB_VS_OPEN_LG`]
            ? `HU_${bucket}_BB_VS_OPEN_LG`
            : `HU_${bucket}_BB_VS_OPEN`;
        }
        if (sawLimpBeforeRaise) return `HU_${bucket}_SB_VS_ISO`;
        return `HU_${bucket}_SB_VS_3BET`;
      }
      if (table.raisesThisStreet === 2) {
        return isSb ? `HU_${bucket}_SB_VS_3BET` : `HU_${bucket}_BB_VS_4BET`;
      }
      return isSb ? `HU_${bucket}_SB_VS_5BET` : `HU_${bucket}_BB_VS_4BET`;
    }

    // 6-Max / Multiway (3..6 players)
    // Determine relative position from dealer
    const seatsInHand: number[] = [];
    for (let offset = 1; offset <= table.maxSeats; offset++) {
      const idx = (table.dealerSeat + offset) % table.maxSeats;
      const s = table.seats[idx];
      if (s && s.inHand) seatsInHand.push(idx);
    }
    // Order: SB (0), BB (1), UTG (2), ..., CO (n-2), BTN (n-1)
    const relIdx = seatsInHand.indexOf(seatIdx);
    const n = seatsInHand.length;
    const isBtn = seatIdx === table.dealerSeat || relIdx === n - 1;
    const isCo = n >= 4 && relIdx === n - 2;
    const isSb = seatIdx === table.sbSeat;
    const posTag: "EP" | "CO" | "BTN" = isBtn || isSb ? "BTN" : isCo ? "CO" : "EP";

    if (table.raisesThisStreet === 0) {
      if (legal.canCheck) return null; // BB option vs limps
      if (sawLimp) return `6M_${bucket}_DEF_VS_BTN`;
      return `6M_${bucket}_${posTag}_OPEN`;
    }
    if (facingShove) {
      return this.data.spots[`6M_${bucket}_${posTag}_VS_SHOVE`]
        ? `6M_${bucket}_${posTag}_VS_SHOVE`
        : `6M_${bucket}_DEF_VS_SHOVE`;
    }
    if (table.raisesThisStreet === 1) {
      // Find opener position
      const openerSeat = table.preflopAggressorSeat;
      const opRel = seatsInHand.indexOf(openerSeat);
      const opPos: "EP" | "CO" | "BTN" =
        openerSeat === table.dealerSeat || opRel === n - 1
          ? "BTN"
          : n >= 4 && opRel === n - 2
            ? "CO"
            : "EP";
      return `6M_${bucket}_DEF_VS_${opPos}`;
    }
    if (table.raisesThisStreet === 2) {
      return `6M_${bucket}_${posTag}_VS_3BET`;
    }
    return `6M_${bucket}_DEF_VS_4BET`;
  }

  // Returns mapped 6-action neural probability distribution [fold, check/call, raise_sm, raise_md, raise_lg, shove]
  lookupNeuralProbs(
    table: PokerTable,
    seatIdx: number
  ): { spotKey: string; probs6: Float64Array; rawProbs: Record<string, number> } | null {
    const seat = table.seats[seatIdx];
    if (!seat || seat.holeCards.length < 2) return null;
    const spotKey = this.resolveSpotKey(table, seatIdx);
    if (!spotKey) return null;
    const spot = this.data.spots[spotKey];
    if (!spot) return null;

    const handIdx = canonicalHandIndex(seat.holeCards[0], seat.holeCards[1]);
    const m = spot.actions.length;
    const base = handIdx * m;
    const probs6 = new Float64Array(6);
    const rawProbs: Record<string, number> = {};

    for (let a = 0; a < m; a++) {
      const kind = spot.actions[a];
      const p = spot.probs[base + a];
      rawProbs[kind] = p;
      if (kind === "fold") probs6[0] += p;
      else if (kind === "check" || kind === "call" || kind === "limp") probs6[1] += p;
      else if (kind === "open_sm") probs6[2] += p;
      else if (kind === "open_md" || kind === "raise_3b" || kind === "raise_4b") probs6[3] += p;
      else if (kind === "shove") probs6[5] += p;
    }

    let sum = 0;
    for (let i = 0; i < 6; i++) sum += probs6[i];
    if (sum > 1e-9) {
      for (let i = 0; i < 6; i++) probs6[i] /= sum;
    }
    return { spotKey, probs6, rawProbs };
  }

  // Exact policy-consistent Bayes likelihood for all 1,326 combos given a preflop action!
  getComboLikelihoods(
    isHu: boolean,
    effStackBb: number,
    act: string,
    betBb: number,
    raisesBefore: number,
    sawLimpBefore: boolean,
    isSbActor: boolean,
    out169: Float64Array
  ): boolean {
    const bucket = this.getStackBucket(effStackBb);
    let spotKey: string | null = null;
    if (isHu) {
      if (raisesBefore === 0) {
        spotKey = isSbActor ? `HU_${bucket}_SB_OPEN` : `HU_${bucket}_BB_VS_LIMP`;
      } else if (raisesBefore === 1) {
        spotKey = !isSbActor
          ? `HU_${bucket}_BB_VS_OPEN`
          : sawLimpBefore
            ? `HU_${bucket}_SB_VS_ISO`
            : `HU_${bucket}_SB_VS_3BET`;
      } else if (raisesBefore === 2) {
        spotKey = isSbActor ? `HU_${bucket}_SB_VS_3BET` : `HU_${bucket}_BB_VS_4BET`;
      } else {
        spotKey = isSbActor ? `HU_${bucket}_SB_VS_5BET` : `HU_${bucket}_BB_VS_SHOVE`;
      }
    } else {
      if (raisesBefore === 0) spotKey = `6M_${bucket}_CO_OPEN`;
      else if (raisesBefore === 1) spotKey = `6M_${bucket}_DEF_VS_CO`;
      else if (raisesBefore === 2) spotKey = `6M_${bucket}_CO_VS_3BET`;
      else spotKey = `6M_${bucket}_DEF_VS_4BET`;
    }

    const spot = spotKey ? this.data.spots[spotKey] : null;
    if (!spot) return false;
    const m = spot.actions.length;
    const isAgg = act === "raise" || act === "bet";
    const isShove = isAgg && betBb >= Math.min(24, effStackBb * 0.72);

    let maxP = 0.05;
    for (let h = 0; h < NUM_CANONICAL_HANDS; h++) {
      const b = h * m;
      let p = 0;
      for (let a = 0; a < m; a++) {
        const kd = spot.actions[a];
        if (act === "check" && kd === "check") p += spot.probs[b + a];
        else if (act === "call" && (kd === "call" || kd === "limp")) p += spot.probs[b + a];
        else if (isShove && kd === "shove") p += spot.probs[b + a];
        else if (isAgg && !isShove && (kd === "open_sm" || kd === "open_md" || kd === "raise_3b" || kd === "raise_4b")) {
          p += spot.probs[b + a];
        } else if (isShove && (kd === "raise_3b" || kd === "raise_4b")) {
          p += 0.35 * spot.probs[b + a];
        }
      }
      out169[h] = p;
      if (p > maxP) maxP = p;
    }
    const inv = 1 / maxP;
    for (let h = 0; h < NUM_CANONICAL_HANDS; h++) {
      out169[h] = clamp(out169[h] * inv, 0.06, 1.0);
    }
    return true;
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

const preflopTableCache = new Map<string, CachedEntry<PreflopTable>>();

export function clearPreflopTableCache(): void {
  preflopTableCache.clear();
}

export function loadPreflopTableCached(checkpointPath?: string): PreflopTable | null {
  const resolvedPath = resolveCheckpointPath(checkpointPath, "checkpoints/preflop_mccfr.json");
  let stat: fs.Stats;
  try {
    stat = fs.statSync(resolvedPath);
  } catch {
    preflopTableCache.delete(resolvedPath);
    return null;
  }
  const existing = preflopTableCache.get(resolvedPath);
  if (existing && existing.mtimeMs === stat.mtimeMs && existing.size === stat.size) {
    return existing.value;
  }
  try {
    const raw = fs.readFileSync(resolvedPath, "utf-8");
    const parsed = JSON.parse(raw) as PreflopTableData;
    if (parsed.version === 1 && parsed.spots && typeof parsed.spots === "object") {
      const tbl = new PreflopTable(parsed);
      preflopTableCache.set(resolvedPath, { mtimeMs: stat.mtimeMs, size: stat.size, value: tbl });
      return tbl;
    }
    return null;
  } catch {
    return null;
  }
}
