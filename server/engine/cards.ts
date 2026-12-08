import { Rng } from "./rng";

export const RANKS = "23456789TJQKA";
export const SUITS = "cdhs";

export const RANK_TO_INT: Record<string, number> = Object.fromEntries(
  Array.from(RANKS).map((r, i) => [r, i + 2])
);
export const INT_TO_RANK: Record<number, string> = Object.fromEntries(
  Array.from(RANKS).map((r, i) => [i + 2, r])
);
export const SUIT_TO_INT: Record<string, number> = Object.fromEntries(
  Array.from(SUITS).map((s, i) => [s, i])
);
export const INT_TO_SUIT: Record<number, string> = Object.fromEntries(
  Array.from(SUITS).map((s, i) => [i, s])
);

export const HAND_CATEGORY_NAMES = [
  "High Card",
  "One Pair",
  "Two Pair",
  "Three of a Kind",
  "Straight",
  "Flush",
  "Full House",
  "Four of a Kind",
  "Straight Flush"
] as const;

export function cardFromStr(code: string): number {
  const rank = RANK_TO_INT[code[0].toUpperCase()];
  const suit = SUIT_TO_INT[code[1].toLowerCase()];
  if (rank === undefined || suit === undefined) {
    throw new Error(`Invalid card code: ${code}`);
  }
  return (rank - 2) * 4 + suit;
}

export function cardToStr(card: number): string {
  const rank = Math.floor(card / 4) + 2;
  const suit = card % 4;
  return `${INT_TO_RANK[rank]}${INT_TO_SUIT[suit]}`;
}

export function cardRank(card: number): number {
  return Math.floor(card / 4) + 2;
}

export function cardSuit(card: number): number {
  return card % 4;
}

export class Deck {
  private rng: Rng;
  public cards: number[] = [];

  constructor(rng?: Rng) {
    this.rng = rng ?? new Rng();
    this.shuffle();
  }

  shuffle(): void {
    this.cards = Array.from({ length: 52 }, (_, i) => i);
    this.rng.shuffle(this.cards);
  }

  deal(n = 1): number[] {
    const start = Math.max(0, this.cards.length - n);
    return this.cards.splice(start, n);
  }

  dealOne(): number {
    const c = this.cards.pop();
    if (c === undefined) {
      throw new Error("Deck is empty.");
    }
    return c;
  }
}

const STRAIGHT_HIGH_LUT = new Uint8Array(8192);
const TOP5_PACKED_LUT = new Int32Array(8192);

{
  for (let mask = 0; mask < 8192; mask++) {
    let sh = 0;
    for (let high = 12; high >= 4; high--) {
      const seq = 0b11111 << (high - 4);
      if ((mask & seq) === seq) {
        sh = high + 2;
        break;
      }
    }
    if (sh === 0) {
      const wheel = (1 << 12) | 0b1111;
      if ((mask & wheel) === wheel) sh = 5;
    }
    STRAIGHT_HIGH_LUT[mask] = sh;

    let packed = 0;
    let shift = 16;
    let taken = 0;
    for (let bit = 12; bit >= 0; bit--) {
      if ((mask & (1 << bit)) !== 0) {
        packed |= (bit + 2) << shift;
        shift -= 4;
        taken += 1;
        if (taken === 5) break;
      }
    }
    TOP5_PACKED_LUT[mask] = packed;
  }
}

const EVAL_RANK_COUNTS = new Uint8Array(13);

export function evaluateHand(cards: readonly number[]): number {
  const len = cards.length;
  if (len < 5) {
    throw new Error("At least 5 cards are required to evaluate a hand.");
  }

  EVAL_RANK_COUNTS.fill(0);
  let sm0 = 0;
  let sm1 = 0;
  let sm2 = 0;
  let sm3 = 0;
  let sc0 = 0;
  let sc1 = 0;
  let sc2 = 0;
  let sc3 = 0;
  let allMask = 0;

  for (let i = 0; i < len; i++) {
    const c = cards[i];
    const r = c >> 2;
    const s = c & 3;
    const bit = 1 << r;
    EVAL_RANK_COUNTS[r] += 1;
    allMask |= bit;
    if (s === 0) {
      sm0 |= bit;
      sc0 += 1;
    } else if (s === 1) {
      sm1 |= bit;
      sc1 += 1;
    } else if (s === 2) {
      sm2 |= bit;
      sc2 += 1;
    } else {
      sm3 |= bit;
      sc3 += 1;
    }
  }

  const flushMask = sc0 >= 5 ? sm0 : sc1 >= 5 ? sm1 : sc2 >= 5 ? sm2 : sc3 >= 5 ? sm3 : 0;
  if (flushMask !== 0) {
    const sfHigh = STRAIGHT_HIGH_LUT[flushMask];
    if (sfHigh !== 0) {
      return (8 << 20) | (sfHigh << 16);
    }
  }

  let quads = 0;
  let trip1 = 0;
  let trip2 = 0;
  let pair1 = 0;
  let pair2 = 0;

  for (let r = 12; r >= 0; r--) {
    const cnt = EVAL_RANK_COUNTS[r];
    if (cnt === 4) {
      quads = r + 2;
    } else if (cnt === 3) {
      if (trip1 === 0) trip1 = r + 2;
      else if (trip2 === 0) trip2 = r + 2;
    } else if (cnt === 2) {
      if (pair1 === 0) pair1 = r + 2;
      else if (pair2 === 0) pair2 = r + 2;
    }
  }

  if (quads !== 0) {
    let kicker = 0;
    const qIdx = quads - 2;
    for (let r = 12; r >= 0; r--) {
      if (r !== qIdx && EVAL_RANK_COUNTS[r] > 0) {
        kicker = r + 2;
        break;
      }
    }
    return (7 << 20) | (quads << 16) | (kicker << 12);
  }

  if (trip1 !== 0 && (trip2 !== 0 || pair1 !== 0)) {
    const topPair = trip2 > pair1 ? trip2 : pair1;
    return (6 << 20) | (trip1 << 16) | (topPair << 12);
  }

  if (flushMask !== 0) {
    return (5 << 20) | TOP5_PACKED_LUT[flushMask];
  }

  const stHigh = STRAIGHT_HIGH_LUT[allMask];
  if (stHigh !== 0) {
    return (4 << 20) | (stHigh << 16);
  }

  if (trip1 !== 0) {
    const tIdx = trip1 - 2;
    let k1 = 0;
    let k2 = 0;
    for (let r = 12; r >= 0; r--) {
      if (r !== tIdx && EVAL_RANK_COUNTS[r] > 0) {
        if (k1 === 0) k1 = r + 2;
        else {
          k2 = r + 2;
          break;
        }
      }
    }
    return (3 << 20) | (trip1 << 16) | (k1 << 12) | (k2 << 8);
  }

  if (pair2 !== 0) {
    const p1Idx = pair1 - 2;
    const p2Idx = pair2 - 2;
    let kicker = 0;
    for (let r = 12; r >= 0; r--) {
      if (r !== p1Idx && r !== p2Idx && EVAL_RANK_COUNTS[r] > 0) {
        kicker = r + 2;
        break;
      }
    }
    return (2 << 20) | (pair1 << 16) | (pair2 << 12) | (kicker << 8);
  }

  if (pair1 !== 0) {
    const p1Idx = pair1 - 2;
    let k1 = 0;
    let k2 = 0;
    let k3 = 0;
    for (let r = 12; r >= 0; r--) {
      if (r !== p1Idx && EVAL_RANK_COUNTS[r] > 0) {
        if (k1 === 0) k1 = r + 2;
        else if (k2 === 0) k2 = r + 2;
        else {
          k3 = r + 2;
          break;
        }
      }
    }
    return (1 << 20) | (pair1 << 16) | (k1 << 12) | (k2 << 8) | (k3 << 4);
  }

  return TOP5_PACKED_LUT[allMask];
}

const RANK_SINGULAR: Record<number, string> = {
  2: "2",
  3: "3",
  4: "4",
  5: "5",
  6: "6",
  7: "7",
  8: "8",
  9: "9",
  10: "10",
  11: "Jack",
  12: "Queen",
  13: "King",
  14: "Ace"
};

const RANK_PLURAL: Record<number, string> = {
  2: "2s",
  3: "3s",
  4: "4s",
  5: "5s",
  6: "6s",
  7: "7s",
  8: "8s",
  9: "9s",
  10: "10s",
  11: "Jacks",
  12: "Queens",
  13: "Kings",
  14: "Aces"
};

export function rankPluralName(rank: number): string {
  return RANK_PLURAL[rank] ?? String(rank);
}

export function handCategoryName(score: number): string {
  const category = score >> 20;
  return HAND_CATEGORY_NAMES[category] ?? "High Card";
}

export function detailedHandName(score: number): string {
  const category = score >> 20;
  const k1 = (score >> 16) & 0xf;
  const k2 = (score >> 12) & 0xf;
  const w1 = RANK_SINGULAR[k1] ?? String(k1);
  const p1 = RANK_PLURAL[k1] ?? String(k1);
  const p2 = RANK_PLURAL[k2] ?? String(k2);

  if (category === 8) return k1 === 14 ? "Royal Flush" : `Straight Flush, ${w1}-High`;
  if (category === 7) return `Four of a Kind, ${p1}`;
  if (category === 6) return `Full House, ${p1} full of ${p2}`;
  if (category === 5) return `${w1}-High Flush`;
  if (category === 4) return `Straight, ${w1}-High`;
  if (category === 3) return `Three of a Kind, ${p1}`;
  if (category === 2) return `Two Pair, ${p1} & ${p2}`;
  if (category === 1) return `Pair of ${p1}`;
  return `${w1}-High`;
}

export function describeHand(cards: readonly number[]): [number, string] {
  const score = evaluateHand(cards);
  return [score, detailedHandName(score)];
}
