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

function findStraightHigh(rankMask: number): number {
  for (let high = 14; high >= 5; high--) {
    if (high === 5) {
      const wheel = (1 << 14) | (1 << 2) | (1 << 3) | (1 << 4) | (1 << 5);
      if ((rankMask & wheel) === wheel) {
        return 5;
      }
    } else {
      const seq = 0b11111 << (high - 4);
      if ((rankMask & seq) === seq) {
        return high;
      }
    }
  }
  return 0;
}

function packScore(category: number, kickers: readonly number[]): number {
  let score = category << 20;
  let shift = 16;
  const limit = Math.min(5, kickers.length);
  for (let i = 0; i < limit; i++) {
    score |= (kickers[i] & 0xf) << shift;
    shift -= 4;
  }
  return score;
}

export function evaluateHand(cards: readonly number[]): number {
  if (cards.length < 5) {
    throw new Error("At least 5 cards are required to evaluate a hand.");
  }

  const rankCounts = new Int32Array(15);
  const suitMasks = new Int32Array(4);
  const suitCounts = new Int32Array(4);
  let allRankMask = 0;

  for (let i = 0; i < cards.length; i++) {
    const c = cards[i];
    const r = Math.floor(c / 4) + 2;
    const s = c % 4;
    rankCounts[r] += 1;
    suitCounts[s] += 1;
    suitMasks[s] |= 1 << r;
    allRankMask |= 1 << r;
  }

  let flushSuit = -1;
  for (let s = 0; s < 4; s++) {
    if (suitCounts[s] >= 5) {
      flushSuit = s;
      break;
    }
  }

  if (flushSuit !== -1) {
    const sfHigh = findStraightHigh(suitMasks[flushSuit]);
    if (sfHigh) {
      return packScore(8, [sfHigh]);
    }
  }

  let quads = 0;
  const trips: number[] = [];
  const pairs: number[] = [];
  const singles: number[] = [];

  for (let r = 14; r >= 2; r--) {
    const cnt = rankCounts[r];
    if (cnt === 4) {
      quads = r;
    } else if (cnt === 3) {
      trips.push(r);
    } else if (cnt === 2) {
      pairs.push(r);
    } else if (cnt === 1) {
      singles.push(r);
    }
  }

  if (quads) {
    let kicker = 0;
    for (let r = 14; r >= 2; r--) {
      if (r !== quads && rankCounts[r] > 0) {
        kicker = r;
        break;
      }
    }
    return packScore(7, [quads, kicker]);
  }

  if (trips.length > 0 && (trips.length >= 2 || pairs.length > 0)) {
    const topTrip = trips[0];
    const topPair =
      trips.length >= 2 && (pairs.length === 0 || trips[1] > pairs[0]) ? trips[1] : pairs[0];
    return packScore(6, [topTrip, topPair]);
  }

  if (flushSuit !== -1) {
    const fMask = suitMasks[flushSuit];
    const flushRanks: number[] = [];
    for (let r = 14; r >= 2; r--) {
      if ((fMask & (1 << r)) !== 0) {
        flushRanks.push(r);
        if (flushRanks.length === 5) break;
      }
    }
    return packScore(5, flushRanks);
  }

  const stHigh = findStraightHigh(allRankMask);
  if (stHigh) {
    return packScore(4, [stHigh]);
  }

  if (trips.length > 0) {
    const topTrip = trips[0];
    const kickers: number[] = [];
    for (let r = 14; r >= 2; r--) {
      if (r !== topTrip && rankCounts[r] > 0) {
        kickers.push(r);
        if (kickers.length === 2) break;
      }
    }
    return packScore(3, [topTrip, ...kickers]);
  }

  if (pairs.length >= 2) {
    const p1 = pairs[0];
    const p2 = pairs[1];
    let kicker = 0;
    for (let r = 14; r >= 2; r--) {
      if (r !== p1 && r !== p2 && rankCounts[r] > 0) {
        kicker = r;
        break;
      }
    }
    return packScore(2, [p1, p2, kicker]);
  }

  if (pairs.length === 1) {
    const p1 = pairs[0];
    const kickers: number[] = [];
    for (let r = 14; r >= 2; r--) {
      if (r !== p1 && rankCounts[r] > 0) {
        kickers.push(r);
        if (kickers.length === 3) break;
      }
    }
    return packScore(1, [p1, ...kickers]);
  }

  return packScore(0, singles.slice(0, 5));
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
