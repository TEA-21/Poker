export interface MiniCardSpec {
  rank: string;
  suit: "s" | "h" | "d" | "c";
  active: boolean;
}

export interface PokerHandRankEntry {
  rank: number; // 1 = Royal Flush (Best) ... 10 = High Card (Weakest)
  name: string;
  shortDesc: string;
  cards: MiniCardSpec[];
}

export interface EvaluatedPlayerHand {
  rank: number; // 1..10
  name: string;
  detail: string;
  beatsCount: number; // how many hand categories this beats (0..9)
  losesToCount: number; // how many stronger hand categories exist (0..9)
  isPreflop: boolean;
  strengthTier: "Unbeatable" | "Monster" | "Strong" | "Solid" | "Moderate" | "Drawing / High Card";
}

export const POKER_HAND_RANKINGS: readonly PokerHandRankEntry[] = [
  {
    rank: 1,
    name: "Royal Flush",
    shortDesc: "A–10 of the same suit",
    cards: [
      { rank: "A", suit: "d", active: true },
      { rank: "K", suit: "d", active: true },
      { rank: "Q", suit: "d", active: true },
      { rank: "J", suit: "d", active: true },
      { rank: "10", suit: "d", active: true }
    ]
  },
  {
    rank: 2,
    name: "Straight Flush",
    shortDesc: "5 in a row, same suit",
    cards: [
      { rank: "J", suit: "s", active: true },
      { rank: "10", suit: "s", active: true },
      { rank: "9", suit: "s", active: true },
      { rank: "8", suit: "s", active: true },
      { rank: "7", suit: "s", active: true }
    ]
  },
  {
    rank: 3,
    name: "Four of a Kind",
    shortDesc: "4 cards of the same rank",
    cards: [
      { rank: "9", suit: "h", active: true },
      { rank: "9", suit: "c", active: true },
      { rank: "9", suit: "d", active: true },
      { rank: "9", suit: "s", active: true },
      { rank: "K", suit: "h", active: false }
    ]
  },
  {
    rank: 4,
    name: "Full House",
    shortDesc: "3 of a kind plus a pair",
    cards: [
      { rank: "A", suit: "h", active: true },
      { rank: "A", suit: "c", active: true },
      { rank: "A", suit: "d", active: true },
      { rank: "3", suit: "s", active: true },
      { rank: "3", suit: "h", active: true }
    ]
  },
  {
    rank: 5,
    name: "Flush",
    shortDesc: "Any 5 of the same suit",
    cards: [
      { rank: "K", suit: "c", active: true },
      { rank: "10", suit: "c", active: true },
      { rank: "8", suit: "c", active: true },
      { rank: "7", suit: "c", active: true },
      { rank: "5", suit: "c", active: true }
    ]
  },
  {
    rank: 6,
    name: "Straight",
    shortDesc: "5 in a row, mixed suits",
    cards: [
      { rank: "10", suit: "h", active: true },
      { rank: "9", suit: "c", active: true },
      { rank: "8", suit: "d", active: true },
      { rank: "7", suit: "s", active: true },
      { rank: "6", suit: "h", active: true }
    ]
  },
  {
    rank: 7,
    name: "Three of a Kind",
    shortDesc: "3 cards of the same rank",
    cards: [
      { rank: "7", suit: "h", active: true },
      { rank: "7", suit: "d", active: true },
      { rank: "7", suit: "c", active: true },
      { rank: "Q", suit: "s", active: false },
      { rank: "3", suit: "h", active: false }
    ]
  },
  {
    rank: 8,
    name: "Two Pair",
    shortDesc: "2 pairs plus 1 kicker",
    cards: [
      { rank: "J", suit: "h", active: true },
      { rank: "J", suit: "c", active: true },
      { rank: "5", suit: "d", active: true },
      { rank: "5", suit: "s", active: true },
      { rank: "7", suit: "h", active: false }
    ]
  },
  {
    rank: 9,
    name: "Pair",
    shortDesc: "2 cards of the same rank",
    cards: [
      { rank: "A", suit: "h", active: true },
      { rank: "A", suit: "c", active: true },
      { rank: "K", suit: "d", active: false },
      { rank: "J", suit: "s", active: false },
      { rank: "7", suit: "h", active: false }
    ]
  },
  {
    rank: 10,
    name: "High Card",
    shortDesc: "Highest card plays",
    cards: [
      { rank: "K", suit: "h", active: true },
      { rank: "8", suit: "c", active: false },
      { rank: "Q", suit: "d", active: false },
      { rank: "2", suit: "s", active: false },
      { rank: "7", suit: "h", active: false }
    ]
  }
];

const RANK_CHAR_TO_VAL: Record<string, number> = {
  "2": 2,
  "3": 3,
  "4": 4,
  "5": 5,
  "6": 6,
  "7": 7,
  "8": 8,
  "9": 9,
  T: 10,
  J: 11,
  Q: 12,
  K: 13,
  A: 14
};

const RANK_VAL_TO_SINGULAR: Record<number, string> = {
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

const RANK_VAL_TO_PLURAL: Record<number, string> = {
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

interface ParsedCard {
  rank: number; // 2..14
  suit: number; // 0..3
}

function parseCardCode(code: string): ParsedCard | null {
  if (!code || code.length < 2) return null;
  const rChar = code[0].toUpperCase();
  const sChar = code[code.length - 1].toLowerCase();
  const rank = RANK_CHAR_TO_VAL[rChar];
  if (!rank) return null;
  const suit = sChar === "c" ? 0 : sChar === "d" ? 1 : sChar === "h" ? 2 : sChar === "s" ? 3 : -1;
  if (suit < 0) return null;
  return { rank, suit };
}

function findHighestStraight(rankMask: number): number {
  for (let high = 14; high >= 6; high--) {
    const seq = 0x1f << (high - 4);
    if ((rankMask & seq) === seq) return high;
  }
  // Wheel straight A-2-3-4-5
  const wheelMask = (1 << 14) | (1 << 2) | (1 << 3) | (1 << 4) | (1 << 5);
  if ((rankMask & wheelMask) === wheelMask) return 5;
  return 0;
}

function tierForRank(rank: number): EvaluatedPlayerHand["strengthTier"] {
  if (rank === 1) return "Unbeatable";
  if (rank <= 4) return "Monster";
  if (rank <= 6) return "Strong";
  if (rank <= 8) return "Solid";
  if (rank === 9) return "Moderate";
  return "Drawing / High Card";
}

function makeResult(
  rank: number,
  name: string,
  detail: string,
  isPreflop: boolean
): EvaluatedPlayerHand {
  return {
    rank,
    name,
    detail,
    beatsCount: 10 - rank,
    losesToCount: rank - 1,
    isPreflop,
    strengthTier: tierForRank(rank)
  };
}

/**
 * Evaluates a player's current best Texas Hold'em hand rank (1 = Royal Flush .. 10 = High Card)
 * across all streets (Preflop 2 cards, Flop 5 cards, Turn 6 cards, River 7 cards).
 */
export function evaluateCurrentPlayerHand(
  holeCards: readonly string[] | null | undefined,
  communityCards: readonly string[] | null | undefined
): EvaluatedPlayerHand | null {
  if (!holeCards || holeCards.length < 2) return null;
  const parsedHole = holeCards.map(parseCardCode).filter((c): c is ParsedCard => c !== null);
  if (parsedHole.length < 2) return null;

  const parsedBoard = (communityCards ?? [])
    .map(parseCardCode)
    .filter((c): c is ParsedCard => c !== null);

  // Preflop evaluation (2 hole cards, 0 board cards)
  if (parsedBoard.length === 0) {
    const r1 = parsedHole[0].rank;
    const r2 = parsedHole[1].rank;
    const hi = Math.max(r1, r2);
    const lo = Math.min(r1, r2);
    if (r1 === r2) {
      return makeResult(9, "Pair", `Pocket ${RANK_VAL_TO_PLURAL[hi]}`, true);
    }
    const suitedNote = parsedHole[0].suit === parsedHole[1].suit ? " suited" : "";
    return makeResult(
      10,
      "High Card",
      `${RANK_VAL_TO_SINGULAR[hi]}-${RANK_VAL_TO_SINGULAR[lo]}${suitedNote}`,
      true
    );
  }

  const all = [...parsedHole, ...parsedBoard];
  const rankCounts = new Int32Array(15);
  const suitMasks = new Int32Array(4);
  const suitCounts = new Int32Array(4);
  let allRankMask = 0;

  for (const c of all) {
    rankCounts[c.rank] += 1;
    suitCounts[c.suit] += 1;
    suitMasks[c.suit] |= 1 << c.rank;
    allRankMask |= 1 << c.rank;
  }

  // 1 & 2. Royal Flush / Straight Flush
  for (let s = 0; s < 4; s++) {
    if (suitCounts[s] >= 5) {
      const sfHigh = findHighestStraight(suitMasks[s]);
      if (sfHigh === 14) {
        return makeResult(1, "Royal Flush", "Ace-to-10 Straight Flush", false);
      }
      if (sfHigh > 0) {
        return makeResult(
          2,
          "Straight Flush",
          `${RANK_VAL_TO_SINGULAR[sfHigh]}-high Straight Flush`,
          false
        );
      }
    }
  }

  const quads: number[] = [];
  const trips: number[] = [];
  const pairs: number[] = [];
  const singles: number[] = [];
  for (let r = 14; r >= 2; r--) {
    const cnt = rankCounts[r];
    if (cnt === 4) quads.push(r);
    else if (cnt === 3) trips.push(r);
    else if (cnt === 2) pairs.push(r);
    else if (cnt === 1) singles.push(r);
  }

  // 3. Four of a Kind
  if (quads.length > 0) {
    return makeResult(3, "Four of a Kind", `Four ${RANK_VAL_TO_PLURAL[quads[0]]}`, false);
  }

  // 4. Full House
  if (trips.length > 0 && (trips.length >= 2 || pairs.length > 0)) {
    const tripRank = trips[0];
    const pairRank = trips.length >= 2 ? trips[1] : pairs[0];
    return makeResult(
      4,
      "Full House",
      `${RANK_VAL_TO_PLURAL[tripRank]} full of ${RANK_VAL_TO_PLURAL[pairRank]}`,
      false
    );
  }

  // 5. Flush
  for (let s = 0; s < 4; s++) {
    if (suitCounts[s] >= 5) {
      let hiFlush = 14;
      while (hiFlush >= 2 && (suitMasks[s] & (1 << hiFlush)) === 0) hiFlush--;
      return makeResult(5, "Flush", `${RANK_VAL_TO_SINGULAR[hiFlush]}-high Flush`, false);
    }
  }

  // 6. Straight
  const straightHigh = findHighestStraight(allRankMask);
  if (straightHigh > 0) {
    return makeResult(6, "Straight", `${RANK_VAL_TO_SINGULAR[straightHigh]}-high Straight`, false);
  }

  // 7. Three of a Kind
  if (trips.length > 0) {
    return makeResult(7, "Three of a Kind", `Three ${RANK_VAL_TO_PLURAL[trips[0]]}`, false);
  }

  // 8. Two Pair
  if (pairs.length >= 2) {
    return makeResult(
      8,
      "Two Pair",
      `${RANK_VAL_TO_PLURAL[pairs[0]]} & ${RANK_VAL_TO_PLURAL[pairs[1]]}`,
      false
    );
  }

  // 9. One Pair
  if (pairs.length === 1) {
    return makeResult(9, "Pair", `Pair of ${RANK_VAL_TO_PLURAL[pairs[0]]}`, false);
  }

  // 10. High Card
  const highRank = singles[0] ?? 14;
  return makeResult(10, "High Card", `${RANK_VAL_TO_SINGULAR[highRank]}-high`, false);
}
