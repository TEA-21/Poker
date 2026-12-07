import { PokerTable, Street } from "../engine/game";
import { Rng } from "../engine/rng";
import { positionBucket, preflopStrength, evaluateHeroHandState } from "./abstraction";
import { CFRBot } from "./cfrBot";
import { LAGBot, RandomBot, TAGBot } from "./heuristicBot";
import { BaseBot } from "./interface";
import { NeuralBot } from "./neuralBot";
import { OpponentTracker } from "./opponentModel";

class ExploitProBot implements BaseBot {
  public readonly name = "ExploitProBot";
  private rng: Rng;

  constructor(seed?: number) {
    this.rng = new Rng(seed);
  }

  act(table: PokerTable, seatIdx: number): [string, number] {
    const seat = table.seats[seatIdx];
    if (!seat) return ["fold", 0];
    const legal = table.getLegalActions(seatIdx);
    const pos = positionBucket(table, seatIdx);

    if (table.street === Street.PREFLOP) {
      const hu = preflopStrength(seat.holeCards);
      if (legal.canRaise && table.raisesThisStreet === 0) {
        if (pos >= 1 || hu >= 0.45) {
          const sz = Math.trunc(table.bigBlind * 2.5);
          return ["raise", Math.max(legal.minRaiseTo, Math.min(legal.maxRaiseTo, sz))];
        }
      }
      if (legal.canRaise && table.raisesThisStreet === 1) {
        if (hu >= 0.56 || (pos === 2 && this.rng.next() < 0.45)) {
          const sz = Math.trunc(table.currentBet * 3.0);
          return ["raise", Math.max(legal.minRaiseTo, Math.min(legal.maxRaiseTo, sz))];
        }
      }
      if (legal.canCheck) return ["check", 0];
      if (hu >= 0.68 && legal.callAmount <= table.bigBlind * 14) return ["call", 0];
      if (hu >= 0.78) return ["call", 0];
      return ["fold", 0];
    }

    const hs = evaluateHeroHandState(seat.holeCards, table.communityCards);
    if (legal.canCheck) {
      if (legal.canRaise && (hs.hasTopPairOrBetter || (table.street === Street.FLOP && this.rng.next() < 0.65))) {
        const bet = Math.trunc(table.pot * 0.65);
        return ["raise", Math.max(legal.minRaiseTo, Math.min(legal.maxRaiseTo, bet))];
      }
      return ["check", 0];
    }
    if (hs.effectiveCategory >= 2) {
      if (legal.canRaise && table.raisesThisStreet < 2) {
        const target = table.currentBet + Math.trunc((table.pot + legal.callAmount) * 0.75);
        return ["raise", Math.max(legal.minRaiseTo, Math.min(legal.maxRaiseTo, target))];
      }
      return ["call", 0];
    }
    if (hs.hasTopPairOrBetter && legal.callAmount <= table.pot * 0.85) {
      return ["call", 0];
    }
    return ["fold", 0];
  }
}

function makeBot(kind: string, checkpoint: string, seed: number): BaseBot {
  const k = kind.toLowerCase().trim();
  if (k === "neural" || k === "nn") return new NeuralBot("checkpoints/neural_policy.json", 32, seed);
  if (k === "cfr") return new CFRBot(checkpoint, 32, seed);
  if (k === "tag") return new TAGBot(32, seed);
  if (k === "lag") return new LAGBot(28, seed);
  if (k === "exploit") return new ExploitProBot(seed);
  if (k === "random") return new RandomBot(seed);
  throw new Error(`Unknown bot type: ${kind}`);
}

export interface BenchmarkRow {
  netChips: number;
  bbPer100: number;
  vpipPct: number;
  pfrPct: number;
  preflopShoves: number;
}

export function runBenchmark(options: {
  lineup: string[];
  hands?: number;
  checkpoint?: string;
  smallBlind?: number;
  bigBlind?: number;
  startingStack?: number;
  seed?: number;
}) {
  const lineup = options.lineup;
  const hands = options.hands ?? 600;
  const checkpoint = options.checkpoint ?? "checkpoints/cfr_policy.json";
  const smallBlind = options.smallBlind ?? 10;
  const bigBlind = options.bigBlind ?? 20;
  const startingStack = options.startingStack ?? 2000;
  const seed = options.seed ?? 123;

  const rng = new Rng(seed);
  const bots = lineup.map((kind, i) => makeBot(kind, checkpoint, seed + i * 17));
  const labels = lineup.map((kind, i) => `${kind}_${i}`);
  const tracker = new OpponentTracker();

  const netChips: Record<string, number> = Object.fromEntries(labels.map((l) => [l, 0]));
  const vpipHands: Record<string, number> = Object.fromEntries(labels.map((l) => [l, 0]));
  const pfrHands: Record<string, number> = Object.fromEntries(labels.map((l) => [l, 0]));
  const preflopShoves: Record<string, number> = Object.fromEntries(labels.map((l) => [l, 0]));

  const table = new PokerTable({
    maxSeats: lineup.length,
    smallBlind,
    bigBlind,
    startingStack,
    rng
  });
  labels.forEach((label, i) => {
    table.seatPlayer(label, label, { stack: startingStack, isBot: true, botType: lineup[i] });
  });

  const t0 = performance.now();
  for (let h = 0; h < hands; h++) {
    for (const s of table.seats) {
      if (s) s.stack = startingStack;
    }
    table.startHand();
    tracker.onHandStart(table);

    const handVpip = new Set<string>();
    const handPfr = new Set<string>();

    while (table.street !== Street.SHOWDOWN && table.actionSeat !== -1) {
      const seatIdx = table.actionSeat;
      const seat = table.seats[seatIdx]!;
      const [act, amt] = bots[seatIdx].act(table, seatIdx, tracker);
      if (table.street === Street.PREFLOP) {
        if (act === "call" || act === "raise" || act === "bet") {
          handVpip.add(seat.playerId);
        }
        if (act === "raise" || act === "bet") {
          handPfr.add(seat.playerId);
          if (amt >= seat.betThisStreet + seat.stack && table.raisesThisStreet < 2) {
            preflopShoves[seat.playerId] += 1;
          }
        }
      }
      const streetBefore = table.street;
      const trackCtx = tracker.captureContext(table, seatIdx);
      table.applyAction(seatIdx, act, amt);
      tracker.recordAction(seat.playerId, streetBefore, act, trackCtx);
    }

    for (const s of table.seats) {
      if (!s) continue;
      netChips[s.playerId] += s.stack - startingStack;
      if (handVpip.has(s.playerId)) vpipHands[s.playerId] += 1;
      if (handPfr.has(s.playerId)) pfrHands[s.playerId] += 1;
    }
  }

  const elapsedSec = (performance.now() - t0) / 1000;
  const results: Record<string, BenchmarkRow> = {};
  for (const label of labels) {
    const bbWon = netChips[label] / bigBlind;
    results[label] = {
      netChips: netChips[label],
      bbPer100: Math.round((bbWon / Math.max(1, hands)) * 10000) / 100,
      vpipPct: Math.round((vpipHands[label] / Math.max(1, hands)) * 1000) / 10,
      pfrPct: Math.round((pfrHands[label] / Math.max(1, hands)) * 1000) / 10,
      preflopShoves: preflopShoves[label]
    };
  }

  return {
    results,
    meta: {
      hands,
      elapsedSec: Math.round(elapsedSec * 100) / 100,
      handsPerSec: Math.round((hands / Math.max(1e-6, elapsedSec)) * 10) / 10
    }
  };
}

if (process.argv[1]?.endsWith("arena.ts")) {
  const args = process.argv.slice(2);
  const getArg = (flag: string, fallback: string) => {
    const idx = args.indexOf(flag);
    return idx !== -1 && args[idx + 1] ? args[idx + 1] : fallback;
  };
  const hands = Number(getArg("--hands", "800"));
  const lineup = getArg("--lineup", "cfr,tag,lag,cfr,tag,random").split(",");
  const checkpoint = getArg("--checkpoint", "checkpoints/cfr_policy.json");
  const seed = Number(getArg("--seed", "123"));

  const { results, meta } = runBenchmark({ lineup, hands, checkpoint, seed });
  console.log(`Completed ${meta.hands} hands in ${meta.elapsedSec}s (${meta.handsPerSec} hands/s)`);
  console.log("Seat/Bot       Net Chips    bb/100    VPIP%     PFR%   DeepShoves");
  console.log("-".repeat(66));
  for (const [label, row] of Object.entries(results)) {
    console.log(
      `${label.padEnd(14)} ${String(row.netChips).padStart(9)} ${row.bbPer100.toFixed(2).padStart(9)} ${row.vpipPct.toFixed(1).padStart(8)} ${row.pfrPct.toFixed(1).padStart(8)} ${String(row.preflopShoves).padStart(12)}`
    );
  }
}
