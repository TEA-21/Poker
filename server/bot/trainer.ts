import fs from "node:fs";
import path from "node:path";
import { PokerTable, Street } from "../engine/game";
import { Rng } from "../engine/rng";
import {
  ABSTRACT_ACTIONS,
  abstractToConcrete,
  buildInfosetKey,
  legalAbstractIndices
} from "./abstraction";

export interface DCFRTrainerOptions {
  numPlayers?: number;
  smallBlind?: number;
  bigBlind?: number;
  startingStack?: number;
  equityRollouts?: number;
  maxRaisesPerStreet?: number;
  burnIn?: number;
  alpha?: number;
  beta?: number;
  gamma?: number;
  seed?: number;
}

export class DCFRTrainer {
  public readonly numPlayers: number;
  public readonly smallBlind: number;
  public readonly bigBlind: number;
  public readonly startingStack: number;
  public readonly equityRollouts: number;
  public readonly maxRaisesPerStreet: number;
  public readonly burnIn: number;
  public readonly alpha: number;
  public readonly beta: number;
  public readonly gamma: number;
  private rng: Rng;

  public regretSum = new Map<string, number[]>();
  public strategySum = new Map<string, number[]>();
  public visits = new Map<string, number>();
  public iterations = 0;
  private readonly nActions = ABSTRACT_ACTIONS.length;

  constructor(options: DCFRTrainerOptions = {}) {
    this.numPlayers = options.numPlayers ?? 6;
    this.smallBlind = options.smallBlind ?? 10;
    this.bigBlind = options.bigBlind ?? 20;
    this.startingStack = options.startingStack ?? 2000;
    this.equityRollouts = options.equityRollouts ?? 12;
    this.maxRaisesPerStreet = options.maxRaisesPerStreet ?? 2;
    this.burnIn = options.burnIn ?? 400;
    this.alpha = options.alpha ?? 1.5;
    this.beta = options.beta ?? 0.0;
    this.gamma = options.gamma ?? 2.0;
    this.rng = new Rng(options.seed ?? 42);
  }

  private getStrategy(key: string, validIndices: number[]): number[] {
    let regrets = this.regretSum.get(key);
    if (!regrets) {
      regrets = new Array<number>(this.nActions).fill(0);
      this.regretSum.set(key, regrets);
      this.strategySum.set(key, new Array<number>(this.nActions).fill(0));
      this.visits.set(key, 0);
    }

    const positive = new Array<number>(this.nActions).fill(0);
    let norm = 0;
    for (const idx of validIndices) {
      const val = regrets[idx] > 0 ? regrets[idx] : 0;
      positive[idx] = val;
      norm += val;
    }

    const strategy = new Array<number>(this.nActions).fill(0);
    if (norm > 0) {
      for (const idx of validIndices) {
        strategy[idx] = positive[idx] / norm;
      }
    } else {
      const uniform = 1 / validIndices.length;
      for (const idx of validIndices) {
        strategy[idx] = uniform;
      }
    }
    return strategy;
  }

  private sampleAction(strategy: number[], validIndices: number[]): number {
    const r = this.rng.next();
    let acc = 0;
    for (const idx of validIndices) {
      acc += strategy[idx];
      if (r <= acc) return idx;
    }
    return validIndices[validIndices.length - 1];
  }

  private cfr(table: PokerTable, traverser: number, depth = 0): number {
    if (table.street === Street.SHOWDOWN || table.actionSeat === -1 || depth > 34) {
      const seat = table.seats[traverser];
      return seat ? (seat.stack - this.startingStack) / this.bigBlind : 0;
    }

    const currentSeat = table.actionSeat;
    const legal = table.getLegalActions(currentSeat);
    let validIndices = legalAbstractIndices(legal, table, currentSeat);
    if (table.raisesThisStreet >= this.maxRaisesPerStreet) {
      const filtered = validIndices.filter((i) => i <= 1);
      if (filtered.length > 0) validIndices = filtered;
    }

    const [key] = buildInfosetKey(table, currentSeat, this.equityRollouts, this.rng);
    const strategy = this.getStrategy(key, validIndices);
    this.visits.set(key, (this.visits.get(key) ?? 0) + 1);

    if (currentSeat === traverser) {
      const util = new Array<number>(this.nActions).fill(0);
      let nodeUtil = 0;
      for (const idx of validIndices) {
        const nextTable = table.clone(new Rng(this.rng.nextInt(1, 1_000_000_000)));
        const [act, amt] = abstractToConcrete(idx, nextTable, currentSeat, legal);
        nextTable.applyAction(currentSeat, act, amt);
        util[idx] = this.cfr(nextTable, traverser, depth + 1);
        nodeUtil += strategy[idx] * util[idx];
      }

      const regrets = this.regretSum.get(key)!;
      const t = Math.max(1, this.iterations);
      const posDiscount = Math.pow(t, this.alpha) / (Math.pow(t, this.alpha) + 1);
      const negDiscount = this.beta === 0 ? 0.5 : Math.pow(t, this.beta) / (Math.pow(t, this.beta) + 1);
      for (const idx of validIndices) {
        const prev = regrets[idx];
        const discounted = prev > 0 ? prev * posDiscount : prev * negDiscount;
        regrets[idx] = Math.max(0, discounted + (util[idx] - nodeUtil));
      }
      return nodeUtil;
    }

    if (this.iterations > this.burnIn) {
      const stratSum = this.strategySum.get(key)!;
      const weight = Math.pow((this.iterations - this.burnIn) / Math.max(1, this.iterations), this.gamma) * this.iterations;
      for (const idx of validIndices) {
        stratSum[idx] += weight * strategy[idx];
      }
    }

    const chosen = this.sampleAction(strategy, validIndices);
    const [act, amt] = abstractToConcrete(chosen, table, currentSeat, legal);
    table.applyAction(currentSeat, act, amt);
    return this.cfr(table, traverser, depth + 1);
  }

  private newTable(): PokerTable {
    const activePlayers = this.rng.next() < 0.35 ? 4 : this.numPlayers;
    const table = new PokerTable({
      maxSeats: activePlayers,
      smallBlind: this.smallBlind,
      bigBlind: this.bigBlind,
      startingStack: this.startingStack,
      rng: new Rng(this.rng.nextInt(1, 1_000_000_000))
    });
    for (let i = 0; i < activePlayers; i++) {
      table.seatPlayer(`p${i}`, `P${i}`, { stack: this.startingStack, isBot: true });
    }
    table.dealerSeat = this.rng.nextInt(0, activePlayers - 1);
    table.startHand();
    return table;
  }

  train(iterations: number, logEvery = 2000): void {
    const start = performance.now();
    for (let step = 1; step <= iterations; step++) {
      this.iterations += 1;
      const table = this.newTable();
      const traverser = step % table.maxSeats;
      this.cfr(table, traverser, 0);
      if (logEvery > 0 && step % logEvery === 0) {
        const elapsed = (performance.now() - start) / 1000;
        const rate = step / Math.max(1e-6, elapsed);
        console.log(
          `iter=${this.iterations} infosets=${this.strategySum.size} speed=${rate.toFixed(1)} it/s elapsed=${elapsed.toFixed(1)}s`
        );
      }
    }
  }

  exportAveragePolicy(): Record<string, number[]> {
    const policy: Record<string, number[]> = {};
    for (const [key, sums] of this.strategySum.entries()) {
      const total = sums.reduce((a, b) => a + b, 0);
      if (total > 1e-9) {
        policy[key] = sums.map((v) => Math.round((v / total) * 100000) / 100000);
      } else {
        const regrets = this.regretSum.get(key) ?? new Array<number>(this.nActions).fill(0);
        const pos = regrets.map((r) => Math.max(0, r));
        const pTot = pos.reduce((a, b) => a + b, 0);
        if (pTot > 1e-9) {
          policy[key] = pos.map((v) => Math.round((v / pTot) * 100000) / 100000);
        }
      }
    }
    return policy;
  }

  save(outputPath: string): void {
    const dir = path.dirname(outputPath);
    if (dir && dir !== ".") {
      fs.mkdirSync(dir, { recursive: true });
    }
    const payload = {
      version: 4,
      algorithm: "DCFR",
      iterations: this.iterations,
      num_players: this.numPlayers,
      small_blind: this.smallBlind,
      big_blind: this.bigBlind,
      infoset_count: this.strategySum.size,
      policy: this.exportAveragePolicy(),
      visits: Object.fromEntries(this.visits.entries())
    };
    fs.writeFileSync(outputPath, JSON.stringify(payload), "utf-8");
  }
}

function runCli() {
  const args = process.argv.slice(2);
  const getArg = (flag: string, fallback: string) => {
    const idx = args.indexOf(flag);
    return idx !== -1 && args[idx + 1] ? args[idx + 1] : fallback;
  };
  const iterations = Number(getArg("--iterations", "30000"));
  const rollouts = Number(getArg("--rollouts", "6"));
  const burnIn = Number(getArg("--burn-in", "5000"));
  const output = getArg("--output", "checkpoints/cfr_policy.json");

  const trainer = new DCFRTrainer({
    numPlayers: 6,
    equityRollouts: rollouts,
    burnIn
  });
  trainer.train(iterations, 5000);
  trainer.save(output);
  console.log(`Saved DCFR v4 checkpoint to ${output} (${trainer.strategySum.size} infosets)`);
}

if (process.argv[1]?.endsWith("trainer.ts")) {
  runCli();
}
