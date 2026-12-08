import fs from "node:fs";
import path from "node:path";
import { PokerTable, Street } from "../engine/game";
import { Rng } from "../engine/rng";
import { CFRBot } from "./cfrBot";
import { LAGBot, TAGBot } from "./heuristicBot";
import { BaseBot } from "./interface";
import { NeuralBot, NeuralSubgameConfig } from "./neuralBot";
import {
  AggroLeagueBot,
  DisciplinedTrapStabBot,
  EquityStationTrapBot,
  PolarizedPressureBot,
  PostflopOverbetShoverBot,
  PushFoldShoverBot,
  RedLineManiacBot,
  RiverTrapBluffBot,
  StandaloneFourBetFlopSpamBot,
  StandaloneIsoLimpOversizeBot,
  StatPoisonOversizeBot,
  StealthCheckRaiseBot
} from "./neuralTrainer";
import { OpponentTracker } from "./opponentModel";

function getArg(args: string[], flag: string, fallback = ""): string {
  const idx = args.indexOf(flag);
  return idx !== -1 && args[idx + 1] !== undefined ? args[idx + 1] : fallback;
}

function hasFlag(args: string[], flag: string): boolean {
  return args.includes(flag);
}

function makeLiveNeuralBot(
  checkpointDir: string,
  seed: number,
  subgameOverride?: Partial<NeuralSubgameConfig>
): NeuralBot {
  const policyPath = path.join(checkpointDir, "neural_policy.json");
  return new NeuralBot(
    policyPath,
    48,
    seed,
    0.025,
    0.48,
    6,
    false,
    true,
    0.0,
    {
      checkpointDir,
      ...subgameOverride
    }
  );
}

function playSingleHand(
  table: PokerTable,
  bots: BaseBot[],
  tracker: OpponentTracker,
  startStack: number,
  onDecision?: (street: Street, seatIdx: number, elapsedMs: number) => void
): void {
  for (const s of table.seats) {
    if (s) s.stack = startStack;
  }
  table.startHand();
  tracker.onHandStart(table);
  let guard = 0;
  while (table.street !== Street.SHOWDOWN && table.street !== Street.WAITING && guard < 80) {
    const seatIdx = table.actionSeat;
    if (seatIdx < 0) break;
    const seat = table.seats[seatIdx];
    if (!seat) break;
    const stBefore = table.street;
    const ctx = tracker.captureContext(table, seatIdx);
    const t0 = performance.now();
    const [act, amt] = bots[seatIdx].act(table, seatIdx, tracker);
    const dt = performance.now() - t0;
    if (onDecision) onDecision(stBefore, seatIdx, dt);
    try {
      table.applyAction(seatIdx, act, amt);
      tracker.recordAction(seat.playerId, stBefore, act, ctx);
    } catch {
      const legal = table.getLegalActions(seatIdx);
      const fb = legal.canCheck ? "check" : "fold";
      table.applyAction(seatIdx, fb, 0);
      tracker.recordAction(seat.playerId, stBefore, fb, ctx);
    }
    guard += 1;
  }
}

function runDuplicateHu(
  heroFactory: (seed: number) => BaseBot,
  oppFactory: (seed: number) => BaseBot,
  hands: number,
  seed: number
): { bbPer100: number; seBbPer100: number; handDeltasBb: number[] } {
  const half = Math.max(100, Math.floor(hands / 2));
  const bb = 20;
  const startStack = 2000;
  const handDeltasBb: number[] = [];

  const runHalf = (heroSeat: 0 | 1) => {
    const table = new PokerTable({
      maxSeats: 2,
      smallBlind: 10,
      bigBlind: bb,
      startingStack: startStack,
      rng: new Rng(seed)
    });
    const tracker = new OpponentTracker();
    const hero = heroFactory(seed + (heroSeat === 0 ? 101 : 307));
    const opp = oppFactory(seed + (heroSeat === 0 ? 211 : 419));
    const bots = heroSeat === 0 ? [hero, opp] : [opp, hero];
    table.seatPlayer(heroSeat === 0 ? "hero" : "opp", "P0", { stack: startStack, isBot: true });
    table.seatPlayer(heroSeat === 1 ? "hero" : "opp", "P1", { stack: startStack, isBot: true });

    for (let h = 0; h < half; h++) {
      playSingleHand(table, bots, tracker, startStack);
      handDeltasBb.push((table.seats[heroSeat]!.stack - startStack) / bb);
    }
  };

  runHalf(0);
  runHalf(1);

  const n = handDeltasBb.length;
  let sum = 0;
  for (let i = 0; i < n; i++) sum += handDeltasBb[i];
  const meanBb = sum / Math.max(1, n);
  let varSum = 0;
  for (let i = 0; i < n; i++) {
    const d = handDeltasBb[i] - meanBb;
    varSum += d * d;
  }
  const sd = Math.sqrt(varSum / Math.max(1, n - 1));
  const se = (sd / Math.sqrt(Math.max(1, n))) * 100;
  return {
    bbPer100: meanBb * 100,
    seBbPer100: se,
    handDeltasBb
  };
}

function percentile95(arr: number[]): number {
  if (arr.length === 0) return 0;
  const sorted = [...arr].sort((a, b) => a - b);
  const idx = Math.min(sorted.length - 1, Math.floor(sorted.length * 0.95));
  return sorted[idx];
}

function average(arr: number[]): number {
  if (arr.length === 0) return 0;
  let s = 0;
  for (let i = 0; i < arr.length; i++) s += arr[i];
  return s / arr.length;
}

function measureLatencyGate(
  candidateDir: string,
  subgameOverride?: Partial<NeuralSubgameConfig>,
  seed = 7771
): {
  passed: boolean;
  stats: Record<string, { count: number; avgMs: number; p95Ms: number; budgetMs: number }>;
} {
  const times: Record<string, number[]> = {
    [Street.PREFLOP]: [],
    [Street.FLOP]: [],
    [Street.TURN]: [],
    [Street.RIVER]: []
  };

  const table = new PokerTable({
    maxSeats: 2,
    smallBlind: 10,
    bigBlind: 20,
    startingStack: 2000,
    rng: new Rng(seed)
  });
  const tracker = new OpponentTracker();
  const bots = [
    makeLiveNeuralBot(candidateDir, seed + 1, subgameOverride),
    makeLiveNeuralBot(candidateDir, seed + 2, subgameOverride)
  ];
  table.seatPlayer("n0", "n0", { stack: 2000, isBot: true });
  table.seatPlayer("n1", "n1", { stack: 2000, isBot: true });

  for (let h = 0; h < 600; h++) {
    playSingleHand(table, bots, tracker, 2000, (street, _seat, dt) => {
      if (times[street]) times[street].push(dt);
    });
    if (
      times[Street.PREFLOP].length >= 250 &&
      times[Street.FLOP].length >= 160 &&
      times[Street.TURN].length >= 120 &&
      times[Street.RIVER].length >= 90
    ) {
      break;
    }
  }

  const flopEnabled =
    (subgameOverride?.flopFacingBlend ?? 0) > 0 || (subgameOverride?.flopLeadBlend ?? 0) > 0;
  const budgets: Record<string, number> = {
    [Street.PREFLOP]: 2.0,
    [Street.FLOP]: flopEnabled ? 45.0 : 2.0,
    [Street.TURN]: 50.0,
    [Street.RIVER]: 45.0
  };

  const stats: Record<string, { count: number; avgMs: number; p95Ms: number; budgetMs: number }> = {};
  let passed = true;
  for (const st of [Street.PREFLOP, Street.FLOP, Street.TURN, Street.RIVER]) {
    const p95 = percentile95(times[st]);
    const avg = average(times[st]);
    const budget = budgets[st];
    if (p95 > budget) passed = false;
    stats[st] = {
      count: times[st].length,
      avgMs: Math.round(avg * 100) / 100,
      p95Ms: Math.round(p95 * 100) / 100,
      budgetMs: budget
    };
  }
  return { passed, stats };
}

function runSixMaxRotatedArena(
  checkpointDir: string,
  handsTotal: number,
  seed: number,
  subgameOverride?: Partial<NeuralSubgameConfig>
): Record<string, number> {
  const names = ["neural", "tag", "lag", "cfr", "polar", "aggro"];
  const chips: Record<string, number> = Object.fromEntries(names.map((n) => [n, 0]));
  const handsPerRot = Math.max(50, Math.floor(handsTotal / 6));
  const bb = 20;
  const startStack = 2000;

  for (let rot = 0; rot < 6; rot++) {
    const rotated = names.map((_, idx) => names[(idx + rot) % names.length]);
    const table = new PokerTable({
      maxSeats: 6,
      smallBlind: 10,
      bigBlind: bb,
      startingStack: startStack,
      rng: new Rng(seed + rot * 97)
    });
    const tracker = new OpponentTracker();
    const bots = rotated.map((kind, i) => {
      const s = seed + rot * 1000 + i * 31;
      if (kind === "neural") return makeLiveNeuralBot(checkpointDir, s, subgameOverride);
      if (kind === "tag") return new TAGBot(32, s);
      if (kind === "lag") return new LAGBot(28, s);
      if (kind === "cfr") return new CFRBot(path.join(checkpointDir, "cfr_policy.json"), 32, s);
      if (kind === "polar") return new PolarizedPressureBot(s);
      return new AggroLeagueBot(s);
    });
    rotated.forEach((kind) => {
      table.seatPlayer(kind, kind, { stack: startStack, isBot: true });
    });
    for (let h = 0; h < handsPerRot; h++) {
      playSingleHand(table, bots, tracker, startStack);
      for (const s of table.seats) {
        if (s) chips[s.playerId] += s.stack - startStack;
      }
    }
  }

  const actualHands = handsPerRot * 6;
  const bb100: Record<string, number> = {};
  for (const n of names) {
    bb100[n] = Math.round(((chips[n] / bb / actualHands) * 100) * 100) / 100;
  }
  return bb100;
}

function runRedTeamGauntlet(
  checkpointDir: string,
  handsPerAdv: number,
  seed: number,
  subgameOverride?: Partial<NeuralSubgameConfig>
): { passed: boolean; avgBbPer100: number; results: Array<{ name: string; bbPer100: number }> } {
  const adversaries: Array<{ name: string; make: (s: number) => BaseBot }> = [
    { name: "AggroLeague", make: (s) => new AggroLeagueBot(s) },
    { name: "RiverTrapBluff", make: (s) => new RiverTrapBluffBot(s) },
    { name: "RedLineManiac", make: (s) => new RedLineManiacBot(s) },
    { name: "StealthCheckRaise", make: (s) => new StealthCheckRaiseBot(s) },
    { name: "DisciplinedTrapStab", make: (s) => new DisciplinedTrapStabBot(s) },
    { name: "EquityStationTrap", make: (s) => new EquityStationTrapBot(s) },
    { name: "PushFoldShover", make: () => new PushFoldShoverBot(0.55, 0.57, true) },
    { name: "PostflopOverbetShover", make: (s) => new PostflopOverbetShoverBot(s) },
    { name: "StatPoisonOversize", make: (s) => new StatPoisonOversizeBot(4.5, 0.3, 0.74, 0.74, s) },
    { name: "PolarizedPressure", make: (s) => new PolarizedPressureBot(s) },
    { name: "4BetFlopSpam", make: (s) => new StandaloneFourBetFlopSpamBot(s) },
    { name: "IsoLimpOversize10", make: (s) => new StandaloneIsoLimpOversizeBot([8, 10, 12], 0.0, s) }
  ];

  const results: Array<{ name: string; bbPer100: number }> = [];
  let sum = 0;
  let passed = true;

  for (let i = 0; i < adversaries.length; i++) {
    const adv = adversaries[i];
    const res = runDuplicateHu(
      (s) => makeLiveNeuralBot(checkpointDir, s, subgameOverride),
      adv.make,
      handsPerAdv,
      seed + i * 503
    );
    const rounded = Math.round(res.bbPer100 * 100) / 100;
    results.push({ name: adv.name, bbPer100: rounded });
    sum += rounded;
    if (rounded < -15.0) passed = false;
  }

  return {
    passed,
    avgBbPer100: Math.round((sum / adversaries.length) * 100) / 100,
    results
  };
}

function applyFlopWinnerToNeuralBot(cfg: {
  flopFacingBlend: number;
  flopLeadBlend: number;
  flopIterations: number;
  flopRunoutSamples: number;
}): void {
  const filePath = path.resolve("server/bot/neuralBot.ts");
  let src = fs.readFileSync(filePath, "utf-8");
  src = src
    .replace(
      /this\.flopFacingBlend = subgameConfig\?\.flopFacingBlend \?\? [0-9.]+;/,
      `this.flopFacingBlend = subgameConfig?.flopFacingBlend ?? ${cfg.flopFacingBlend};`
    )
    .replace(
      /this\.flopLeadBlend = subgameConfig\?\.flopLeadBlend \?\? [0-9.]+;/,
      `this.flopLeadBlend = subgameConfig?.flopLeadBlend ?? ${cfg.flopLeadBlend};`
    )
    .replace(
      /this\.flopIterations = subgameConfig\?\.flopIterations \?\? [0-9]+;/,
      `this.flopIterations = subgameConfig?.flopIterations ?? ${cfg.flopIterations};`
    )
    .replace(
      /this\.flopRunoutSamples = subgameConfig\?\.flopRunoutSamples \?\? [0-9]+;/,
      `this.flopRunoutSamples = subgameConfig?.flopRunoutSamples ?? ${cfg.flopRunoutSamples};`
    );
  fs.writeFileSync(filePath, src, "utf-8");
}

function runFlopSweep(
  candidateDir: string,
  baselineDir: string,
  hands: number,
  seed: number,
  applyWinner: boolean
) {
  const grid: Array<{
    flopFacingBlend: number;
    flopLeadBlend: number;
    flopIterations: number;
    flopRunoutSamples: number;
  }> = [
    { flopFacingBlend: 0.2, flopLeadBlend: 0.0, flopIterations: 10, flopRunoutSamples: 8 },
    { flopFacingBlend: 0.3, flopLeadBlend: 0.0, flopIterations: 12, flopRunoutSamples: 10 },
    { flopFacingBlend: 0.4, flopLeadBlend: 0.15, flopIterations: 12, flopRunoutSamples: 10 },
    { flopFacingBlend: 0.35, flopLeadBlend: 0.2, flopIterations: 14, flopRunoutSamples: 12 }
  ];

  const results: Array<{
    config: (typeof grid)[number];
    bbPer100: number;
    seBbPer100: number;
    flopP95Ms: number;
    latencyOk: boolean;
  }> = [];

  for (let i = 0; i < grid.length; i++) {
    const cfg = grid[i];
    const lat = measureLatencyGate(candidateDir, cfg, seed + i * 71);
    const flopP95 = lat.stats[Street.FLOP]?.p95Ms ?? 999;
    const hu = runDuplicateHu(
      (s) => makeLiveNeuralBot(candidateDir, s, cfg),
      (s) => makeLiveNeuralBot(baselineDir, s),
      hands,
      seed + i * 193
    );
    results.push({
      config: cfg,
      bbPer100: Math.round(hu.bbPer100 * 100) / 100,
      seBbPer100: Math.round(hu.seBbPer100 * 100) / 100,
      flopP95Ms: flopP95,
      latencyOk: flopP95 <= 45.0
    });
    console.log(
      `[flop-sweep ${i + 1}/${grid.length}] facing=${cfg.flopFacingBlend} lead=${cfg.flopLeadBlend} iters=${cfg.flopIterations} runouts=${cfg.flopRunoutSamples} -> ${hu.bbPer100.toFixed(2)} ± ${hu.seBbPer100.toFixed(2)} bb/100 | flopP95=${flopP95}ms`
    );
  }

  const valid = results.filter((r) => r.latencyOk).sort((a, b) => b.bbPer100 - a.bbPer100);
  const winner = valid[0] ?? null;
  if (winner && winner.bbPer100 > 2.0 && applyWinner) {
    applyFlopWinnerToNeuralBot(winner.config);
    console.log(`Applied winning Flop config to server/bot/neuralBot.ts:`, winner.config);
  }
  return { results, winner };
}

function main(): void {
  const args = process.argv.slice(2);
  const candidateDir = path.resolve(getArg(args, "--candidate", "checkpoints"));
  const baselineDir = path.resolve(getArg(args, "--baseline", candidateDir));
  const huHands = Number(getArg(args, "--hu-hands", "2000"));
  const arenaHands = Number(getArg(args, "--arena-hands", "2400"));
  const advHands = Number(getArg(args, "--adv-hands", "1000"));
  const sweepHands = Number(getArg(args, "--sweep-hands", "1200"));
  const seed = Number(getArg(args, "--seed", "202608"));
  const doFlopSweep = hasFlag(args, "--flop-sweep");
  const applyFlop = hasFlag(args, "--apply-flop-winner");
  const outJson = getArg(args, "--out-json", "colab_data/gates_report.json");

  let flopSweepResult: ReturnType<typeof runFlopSweep> | null = null;
  let activeSubgame: Partial<NeuralSubgameConfig> | undefined;
  if (doFlopSweep) {
    console.log("=== Running Flop Solver Blend Sweep ===");
    flopSweepResult = runFlopSweep(candidateDir, baselineDir, sweepHands, seed, applyFlop);
    if (flopSweepResult.winner && flopSweepResult.winner.bbPer100 > 2.0) {
      activeSubgame = flopSweepResult.winner.config;
    }
  }

  console.log("=== Gate 3: Live Single-CPU Latency Check ===");
  const latency = measureLatencyGate(candidateDir, activeSubgame, seed);
  console.log("Latency stats:", latency.stats, "passed=", latency.passed);

  console.log(`=== Gate 4A: Duplicate HU vs Baseline (${huHands} hands) ===`);
  const huVsBase = runDuplicateHu(
    (s) => makeLiveNeuralBot(candidateDir, s, activeSubgame),
    (s) => makeLiveNeuralBot(baselineDir, s),
    huHands,
    seed + 111
  );
  const huPassed = candidateDir === baselineDir ? true : huVsBase.bbPer100 > 0;
  console.log(
    `HU Duplicate Candidate vs Baseline: ${huVsBase.bbPer100.toFixed(2)} ± ${huVsBase.seBbPer100.toFixed(2)} bb/100 (passed=${huPassed})`
  );

  console.log(`=== Gate 4B: 6-Max Seat-Rotated Arena (${arenaHands} hands) ===`);
  const candArena = runSixMaxRotatedArena(candidateDir, arenaHands, seed + 222, activeSubgame);
  const baseArena =
    candidateDir === baselineDir
      ? candArena
      : runSixMaxRotatedArena(baselineDir, arenaHands, seed + 222);
  const candBest = Math.max(...Object.values(candArena));
  const arenaPassed = candArena.neural >= candBest && candArena.neural >= baseArena.neural;
  console.log("Candidate 6-Max:", candArena);
  console.log("Baseline 6-Max:", baseArena, "passed=", arenaPassed);

  console.log(`=== Gate 5: 12-Adversary Red-Team Gauntlet (${advHands} hands each) ===`);
  const gauntlet = runRedTeamGauntlet(candidateDir, advHands, seed + 333, activeSubgame);
  for (const r of gauntlet.results) {
    console.log(`  ${r.name.padEnd(22)} ${r.bbPer100.toFixed(2)} bb/100`);
  }
  console.log(`Gauntlet avg=${gauntlet.avgBbPer100} bb/100 | passed=${gauntlet.passed}`);

  const allPassed = latency.passed && huPassed && arenaPassed && gauntlet.passed;
  const report = {
    allPassed,
    latency,
    huVsBaseline: {
      bbPer100: Math.round(huVsBase.bbPer100 * 100) / 100,
      seBbPer100: Math.round(huVsBase.seBbPer100 * 100) / 100,
      passed: huPassed
    },
    sixMaxArena: {
      candidate: candArena,
      baseline: baseArena,
      passed: arenaPassed
    },
    gauntlet,
    flopSweep: flopSweepResult
  };

  const outDir = path.dirname(outJson);
  if (outDir && outDir !== ".") fs.mkdirSync(outDir, { recursive: true });
  fs.writeFileSync(outJson, JSON.stringify(report, null, 2));
  console.log(`Gate Report written -> ${outJson} | OVERALL PASS = ${allPassed}`);
  if (!allPassed) {
    process.exit(2);
  }
}

main();
