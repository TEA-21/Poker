import { spawn } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { cardRank, cardSuit } from "../engine/cards";
import { PokerTable, Street } from "../engine/game";
import { Rng } from "../engine/rng";
import { preflopStrength } from "./abstraction";
import { CFRBot } from "./cfrBot";
import { LAGBot, TAGBot } from "./heuristicBot";
import { BaseBot } from "./interface";
import { isNativeKernelAvailable } from "./nativeKernel";
import {
  FEATURE_DIM,
  NEURAL_ACTION_COUNT,
  NeuralBot,
  NeuralPolicyPortfolio,
  TwinNeuralEnsemble,
  TwinNeuralWeights,
  extractNeuralFeatures,
  legalNeuralActions,
  loadPortfolioCached,
  neuralActionToConcrete
} from "./neuralBot";
import {
  AggroLeagueBot,
  EquityStationTrapBot,
  PolarizedPressureBot,
  RedLineManiacBot,
  RiverTrapBluffBot,
  StandaloneFourBetFlopSpamBot,
  StandaloneIsoLimpOversizeBot,
  StatPoisonOversizeBot,
  StealthCheckRaiseBot,
  TwinNeuralFQITrainer
} from "./neuralTrainer";
import { OpponentTracker } from "./opponentModel";
import { loadPreflopTableCached, trainPreflopMccfrTable } from "./preflopTable";
import {
  RANGE_MODEL_IN_DIM,
  classifyActionBucket,
  fillRangeFeatures
} from "./rangeModel";
import { RIVER_VAL_IN_DIM, loadRiverValueNetCached } from "./riverValueNet";
import {
  NUM_COMBOS,
  RiverValueTrainingRow,
  computeComboStrengthAndDraw,
  solveRiverForValueNetTraining,
  solveTurnForValueNetTraining
} from "./subgameSolver";

const COMBO_C1 = new Uint8Array(NUM_COMBOS);
const COMBO_C2 = new Uint8Array(NUM_COMBOS);
const COMBO_PRE = new Float32Array(NUM_COMBOS);

{
  let idx = 0;
  for (let c1 = 0; c1 < 52; c1++) {
    for (let c2 = c1 + 1; c2 < 52; c2++) {
      COMBO_C1[idx] = c1;
      COMBO_C2[idx] = c2;
      COMBO_PRE[idx] = preflopStrength([c1, c2]);
      idx += 1;
    }
  }
}

class BinaryRowWriter {
  private readonly fd: number;
  private readonly rowFloats: number;
  private readonly chunkRows: number;
  private readonly f32: Float32Array;
  private cursor = 0;
  public totalRows = 0;

  constructor(filePath: string, rowFloats: number, chunkRows = 4096) {
    const dir = path.dirname(filePath);
    if (dir && dir !== ".") fs.mkdirSync(dir, { recursive: true });
    this.fd = fs.openSync(filePath, "w");
    this.rowFloats = rowFloats;
    this.chunkRows = chunkRows;
    this.f32 = new Float32Array(chunkRows * rowFloats);
  }

  writeRow(row: ArrayLike<number>): void {
    const base = this.cursor * this.rowFloats;
    for (let i = 0; i < this.rowFloats; i++) {
      this.f32[base + i] = row[i];
    }
    this.cursor += 1;
    this.totalRows += 1;
    if (this.cursor >= this.chunkRows) {
      this.flush();
    }
  }

  flush(): void {
    if (this.cursor === 0) return;
    const byteLen = this.cursor * this.rowFloats * 4;
    const buf = Buffer.from(this.f32.buffer, this.f32.byteOffset, byteLen);
    fs.writeSync(this.fd, buf, 0, byteLen);
    this.cursor = 0;
  }

  close(): void {
    this.flush();
    fs.closeSync(this.fd);
  }
}

function getArg(args: string[], flag: string, fallback = ""): string {
  const idx = args.indexOf(flag);
  return idx !== -1 && args[idx + 1] !== undefined ? args[idx + 1] : fallback;
}

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

function sampleBoard(rng: Rng, count: number): number[] {
  const mode = rng.next();
  const used = new Uint8Array(52);
  const board: number[] = [];

  const pushCard = (c: number) => {
    if (c >= 0 && c < 52 && used[c] === 0 && board.length < count) {
      used[c] = 1;
      board.push(c);
    }
  };

  if (mode < 0.25) {
    const suit = rng.nextInt(0, 3);
    const targetFlush = rng.next() < 0.35 ? Math.min(4, count) : 3;
    for (let t = 0; t < 24 && board.length < targetFlush; t++) {
      const r = rng.nextInt(0, 12);
      pushCard(r * 4 + suit);
    }
  } else if (mode < 0.5) {
    const pairRank = rng.nextInt(0, 12);
    const s1 = rng.nextInt(0, 3);
    const s2 = (s1 + rng.nextInt(1, 3)) % 4;
    pushCard(pairRank * 4 + s1);
    pushCard(pairRank * 4 + s2);
    if (rng.next() < 0.25) {
      pushCard(pairRank * 4 + ((s2 + 1) % 4));
    }
  } else if (mode < 0.75) {
    const low = rng.nextInt(0, 8);
    const spanCount = Math.min(count, 4);
    for (let i = 0; i < spanCount; i++) {
      const r = (low + i + (rng.next() < 0.25 ? 1 : 0)) % 13;
      pushCard(r * 4 + rng.nextInt(0, 3));
    }
  }

  while (board.length < count) {
    pushCard(rng.nextInt(0, 51));
  }
  return board;
}

function sampleSubgameRanges(
  rng: Rng,
  board: readonly number[]
): { range0: Float64Array; range1: Float64Array; pot: number; effStack: number } {
  const dead = new Uint8Array(52);
  for (const c of board) dead[c] = 1;

  const liveList: number[] = [];
  for (let c = 0; c < NUM_COMBOS; c++) {
    if (dead[COMBO_C1[c]] === 0 && dead[COMBO_C2[c]] === 0) {
      liveList.push(c);
    }
  }
  const k = liveList.length;
  const boardStr = new Float32Array(k);
  const boardDraw = new Uint8Array(k);
  for (let i = 0; i < k; i++) {
    const c = liveList[i];
    const sd = computeComboStrengthAndDraw(COMBO_C1[c], COMBO_C2[c], board);
    boardStr[i] = sd.strength;
    boardDraw[i] = sd.isDraw;
  }

  const buildOneRange = (mode: number): Float64Array => {
    const r = new Float64Array(k);
    const cutoff = 0.25 + rng.next() * 0.55;
    const sharp = 4 + rng.next() * 10;
    const bluffProb = 0.05 + rng.next() * 0.28;
    const drawBias = 0.3 + rng.next() * 1.4;
    const capTop = 0.72 + rng.next() * 0.23;

    let sum = 0;
    for (let i = 0; i < k; i++) {
      const c = liveList[i];
      const pre = COMBO_PRE[c];
      const bs = boardStr[i];
      const dr = boardDraw[i];
      let w = 0.02;
      if (mode === 0) {
        w = 1 / (1 + Math.exp(-sharp * (pre - cutoff)));
        w *= 0.4 + 0.8 * bs + (dr ? drawBias * 0.35 : 0);
      } else if (mode === 1) {
        const nut = bs > 0.72 ? 1.0 : 0.08;
        const bluff = bs < 0.35 && (dr || pre > 0.48) ? bluffProb : 0.04;
        w = Math.max(nut, bluff) * (0.4 + 0.6 * pre);
      } else if (mode === 2) {
        w = pre > 0.28 ? (bs > capTop ? 0.15 : 0.3 + bs) : 0.05;
        if (dr) w *= drawBias;
      } else {
        w = 0.15 + 0.85 * Math.pow(pre, 0.7) * (0.35 + 0.75 * bs);
      }
      w *= 0.65 + 0.7 * rng.next();
      r[i] = Math.max(1e-4, w);
      sum += r[i];
    }
    const inv = 1 / Math.max(1e-12, sum);
    for (let i = 0; i < k; i++) r[i] *= inv;
    return r;
  };

  const m0 = rng.nextInt(0, 3);
  const m1 = rng.nextInt(0, 3);
  const range0 = buildOneRange(m0);
  const range1 = buildOneRange(m1);

  const sprDraw = rng.next();
  let spr: number;
  if (sprDraw < 0.25) spr = 0.35 + rng.next() * 1.15;
  else if (sprDraw < 0.6) spr = 1.5 + rng.next() * 3.0;
  else if (sprDraw < 0.85) spr = 4.5 + rng.next() * 3.5;
  else spr = 8.0 + rng.next() * 4.0;

  const bb = 20;
  const pot = Math.round((4 + rng.next() * 96) * bb);
  const effStack = Math.max(bb, Math.round(pot * spr));
  return { range0, range1, pot, effStack };
}

function writeValueRows(writer: BinaryRowWriter, rows: RiverValueTrainingRow[]): void {
  const buf = new Float32Array(RIVER_VAL_IN_DIM + 2);
  for (let i = 0; i < rows.length; i++) {
    const row = rows[i];
    for (let f = 0; f < RIVER_VAL_IN_DIM; f++) {
      buf[f] = row.features[f];
    }
    buf[RIVER_VAL_IN_DIM] = row.targetDelta;
    buf[RIVER_VAL_IN_DIM + 1] = row.weight;
    writer.writeRow(buf);
  }
}

function runRiverWorker(args: string[], shardIdx: number, totalShards: number): void {
  const totalSubgames = Number(getArg(args, "--subgames", "25000"));
  const iters = Number(getArg(args, "--iters", "90"));
  const seed = Number(getArg(args, "--seed", "20261")) + shardIdx * 7919;
  const outPath = getArg(args, "--out", "colab_data/river_data.bin");
  const targetCount =
    Math.floor(totalSubgames / totalShards) + (shardIdx < totalSubgames % totalShards ? 1 : 0);

  if (!isNativeKernelAvailable()) {
    throw new Error("Native dcfr_addon.node is required for fast river subgame generation.");
  }

  const rng = new Rng(seed);
  const writer = new BinaryRowWriter(outPath, RIVER_VAL_IN_DIM + 2);
  const t0 = performance.now();
  let solved = 0;

  for (let i = 0; i < targetCount; i++) {
    const board5 = sampleBoard(rng, 5);
    const { range0, range1, pot, effStack } = sampleSubgameRanges(rng, board5);
    const rows = solveRiverForValueNetTraining(board5, pot, effStack, 20, range0, range1, iters);
    writeValueRows(writer, rows);
    solved += 1;
    if (shardIdx === 0 && solved % 250 === 0) {
      const dt = (performance.now() - t0) / 1000;
      console.log(
        `[river shard 0/${totalShards}] ${solved}/${targetCount} subgames | rows=${writer.totalRows} | ${dt.toFixed(1)}s`
      );
    }
  }
  writer.close();
  console.log(
    `[river shard ${shardIdx}/${totalShards}] done: ${solved} subgames, ${writer.totalRows} rows -> ${outPath}`
  );
}

function runTurnWorker(args: string[], shardIdx: number, totalShards: number): void {
  const totalSubgames = Number(getArg(args, "--subgames", "10000"));
  const iters = Number(getArg(args, "--iters", "16"));
  const riverNetPath = getArg(args, "--river-net", "checkpoints/river_value_net.json");
  const seed = Number(getArg(args, "--seed", "30261")) + shardIdx * 7919;
  const outPath = getArg(args, "--out", "colab_data/turn_data.bin");
  const targetCount =
    Math.floor(totalSubgames / totalShards) + (shardIdx < totalSubgames % totalShards ? 1 : 0);

  if (!isNativeKernelAvailable()) {
    throw new Error("Native dcfr_addon.node is required for Turn subgame generation.");
  }
  const riverNet = loadRiverValueNetCached(path.resolve(riverNetPath));
  if (!riverNet) {
    throw new Error(`Failed to load RiverValueNet from ${riverNetPath}`);
  }

  const rng = new Rng(seed);
  const writer = new BinaryRowWriter(outPath, RIVER_VAL_IN_DIM + 2);
  const t0 = performance.now();
  let solved = 0;

  for (let i = 0; i < targetCount; i++) {
    const board4 = sampleBoard(rng, 4);
    const { range0, range1, pot, effStack } = sampleSubgameRanges(rng, board4);
    const rows = solveTurnForValueNetTraining(
      board4,
      pot,
      effStack,
      20,
      range0,
      range1,
      riverNet,
      iters
    );
    writeValueRows(writer, rows);
    solved += 1;
    if (shardIdx === 0 && solved % 100 === 0) {
      const dt = (performance.now() - t0) / 1000;
      console.log(
        `[turn shard 0/${totalShards}] ${solved}/${targetCount} subgames | rows=${writer.totalRows} | ${dt.toFixed(1)}s`
      );
    }
  }
  writer.close();
  console.log(
    `[turn shard ${shardIdx}/${totalShards}] done: ${solved} subgames, ${writer.totalRows} rows -> ${outPath}`
  );
}

function buildRangeBot(kind: string, seed: number, policyPath: string): BaseBot {
  if (kind === "neural") return new NeuralBot(policyPath, 24, seed, 0.03, 0.48, 4, false, false);
  if (kind === "cfr") return new CFRBot("checkpoints/cfr_policy.json", 24, seed);
  if (kind === "tag") return new TAGBot(24, seed);
  if (kind === "lag") return new LAGBot(24, seed);
  if (kind === "aggro") return new AggroLeagueBot(seed);
  if (kind === "trapper") return new RiverTrapBluffBot(seed);
  if (kind === "redline") return new RedLineManiacBot(seed);
  if (kind === "stealth") return new StealthCheckRaiseBot(seed);
  if (kind === "station") return new EquityStationTrapBot(seed);
  if (kind === "statpoison") return new StatPoisonOversizeBot(4.5, 0.3, 0.74, 0.74, seed);
  if (kind === "polar_press") return new PolarizedPressureBot(seed);
  if (kind === "fourbet_trap") return new StandaloneFourBetFlopSpamBot(seed);
  if (kind === "iso_limp10") return new StandaloneIsoLimpOversizeBot([8, 10, 12], 0.0, seed);
  return new TAGBot(24, seed);
}

function runRangeWorker(args: string[], shardIdx: number, totalShards: number): void {
  const totalSamples = Number(getArg(args, "--samples", "500000"));
  const policyPath = getArg(args, "--policy", "checkpoints/neural_policy.json");
  const seed = Number(getArg(args, "--seed", "40261")) + shardIdx * 7919;
  const outPath = getArg(args, "--out", "colab_data/range_data.bin");
  const targetSamples =
    Math.floor(totalSamples / totalShards) + (shardIdx < totalSamples % totalShards ? 1 : 0);

  const lineups: string[][] = [
    ["neural", "neural", "tag", "lag", "cfr", "polar_press"],
    ["neural", "cfr", "tag", "lag", "trapper", "station"],
    ["neural", "redline", "stealth", "statpoison", "fourbet_trap", "iso_limp10"],
    ["neural", "neural"],
    ["neural", "tag"],
    ["neural", "lag"],
    ["neural", "polar_press"],
    ["neural", "redline"],
    ["neural", "trapper"]
  ];

  const rng = new Rng(seed);
  const writer = new BinaryRowWriter(outPath, RANGE_MODEL_IN_DIM + 1);
  const featBuf = new Float64Array(RANGE_MODEL_IN_DIM);
  const rowBuf = new Float32Array(RANGE_MODEL_IN_DIM + 1);
  const bb = 20;
  const sb = 10;
  const startStack = 2000;
  const t0 = performance.now();
  let lIdx = shardIdx % lineups.length;

  while (writer.totalRows < targetSamples) {
    const lineup = lineups[lIdx % lineups.length];
    lIdx += 1;
    const table = new PokerTable({
      maxSeats: lineup.length,
      smallBlind: sb,
      bigBlind: bb,
      startingStack: startStack,
      rng
    });
    const tracker = new OpponentTracker();
    const bots = lineup.map((k, i) => buildRangeBot(k, rng.nextInt(1, 1_000_000) + i * 31, policyPath));
    lineup.forEach((k, i) => {
      table.seatPlayer(`${k}_${lIdx}_${i}`, `${k}_${i}`, {
        stack: startStack,
        isBot: true,
        botType: k
      });
    });

    for (let h = 0; h < 200 && writer.totalRows < targetSamples; h++) {
      for (const s of table.seats) {
        if (s && (s.stack < bb * 25 || s.stack > startStack * 2.4)) {
          s.stack = startStack;
        }
      }
      table.startHand();
      tracker.onHandStart(table);

      let guard = 0;
      while (
        table.street !== Street.SHOWDOWN &&
        table.street !== Street.WAITING &&
        guard < 80 &&
        writer.totalRows < targetSamples
      ) {
        const seatIdx = table.actionSeat;
        if (seatIdx < 0) break;
        const seat = table.seats[seatIdx];
        if (!seat || seat.holeCards.length < 2) break;
        const streetBefore = table.street;
        const potBefore = table.pot;
        const raisesBefore = table.raisesThisStreet;
        const betBefore = seat.betThisStreet;
        const legal = table.getLegalActions(seatIdx);
        const ctx = tracker.captureContext(table, seatIdx);

        let act: string;
        let amt: number;
        try {
          [act, amt] = bots[seatIdx].act(table, seatIdx, tracker);
        } catch {
          act = legal.canCheck ? "check" : "fold";
          amt = 0;
        }

        const c1 = seat.holeCards[0];
        const c2 = seat.holeCards[1];
        const facingBet = legal.callAmount;
        const callRatio = facingBet / Math.max(1, potBefore);
        const potBb = potBefore / bb;
        const profile = tracker.getOpponentProfile(seat.playerId);

        let strength = 0.5;
        let isDraw = 0;
        let isSuited = 0;
        const isPair = 0;
        if (streetBefore === Street.PREFLOP) {
          strength = preflopStrength(seat.holeCards);
          isSuited = cardSuit(c1) === cardSuit(c2) || cardRank(c1) === cardRank(c2) ? 1 : 0;
        } else {
          const sd = computeComboStrengthAndDraw(c1, c2, table.communityCards);
          strength = sd.strength;
          isDraw = sd.isDraw;
        }

        fillRangeFeatures(
          featBuf,
          streetBefore,
          strength,
          isDraw,
          isSuited,
          isPair,
          facingBet,
          callRatio,
          raisesBefore,
          potBb,
          profile
        );

        let putIn = 0;
        let betTotal = betBefore;
        if (act === "call") {
          putIn = Math.min(seat.stack, legal.callAmount);
          betTotal = betBefore + putIn;
        } else if (act === "raise" || act === "bet") {
          const clampedAmt = Math.max(legal.minRaiseTo, Math.min(legal.maxRaiseTo, amt));
          putIn = Math.max(0, clampedAmt - betBefore);
          betTotal = clampedAmt;
        }
        const bucket = classifyActionBucket(
          streetBefore,
          act,
          putIn,
          potBefore,
          betTotal / bb,
          raisesBefore
        );

        for (let f = 0; f < RANGE_MODEL_IN_DIM; f++) rowBuf[f] = featBuf[f];
        rowBuf[RANGE_MODEL_IN_DIM] = bucket;
        writer.writeRow(rowBuf);

        try {
          table.applyAction(seatIdx, act, amt);
          tracker.recordAction(seat.playerId, streetBefore, act, ctx);
        } catch {
          const fb = legal.canCheck ? "check" : "fold";
          table.applyAction(seatIdx, fb, 0);
          tracker.recordAction(seat.playerId, streetBefore, fb, ctx);
        }
        guard += 1;
      }
    }

    if (shardIdx === 0 && writer.totalRows % 50000 < 2000) {
      const dt = (performance.now() - t0) / 1000;
      console.log(
        `[range shard 0/${totalShards}] ${writer.totalRows}/${targetSamples} samples | ${dt.toFixed(1)}s`
      );
    }
  }
  writer.close();
  console.log(
    `[range shard ${shardIdx}/${totalShards}] done: ${writer.totalRows} rows -> ${outPath}`
  );
}

const PSRO_ROW_FLOATS = FEATURE_DIM + NEURAL_ACTION_COUNT * 3 + 2;

function runPsroCollectWorker(args: string[], shardIdx: number, totalShards: number): void {
  const gen = Number(getArg(args, "--gen", "1"));
  const totalHands = Number(getArg(args, "--hands", "40000"));
  const portfolioPath = getArg(args, "--portfolio", "");
  const oraclesPath = getArg(args, "--oracles", "");
  const preflopPath = getArg(args, "--preflop", "checkpoints/preflop_mccfr.json");
  const cfrPath = getArg(args, "--cfr", "checkpoints/cfr_policy.json");
  const seed = Number(getArg(args, "--seed", "50261")) + shardIdx * 7919;
  const outPath = getArg(args, "--out", "colab_data/psro_gen.bin");
  const psroTarget = getArg(args, "--psro-target", "6max") === "hu" ? "hu" : "6max";

  const targetHands =
    Math.floor(totalHands / totalShards) + (shardIdx < totalHands % totalShards ? 1 : 0);

  const currentPortfolio: NeuralPolicyPortfolio | null =
    portfolioPath && fs.existsSync(portfolioPath)
      ? loadPortfolioCached(path.resolve(portfolioPath))
      : null;

  const oraclePool: TwinNeuralEnsemble[] = [];
  if (oraclesPath && fs.existsSync(oraclesPath)) {
    const rawOracles = JSON.parse(fs.readFileSync(oraclesPath, "utf-8")) as TwinNeuralWeights[];
    for (const ow of rawOracles) {
      oraclePool.push(TwinNeuralEnsemble.fromWeights(ow));
    }
  }

  const pfTable = loadPreflopTableCached(path.resolve(preflopPath));
  const helperTrainer = new TwinNeuralFQITrainer(cfrPath, seed);
  const rng = new Rng(seed + 13);
  const writer = new BinaryRowWriter(outPath, PSRO_ROW_FLOATS);
  const rowBuf = new Float32Array(PSRO_ROW_FLOATS);

  const lineups: string[][] =
    psroTarget === "6max"
      ? [
          ["hero", "cfr", "cfr", "tag", "tag", "lag"],
          ["hero", "cfr", "tag", "lag", "polar_press", "aggro"],
          ["hero", "tag", "lag", "redline", "stealth", "trapper"],
          ["hero", "cfr", "tag", "station", "r1", "aggro"],
          ["hero", "cfr", "cfr", "polar_press", "fourbet_trap", "lag"],
          ["hero", currentPortfolio ? "self" : "cfr", "cfr", "tag", "lag", "trapper"],
          ["hero", currentPortfolio ? "self" : "cfr", "tag", "lag", "polar_press", "aggro"],
          ["hero", oraclePool.length > 0 ? "oracle" : "polar_press", "cfr", "tag", "lag", "aggro"],
          ["hero", "cfr", "tag", "lag", "r1", "stealth"],
          ["hero", "tag", "tag", "cfr", "cfr", "lag"],
          ["hero", "cfr", "tag", "lag"],
          ["hero", "tag", "polar_press", "aggro"],
          ["hero", "cfr", "tag", "redline"],
          ["hero", currentPortfolio ? "self" : "cfr", "tag", "lag"],
          ["hero", "cfr", "station", "r1"],
          ["hero", "cfr", "tag", "pushfold", "station", "fourbet_trap"],
          ["hero", oraclePool.length > 0 ? "oracle" : "redline", "cfr", "tag", "station", "fourbet_trap"],
          ["hero", "cfr"],
          ["hero", "tag"],
          ["hero", "polar_press"],
          ["hero", "fourbet_trap"],
          ["hero", "pushfold"],
          ["hero", "station"],
          ["hero", oraclePool.length > 0 ? "oracle" : "polar_press"],
          ...(gen >= 2 && currentPortfolio ? [["hero", "self"]] : [])
        ]
      : [
          ["hero", "cfr", "tag", "lag"],
          ["hero", "cfr", "tag", "lag"],
          ["hero", "cfr", "cfr", "tag", "tag", "lag"],
          ["hero", "cfr", "cfr", "tag", "tag", "lag"],
          ["hero", "tag", "tag", "cfr", "cfr", "lag"],
          ["hero", "self", "cfr", "tag", "lag", "trapper"],
          ["hero", "cfr", "tag", "redline"],
          ["hero", currentPortfolio ? "self" : "cfr"],
          ["hero", "tag"],
          ["hero", "lag"],
          ["hero", "cfr"],
          ["hero", "r1"],
          ["hero", "stealth"],
          ["hero", "station"],
          ["hero", "pushfold"],
          ["hero", "pushfold_tight"],
          ["hero", "postshove"],
          ["hero", "statpoison"],
          ["hero", "oversize6x"],
          ["hero", "oversize_tight"],
          ["hero", "polar_press"],
          ["hero", "fourbet_trap"],
          ["hero", "small4b_bait"],
          ["hero", "iso_limp10"],
          ["hero", currentPortfolio ? "self_iso_limp" : "iso_limp10"],
          ["hero", currentPortfolio ? "self_small4b_bait" : "small4b_bait"],
          ["hero", currentPortfolio ? "self_4b_bluff" : "fourbet_trap"],
          ["hero", currentPortfolio ? "self_4btrap" : "fourbet_trap"],
          ["hero", currentPortfolio ? "self_combo45" : "statpoison"],
          ["hero", currentPortfolio ? "self_steal6x" : "oversize6x"],
          ["hero", currentPortfolio ? "self_steal3x" : "polar_press"],
          ["hero", oraclePool.length > 0 ? "oracle" : "statpoison"]
        ];

  const bigBlind = 20;
  const smallBlind = 10;
  const startStack = 2000;
  const rollouts = 14;
  for (const lineup of lineups) {
    if (lineup.length < 2 || lineup.length > 6) {
      throw new Error(`Invalid PSRO lineup size ${lineup.length}: expected 2..6`);
    }
  }
  const multiLineups = lineups.filter((l) => l.length >= 3);
  const huLineups = lineups.filter((l) => l.length === 2);
  const multiHandsTotal =
    multiLineups.length > 0 && huLineups.length > 0 ? Math.round(targetHands * 0.65) : targetHands;
  const huHandsTotal =
    multiLineups.length > 0 && huLineups.length > 0 ? targetHands - multiHandsTotal : targetHands;
  const t0 = performance.now();

  for (let lIdx = 0; lIdx < lineups.length; lIdx++) {
    const lineup = lineups[lIdx];
    const groupHands = lineup.length >= 3 ? multiHandsTotal : huHandsTotal;
    const groupLen = lineup.length >= 3 ? multiLineups.length : huLineups.length;
    const lineupHands = Math.max(40, Math.floor(groupHands / Math.max(1, groupLen)));
    const table = new PokerTable({
      maxSeats: lineup.length,
      smallBlind,
      bigBlind,
      startingStack: startStack,
      rng
    });
    const tracker = new OpponentTracker();
    const useBalancedExplore = gen === 1 || lIdx % 3 === 0;
    const heroBehavior: BaseBot =
      useBalancedExplore || !currentPortfolio
        ? new CFRBot(cfrPath, rollouts, rng.nextInt(1, 1_000_000))
        : new NeuralBot(
            currentPortfolio,
            rollouts,
            rng.nextInt(1, 1_000_000),
            0.045,
            0.48,
            4,
            false,
            false,
            0.0,
            { disableHuPolicy: psroTarget === "6max" }
          );
    const heroCont: BaseBot =
      gen === 1 || !currentPortfolio
        ? new CFRBot(cfrPath, 12, rng.nextInt(1, 1_000_000))
        : new NeuralBot(
            currentPortfolio,
            12,
            rng.nextInt(1, 1_000_000),
            0.02,
            0.48,
            4,
            false,
            false,
            0.0,
            { disableHuPolicy: psroTarget === "6max" }
          );

    const bots: BaseBot[] = lineup.map((k, i) =>
      k === "hero"
        ? heroBehavior
        : helperTrainer.buildOppBot(
            k,
            rng.nextInt(1, 1_000_000) + i * 29,
            rollouts,
            currentPortfolio,
            oraclePool
          )
    );
    const fastOppBots: Array<BaseBot | null> = lineup.map((k, i) =>
      k === "hero"
        ? null
        : helperTrainer.buildOppBot(
            k,
            rng.nextInt(1, 1_000_000) + i * 53,
            12,
            currentPortfolio,
            oraclePool
          )
    );

    lineup.forEach((k, i) => {
      table.seatPlayer(`${k}_${lIdx}_${i}`, `${k}_${i}`, {
        stack: startStack,
        isBot: true,
        botType: k
      });
    });

    for (let h = 0; h < lineupHands; h++) {
      for (const s of table.seats) {
        if (s && (s.stack < bigBlind * 25 || s.stack > startStack * 2.4)) {
          s.stack = startStack;
        }
      }
      table.startHand();
      tracker.onHandStart(table);

      let guard = 0;
      while (table.street !== Street.SHOWDOWN && table.street !== Street.WAITING && guard < 75) {
        const seatIdx = table.actionSeat;
        if (seatIdx < 0) break;
        const seat = table.seats[seatIdx];
        if (!seat) break;
        const streetBefore = table.street;
        const ctx = tracker.captureContext(table, seatIdx);

        if (seatIdx === 0) {
          const sampleProb = table.street === Street.PREFLOP ? 0.7 : 0.95;
          if (rng.next() < sampleProb) {
            const legal = table.getLegalActions(0);
            const legalIndices = legalNeuralActions(legal, table, 0);
            const x = extractNeuralFeatures(table, 0, rollouts, rng, tracker);
            const potScale = Math.max(bigBlind * 3, table.pot + legal.callAmount);

            rowBuf.fill(0);
            for (let f = 0; f < FEATURE_DIM; f++) rowBuf[f] = x[f];

            const maskOff = FEATURE_DIM;
            const targOff = FEATURE_DIM + NEURAL_ACTION_COUNT;
            for (const a of legalIndices) {
              rowBuf[maskOff + a] = 1.0;
              if (a === 0) {
                rowBuf[targOff + a] = 0.0;
              } else {
                const deltaChips = helperTrainer.rolloutFromBranch(
                  table,
                  0,
                  a,
                  heroCont,
                  fastOppBots,
                  tracker
                );
                rowBuf[targOff + a] = deltaChips / potScale;
              }
            }

            const isAdv = lineup.includes("redline") || lineup.includes("oracle");
            const baseW = table.street === Street.PREFLOP ? 1.05 : 1.25;
            rowBuf[FEATURE_DIM + NEURAL_ACTION_COUNT * 2] = isAdv ? baseW * 0.78 : baseW;

            if (table.street === Street.PREFLOP && pfTable) {
              const pf = pfTable.lookupNeuralProbs(table, 0);
              if (pf) {
                rowBuf[FEATURE_DIM + NEURAL_ACTION_COUNT * 2 + 1] = 1.0;
                const pfOff = FEATURE_DIM + NEURAL_ACTION_COUNT * 2 + 2;
                for (let a = 0; a < NEURAL_ACTION_COUNT; a++) {
                  rowBuf[pfOff + a] = pf.probs6[a];
                }
              }
            }
            writer.writeRow(rowBuf);
          }
        }

        let act: string;
        let amt: number;
        if (seatIdx === 0 && rng.next() < 0.08) {
          const legal = table.getLegalActions(0);
          const legIdx = legalNeuralActions(legal, table, 0);
          const pick = legIdx[rng.nextInt(0, legIdx.length - 1)];
          [act, amt] = neuralActionToConcrete(pick, table, legal);
        } else {
          [act, amt] = bots[seatIdx].act(table, seatIdx, tracker);
        }

        try {
          table.applyAction(seatIdx, act, amt);
          tracker.recordAction(seat.playerId, streetBefore, act, ctx);
        } catch {
          const legal = table.getLegalActions(seatIdx);
          const fb = legal.canCheck ? "check" : "fold";
          table.applyAction(seatIdx, fb, 0);
          tracker.recordAction(seat.playerId, streetBefore, fb, ctx);
        }
        guard += 1;
      }
    }

    if (shardIdx === 0 && (lIdx + 1) % 8 === 0) {
      const dt = (performance.now() - t0) / 1000;
      console.log(
        `[psro-collect gen=${gen} shard 0/${totalShards}] lineup ${lIdx + 1}/${lineups.length} | rows=${writer.totalRows} | ${dt.toFixed(1)}s`
      );
    }
  }

  writer.close();
  console.log(
    `[psro-collect gen=${gen} shard ${shardIdx}/${totalShards}] done: ${writer.totalRows} rows -> ${outPath}`
  );
}

function mergeBinaryShards(shardPaths: string[], outPath: string): number {
  const dir = path.dirname(outPath);
  if (dir && dir !== ".") fs.mkdirSync(dir, { recursive: true });
  const outFd = fs.openSync(outPath, "w");
  let totalBytes = 0;
  const bufSize = 4 * 1024 * 1024;
  const copyBuf = Buffer.allocUnsafe(bufSize);

  for (const sp of shardPaths) {
    const inFd = fs.openSync(sp, "r");
    let offset = 0;
    while (true) {
      const n = fs.readSync(inFd, copyBuf, 0, bufSize, offset);
      if (n <= 0) break;
      fs.writeSync(outFd, copyBuf, 0, n);
      totalBytes += n;
      offset += n;
    }
    fs.closeSync(inFd);
    fs.unlinkSync(sp);
  }
  fs.closeSync(outFd);
  return totalBytes;
}

async function runParallelWorkers(task: string, args: string[]): Promise<void> {
  const workers = Math.max(1, Number(getArg(args, "--workers", String(os.cpus().length))));
  const outPath = getArg(args, "--out", `colab_data/${task}_data.bin`);

  if (workers === 1) {
    if (task === "river") runRiverWorker(args, 0, 1);
    else if (task === "turn") runTurnWorker(args, 0, 1);
    else if (task === "range") runRangeWorker(args, 0, 1);
    else if (task === "psro-collect") runPsroCollectWorker(args, 0, 1);
    return;
  }

  const scriptPath = fileURLToPath(import.meta.url);
  const shardPaths: string[] = [];
  const filteredArgs: string[] = [];
  for (let i = 0; i < args.length; i++) {
    if (args[i] === "--out" || args[i] === "--workers") {
      i += 1;
      continue;
    }
    filteredArgs.push(args[i]);
  }

  const jobs = Array.from({ length: workers }, (_, idx) => {
    const shardPath = `${outPath}.shard${idx}`;
    shardPaths.push(shardPath);
    const childArgs = [
      ...process.execArgv,
      scriptPath,
      ...filteredArgs,
      "--workers",
      "1",
      "--out",
      shardPath,
      "--worker-shard",
      `${idx}/${workers}`
    ];
    return new Promise<void>((resolve, reject) => {
      const child = spawn(process.execPath, childArgs, { stdio: "inherit" });
      child.on("exit", (code) => {
        if (code === 0) resolve();
        else reject(new Error(`Worker shard ${idx}/${workers} exited with code ${code}`));
      });
      child.on("error", reject);
    });
  });

  await Promise.all(jobs);
  const totalBytes = mergeBinaryShards(shardPaths, outPath);
  const floatsPerRow =
    task === "range"
      ? RANGE_MODEL_IN_DIM + 1
      : task === "psro-collect"
        ? PSRO_ROW_FLOATS
        : RIVER_VAL_IN_DIM + 2;
  const totalRows = Math.floor(totalBytes / (floatsPerRow * 4));
  fs.writeFileSync(
    `${outPath}.meta.json`,
    JSON.stringify({ task, totalRows, floatsPerRow, totalBytes }, null, 2)
  );
  console.log(`Merged ${workers} shards -> ${outPath} (${totalRows} rows, ${(totalBytes / 1048576).toFixed(1)} MB)`);
}

function runPreflopTask(args: string[]): void {
  const iters = Number(getArg(args, "--iters", "5000"));
  const rollouts = Number(getArg(args, "--rollouts", "400"));
  const seed = Number(getArg(args, "--seed", "202604"));
  const outPath = getArg(args, "--out", "checkpoints/preflop_mccfr.json");
  const t0 = performance.now();
  const data = trainPreflopMccfrTable(iters, rollouts, seed);
  const dir = path.dirname(outPath);
  if (dir && dir !== ".") fs.mkdirSync(dir, { recursive: true });
  fs.writeFileSync(outPath, JSON.stringify(data));
  const dt = ((performance.now() - t0) / 1000).toFixed(1);
  console.log(`Saved PreflopTable (${data.meta?.spotCount ?? 0} spots, ${iters} iters) to ${outPath} in ${dt}s`);
}

function runPsroOracleTask(args: string[]): void {
  const portfolioPath = getArg(args, "--portfolio", "");
  const hands = Number(getArg(args, "--hands", "3000"));
  const seed = Number(getArg(args, "--seed", "9100"));
  const cfrPath = getArg(args, "--cfr", "checkpoints/cfr_policy.json");
  const outPath = getArg(args, "--out", "colab_data/oracle.json");
  const psroTarget = getArg(args, "--psro-target", "6max") === "hu" ? "hu" : "6max";
  const tableSize = psroTarget === "6max" ? 6 : 2;
  const portfolio = loadPortfolioCached(path.resolve(portfolioPath));
  if (!portfolio) throw new Error(`Cannot load portfolio from ${portfolioPath}`);
  const trainer = new TwinNeuralFQITrainer(cfrPath, seed);
  const oracle = trainer.trainBestResponseOracle(portfolio, hands, 14, seed, 2, tableSize);
  const dir = path.dirname(outPath);
  if (dir && dir !== ".") fs.mkdirSync(dir, { recursive: true });
  fs.writeFileSync(outPath, JSON.stringify(oracle.toWeights()));
  console.log(`Saved PSRO best-response oracle -> ${outPath}`);
}

function runPsroEvalTask(args: string[]): void {
  const candidatesPath = getArg(args, "--candidates", "");
  const oraclesPath = getArg(args, "--oracles", "");
  const hands = Number(getArg(args, "--hands", "1600"));
  const seed = Number(getArg(args, "--seed", "51515"));
  const totalStates = Number(getArg(args, "--states", "0"));
  const cfrPath = getArg(args, "--cfr", "checkpoints/cfr_policy.json");
  const outPath = getArg(args, "--out", "checkpoints/neural_policy.json");
  const psroTarget = getArg(args, "--psro-target", "6max") === "hu" ? "hu" : "6max";

  const candWeights = JSON.parse(fs.readFileSync(candidatesPath, "utf-8")) as TwinNeuralWeights[];
  const candidates = candWeights.map((w) => TwinNeuralEnsemble.fromWeights(w));
  const oracles: TwinNeuralEnsemble[] =
    oraclesPath && fs.existsSync(oraclesPath)
      ? (JSON.parse(fs.readFileSync(oraclesPath, "utf-8")) as TwinNeuralWeights[]).map((w) =>
          TwinNeuralEnsemble.fromWeights(w)
        )
      : [];

  const trainer = new TwinNeuralFQITrainer(cfrPath, seed);
  const solved = trainer.buildMinimaxPortfolio(candidates, oracles, hands, seed, psroTarget);
  const dir = path.dirname(outPath);
  if (dir && dir !== ".") fs.mkdirSync(dir, { recursive: true });
  const payload = solved.portfolio.toWeights({
    algorithm: "Colab-PSRO-Minimax-TwinQ-PyTorch",
    generations: candidates.length,
    trainingStates: totalStates,
    valBbPer100: Math.round(solved.avgValue * 100) / 100,
    worstOppBbPer100: Math.round(solved.worstValue * 100) / 100,
    portfolioSize: solved.portfolio.policies.length
  });
  fs.writeFileSync(outPath, JSON.stringify(payload));
  console.log(
    `Saved Minimax Portfolio (K=${solved.portfolio.policies.length}) -> ${outPath} | avg=${solved.avgValue.toFixed(2)} | worst=${solved.worstValue.toFixed(2)} bb/100 | w=[${solved.portfolio.metaWeights.map((w) => w.toFixed(3)).join(", ")}]`
  );
}

async function main(): Promise<void> {
  const args = process.argv.slice(2);
  const task = getArg(args, "--task", "");
  const shardArg = getArg(args, "--worker-shard", "");

  if (shardArg) {
    const [idxStr, totalStr] = shardArg.split("/");
    const shardIdx = Number(idxStr);
    const totalShards = Number(totalStr);
    if (task === "river") runRiverWorker(args, shardIdx, totalShards);
    else if (task === "turn") runTurnWorker(args, shardIdx, totalShards);
    else if (task === "range") runRangeWorker(args, shardIdx, totalShards);
    else if (task === "psro-collect") runPsroCollectWorker(args, shardIdx, totalShards);
    else throw new Error(`Unknown worker task: ${task}`);
    return;
  }

  if (task === "preflop") {
    runPreflopTask(args);
  } else if (task === "river" || task === "turn" || task === "range" || task === "psro-collect") {
    await runParallelWorkers(task, args);
    const outPath = getArg(args, "--out", `colab_data/${task}_data.bin`);
    if (!fs.existsSync(`${outPath}.meta.json`) && fs.existsSync(outPath)) {
      const size = fs.statSync(outPath).size;
      const floatsPerRow =
        task === "range"
          ? RANGE_MODEL_IN_DIM + 1
          : task === "psro-collect"
            ? PSRO_ROW_FLOATS
            : RIVER_VAL_IN_DIM + 2;
      fs.writeFileSync(
        `${outPath}.meta.json`,
        JSON.stringify(
          { task, totalRows: Math.floor(size / (floatsPerRow * 4)), floatsPerRow, totalBytes: size },
          null,
          2
        )
      );
    }
  } else if (task === "psro-oracle") {
    runPsroOracleTask(args);
  } else if (task === "psro-eval") {
    runPsroEvalTask(args);
  } else {
    console.error(
      "Usage: tsx server/bot/colabDataGen.ts --task <preflop|river|turn|range|psro-collect|psro-oracle|psro-eval> [options]"
    );
    process.exit(1);
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
