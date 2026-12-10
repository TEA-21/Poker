import test from "node:test";
import assert from "node:assert/strict";
import { cardFromStr, describeHand, evaluateHand } from "./cards";
import { PokerTable, Street } from "./game";
import { mixSeed, pairedDiffStats, Rng } from "./rng";
import { CFRBot } from "../bot/cfrBot";
import { LAGBot, RandomBot, TAGBot } from "../bot/heuristicBot";
import {
  analyzeDrawAndTexture,
  estimateEquity,
  estimateRangeContext,
  evaluateHeroHandState,
  legalAbstractIndices
} from "../bot/abstraction";
import {
  FEATURE_DIM,
  NEURAL_ACTION_COUNT,
  NeuralBot,
  NeuralPolicyPortfolio,
  NeuralQNetwork,
  TwinNeuralEnsemble,
  extractNeuralFeatures
} from "../bot/neuralBot";
import { solveMinimaxPortfolio } from "../bot/neuralTrainer";
import { OpponentTracker } from "../bot/opponentModel";
import {
  fillRangeFeatures,
  loadRangeModelCached,
  RANGE_MODEL_IN_DIM,
  RANGE_MODEL_OUT_DIM
} from "../bot/rangeModel";
import { extractRiverBoardTexture, loadRiverValueNetCached } from "../bot/riverValueNet";
import { loadTurnValueNetCached } from "../bot/turnValueNet";
import { loadNativeDcfrAddon } from "../bot/nativeKernel";
import { canonicalHandIndex, loadPreflopTableCached } from "../bot/preflopTable";
import { buildPublicBeliefRanges, solveHeadsUpSubgame } from "../bot/subgameSolver";
import { DCFRTrainer } from "../bot/trainer";
import { evaluateCurrentPlayerHand, POKER_HAND_RANKINGS } from "../../src/utils/handRankings";

function parseCards(codes: string[]): number[] {
  return codes.map(cardFromStr);
}

test("hand rankings order across all 9 categories", () => {
  const hands = [
    parseCards(["2c", "5d", "7h", "9s", "Jc", "Kd", "3h"]),
    parseCards(["Ah", "Ad", "3c", "7s", "9d", "2c", "5h"]),
    parseCards(["Kh", "Kd", "9c", "9s", "2d", "4c", "6h"]),
    parseCards(["Qh", "Qd", "Qc", "4s", "8d", "2c", "6h"]),
    parseCards(["Ah", "2d", "3c", "4s", "5d", "Kc", "9h"]),
    parseCards(["2h", "5h", "8h", "Jh", "Kh", "3c", "9d"]),
    parseCards(["Jh", "Jd", "Jc", "8s", "8d", "2c", "Ah"]),
    parseCards(["Th", "Td", "Tc", "Ts", "2d", "Ac", "9h"]),
    parseCards(["9s", "Ts", "Js", "Qs", "Ks", "2c", "3d"])
  ];
  const scores = hands.map((h) => evaluateHand(h));
  for (let i = 0; i < scores.length - 1; i++) {
    assert.ok(scores[i] < scores[i + 1], `Ranking failed between ${i} and ${i + 1}`);
  }
});

test("wheel straight, royal flush, two-pair ranks, and two-trips full house", () => {
  const [score, name] = describeHand(parseCards(["As", "2d", "3c", "4h", "5s", "Kd", "9c"]));
  assert.equal(name, "Straight, 5-High");
  assert.ok(score > evaluateHand(parseCards(["Ac", "Ad", "Ah", "Ks", "Qd", "2c", "3h"])));

  const [fhScore, fhName] = describeHand(parseCards(["Ks", "Kd", "Kc", "Qs", "Qd", "Qc", "2h"]));
  assert.equal(fhName, "Full House, Kings full of Queens");
  const lowerFh = evaluateHand(parseCards(["Ks", "Kd", "Kc", "Js", "Jd", "2c", "3h"]));
  assert.ok(fhScore > lowerFh);

  const [, royalName] = describeHand(parseCards(["Ts", "Js", "Qs", "Ks", "As", "2c", "3d"]));
  assert.equal(royalName, "Royal Flush");

  const [, twoPairName] = describeHand(parseCards(["Ad", "Qc", "Js", "Jh", "As", "9c", "7s"]));
  assert.equal(twoPairName, "Two Pair, Aces & Jacks");
});

test("heads-up dealer is small blind and acts first preflop, second postflop", () => {
  const table = new PokerTable({
    maxSeats: 6,
    smallBlind: 10,
    bigBlind: 20,
    startingStack: 2000,
    rng: new Rng(19)
  });
  table.seatPlayer("p1", "Alice");
  table.seatPlayer("p2", "Bob");
  assert.equal(table.startHand(), true);

  assert.equal(table.dealerSeat, table.sbSeat);
  assert.notEqual(table.sbSeat, table.bbSeat);
  assert.equal(table.actionSeat, table.sbSeat);

  table.applyAction(table.sbSeat, "call");
  assert.equal(table.actionSeat, table.bbSeat);
  table.applyAction(table.bbSeat, "check");

  assert.equal(table.street, Street.FLOP);
  assert.equal(table.actionSeat, table.bbSeat);
});

test("short all-in does not reopen raising for players who already acted", () => {
  const table = new PokerTable({
    maxSeats: 3,
    smallBlind: 10,
    bigBlind: 20,
    startingStack: 1000,
    rng: new Rng(23)
  });
  table.seatPlayer("a", "A", { stack: 1000 });
  table.seatPlayer("b", "B", { stack: 1000 });
  table.seatPlayer("c", "C", { stack: 55 });
  table.startHand();

  const utg = table.actionSeat;
  table.applyAction(utg, "raise", 40);
  const next = table.actionSeat;
  const nextSeat = table.seats[next]!;
  if (nextSeat.stack + nextSeat.betThisStreet === 55) {
    table.applyAction(next, "raise", 55);
  } else {
    table.applyAction(next, "call");
    table.applyAction(table.actionSeat, "raise", 55);
  }

  const legalAfterShortAllIn = table.getLegalActions(utg);
  assert.equal(table.actionSeat, utg);
  assert.equal(legalAfterShortAllIn.callAmount, 15);
  assert.equal(legalAfterShortAllIn.canRaise, false);
});

test("side pots and chip conservation across all-in showdown", () => {
  const table = new PokerTable({
    maxSeats: 3,
    smallBlind: 10,
    bigBlind: 20,
    startingStack: 1000,
    rng: new Rng(7)
  });
  table.seatPlayer("a", "A", { stack: 100 });
  table.seatPlayer("b", "B", { stack: 500 });
  table.seatPlayer("c", "C", { stack: 1000 });
  const initialTotal = table.seats.reduce((sum, s) => sum + (s?.stack ?? 0), 0);

  table.startHand();
  while (table.street !== Street.SHOWDOWN) {
    const idx = table.actionSeat;
    const legal = table.getLegalActions(idx);
    if (legal.canRaise) {
      table.applyAction(idx, "raise", legal.maxRaiseTo);
    } else if (legal.canCheck) {
      table.applyAction(idx, "check");
    } else {
      table.applyAction(idx, "call");
    }
  }

  const finalTotal = table.seats.reduce((sum, s) => sum + (s?.stack ?? 0), 0);
  assert.equal(finalTotal, initialTotal);
});

test("removing a non-acting player mid-hand preserves dead pot chips and active turn", () => {
  const table = new PokerTable({
    maxSeats: 3,
    smallBlind: 10,
    bigBlind: 20,
    startingStack: 1000,
    rng: new Rng(31)
  });
  table.seatPlayer("p0", "P0", { stack: 1000 });
  table.seatPlayer("p1", "P1", { stack: 1000 });
  table.seatPlayer("p2", "P2", { stack: 1000 });
  table.startHand();

  const actingBefore = table.actionSeat;
  const bbPlayerId = table.seats[table.bbSeat]!.playerId;
  const bbContributed = table.seats[table.bbSeat]!.totalContributed;
  assert.notEqual(actingBefore, table.bbSeat);

  table.removePlayer(bbPlayerId);
  assert.equal(table.actionSeat, actingBefore);

  table.applyAction(table.actionSeat, "call");
  table.applyAction(table.actionSeat, "call");
  while (table.street !== Street.SHOWDOWN && table.actionSeat !== -1) {
    table.applyAction(table.actionSeat, "check");
  }

  const remainingTotal = table.seats.reduce((sum, s) => sum + (s?.stack ?? 0), 0);
  assert.equal(remainingTotal, 2000 + bbContributed);
});

test("mid-game join waits for next hand and mid-hand rebuy sets waiting flag", () => {
  const table = new PokerTable({
    maxSeats: 6,
    smallBlind: 10,
    bigBlind: 20,
    startingStack: 2000,
    rng: new Rng(11)
  });
  table.seatPlayer("p1", "Alice", { balanced: true });
  table.seatPlayer("p2", "Bob", { balanced: true });
  assert.equal(table.seats[0]?.playerId, "p1");
  assert.equal(table.seats[3]?.playerId, "p2");
  assert.equal(table.startHand(), true);

  const seatC = table.seatPlayer("p3", "Charlie", { balanced: true });
  assert.equal(seatC, 1);
  assert.equal(table.seats[seatC]?.waitingForNextHand, true);
  assert.equal(table.seats[seatC]?.inHand, false);

  table.seats[seatC]!.stack = 0;
  assert.equal(table.rebuyPlayer("p3"), 2000);
  assert.equal(table.seats[seatC]?.waitingForNextHand, true);

  table.applyAction(table.actionSeat, "fold");
  assert.equal(table.street, Street.SHOWDOWN);

  table.seats[0]!.stack = 0;
  const newStack = table.rebuyPlayer("p1");
  assert.equal(newStack, 2000);
  assert.equal(table.seats[0]?.waitingForNextHand, false);

  assert.equal(table.startHand(), true);
  assert.equal(table.seats[seatC]?.inHand, true);
});

test("table clone isolates tree simulation mutations from live state", () => {
  const table = new PokerTable({
    maxSeats: 4,
    smallBlind: 10,
    bigBlind: 20,
    startingStack: 2000,
    rng: new Rng(42)
  });
  for (let i = 0; i < 4; i++) table.seatPlayer(`p${i}`, `P${i}`);
  table.startHand();
  const origPot = table.pot;
  const origAction = table.actionSeat;
  const cloned = table.clone(new Rng(99));
  cloned.applyAction(cloned.actionSeat, "raise", 80);
  assert.equal(table.pot, origPot);
  assert.equal(table.actionSeat, origAction);
  assert.notEqual(cloned.pot, origPot);
});

test("draw analyzer detects flush draw, OESD, gutshot, and board texture", () => {
  const fd = analyzeDrawAndTexture(parseCards(["Ah", "9h"]), parseCards(["2h", "7h", "Kd"]));
  assert.equal(fd.hasFlushDraw, true);
  assert.equal(fd.drawFlag, 1);

  const oesd = analyzeDrawAndTexture(parseCards(["9c", "8d"]), parseCards(["7s", "6h", "2c"]));
  assert.equal(oesd.hasOesd, true);
  assert.equal(oesd.drawFlag, 1);

  const gs = analyzeDrawAndTexture(parseCards(["9c", "7d"]), parseCards(["6s", "5h", "Kc"]));
  assert.equal(gs.hasOesd, false);
  assert.equal(gs.hasGutshot, true);
  assert.equal(gs.drawFlag, 0);

  const pairedMono = analyzeDrawAndTexture(
    parseCards(["As", "Kd"]),
    parseCards(["Qh", "Qh", "3h"])
  );
  assert.equal(pairedMono.boardPaired, true);
  assert.equal(pairedMono.boardMonotone, true);
});

test("deep-stack abstraction blocks 100 BB preflop all-in while allowing short-stack shoves", () => {
  const deep = new PokerTable({
    maxSeats: 6,
    smallBlind: 10,
    bigBlind: 20,
    startingStack: 2000,
    rng: new Rng(17)
  });
  for (let i = 0; i < 6; i++) deep.seatPlayer(`p${i}`, `P${i}`, { stack: 2000 });
  deep.startHand();
  const deepLegal = deep.getLegalActions(deep.actionSeat);
  const deepIndices = legalAbstractIndices(deepLegal, deep, deep.actionSeat);
  assert.equal(deepIndices.includes(4), false);

  const short = new PokerTable({
    maxSeats: 6,
    smallBlind: 10,
    bigBlind: 20,
    startingStack: 100,
    rng: new Rng(17)
  });
  for (let i = 0; i < 6; i++) short.seatPlayer(`s${i}`, `S${i}`, { stack: 100 });
  short.startHand();
  const shortLegal = short.getLegalActions(short.actionSeat);
  const shortIndices = legalAbstractIndices(shortLegal, short, short.actionSeat);
  assert.equal(shortIndices.includes(4), true);
});

test("DCFR trainer smoke test and opponent tracker stats", () => {
  const trainer = new DCFRTrainer({
    numPlayers: 4,
    equityRollouts: 4,
    burnIn: 10,
    seed: 123
  });
  trainer.train(40, 0);
  const policy = trainer.exportAveragePolicy();
  assert.ok(Object.keys(policy).length > 10);

  const tracker = new OpponentTracker();
  const table = new PokerTable({
    maxSeats: 4,
    smallBlind: 10,
    bigBlind: 20,
    startingStack: 2000,
    rng: new Rng(9)
  });
  for (let i = 0; i < 4; i++) table.seatPlayer(`p${i}`, `P${i}`);
  for (let h = 0; h < 4; h++) {
    table.startHand();
    tracker.onHandStart(table);
    for (let i = 1; i < 4; i++) {
      tracker.recordAction(`p${i}`, Street.PREFLOP, "raise");
    }
    while (table.street !== Street.SHOWDOWN && table.actionSeat !== -1) {
      table.applyAction(table.actionSeat, "fold");
    }
  }
  table.startHand();
  tracker.onHandStart(table);
  const tendencies = tracker.getActiveOpponentTendencies(table, 0);
  assert.ok(tendencies.sampleConfidence > 0.5);
  assert.ok(tendencies.avgVpip >= 0.7);
  assert.ok(tendencies.avgPfr >= 0.7);
});

test("6-max bot arena completes 40 hands with exact chip conservation", () => {
  const table = new PokerTable({
    maxSeats: 6,
    smallBlind: 10,
    bigBlind: 20,
    startingStack: 2000,
    rng: new Rng(5)
  });
  const tracker = new OpponentTracker();
  const bots = [
    new CFRBot("checkpoints/cfr_policy.json", 12, 1),
    new TAGBot(12, 2),
    new LAGBot(12, 3),
    new RandomBot(4),
    new TAGBot(12, 5),
    new CFRBot("checkpoints/cfr_policy.json", 12, 6)
  ];
  for (let i = 0; i < 6; i++) {
    table.seatPlayer(`b${i}`, `Bot${i}`, { stack: 2000, isBot: true });
  }

  let totalNet = 0;
  for (let h = 0; h < 40; h++) {
    for (const s of table.seats) {
      if (s) s.stack = 2000;
    }
    assert.equal(table.startHand(), true);
    tracker.onHandStart(table);
    let guard = 0;
    while (table.street !== Street.SHOWDOWN && table.actionSeat !== -1) {
      const idx = table.actionSeat;
      const streetBefore = table.street;
      const pid = table.seats[idx]!.playerId;
      const [act, amt] = bots[idx].act(table, idx, tracker);
      tracker.recordAction(pid, streetBefore, act);
      table.applyAction(idx, act, amt);
      guard += 1;
      assert.ok(guard < 120, "Hand exceeded action guard");
    }
    const sumStacks = table.seats.reduce((acc, s) => acc + (s?.stack ?? 0), 0);
    assert.equal(sumStacks, 12000);
    for (const s of table.seats) {
      if (s) totalNet += s.stack - 2000;
    }
  }
  assert.equal(totalNet, 0);
});

test("range-conditioned equity drops vs tighter range and detects board-pair-only", () => {
  const board = parseCards(["Js", "2c", "Ad", "2d"]);
  const aceHigh = parseCards(["Kd", "9c"]);
  const hs = evaluateHeroHandState(aceHigh, board);
  assert.equal(hs.rawCategory, 1);
  assert.equal(hs.isBoardPairOnly, true);
  assert.equal(hs.effectiveCategory, 0);

  const heroAq = parseCards(["Ac", "5h"]);
  const eqWide = estimateEquity(heroAq, board, 1, 200, new Rng(101), 1.0, 0);
  const eqNarrow = estimateEquity(heroAq, board, 1, 200, new Rng(101), 0.16, 2);
  assert.ok(eqNarrow < eqWide - 0.12, `Expected narrow eq (${eqNarrow}) < wide eq (${eqWide})`);
});

test("opponent tracker records per-player steal, 3-bet, fold-to-3-bet, and aggressor profile", () => {
  const tracker = new OpponentTracker();
  const table = new PokerTable({
    maxSeats: 4,
    smallBlind: 10,
    bigBlind: 20,
    startingStack: 2000,
    rng: new Rng(55)
  });
  for (let i = 0; i < 4; i++) table.seatPlayer(`p${i}`, `P${i}`);

  for (let h = 0; h < 6; h++) {
    table.startHand();
    tracker.onHandStart(table);
    const opener = table.actionSeat;
    const openerId = table.seats[opener]!.playerId;
    const ctx1 = tracker.captureContext(table, opener);
    table.applyAction(opener, "raise", 50);
    tracker.recordAction(openerId, Street.PREFLOP, "raise", ctx1);

    const threeBettor = table.actionSeat;
    const threeBettorId = table.seats[threeBettor]!.playerId;
    const ctx2 = tracker.captureContext(table, threeBettor);
    table.applyAction(threeBettor, "raise", 150);
    tracker.recordAction(threeBettorId, Street.PREFLOP, "raise", ctx2);

    while (table.street !== Street.SHOWDOWN && table.actionSeat !== -1) {
      const idx = table.actionSeat;
      const pid = table.seats[idx]!.playerId;
      const st = table.street;
      const c = tracker.captureContext(table, idx);
      table.applyAction(idx, "fold");
      tracker.recordAction(pid, st, "fold", c);
    }
  }

  let found3Bettor = false;
  let foundFolder = false;
  for (let i = 0; i < 4; i++) {
    const prof = tracker.getOpponentProfile(`p${i}`);
    if (prof.threeBetPct > 0.2) found3Bettor = true;
    if (prof.foldTo3BetPct > 0.55) foundFolder = true;
  }
  assert.equal(found3Bettor, true);
  assert.equal(foundFolder, true);
});

test("TAGBot defends BB vs 2.5x steal and LAGBot defends IP vs 3-bet", () => {
  const table = new PokerTable({
    maxSeats: 4,
    smallBlind: 10,
    bigBlind: 20,
    startingStack: 2000,
    rng: new Rng(77)
  });
  for (let i = 0; i < 4; i++) table.seatPlayer(`p${i}`, `P${i}`);
  table.startHand();

  while (table.actionSeat !== table.dealerSeat) {
    table.applyAction(table.actionSeat, "fold");
  }
  table.applyAction(table.dealerSeat, "raise", 50);
  table.applyAction(table.sbSeat, "fold");

  assert.equal(table.actionSeat, table.bbSeat);
  table.seats[table.bbSeat]!.holeCards = parseCards(["8s", "7s"]);
  const tag = new TAGBot(20, 1);
  const [bbAct] = tag.act(table, table.bbSeat);
  assert.notEqual(bbAct, "fold");

  const table2 = new PokerTable({
    maxSeats: 4,
    smallBlind: 10,
    bigBlind: 20,
    startingStack: 2000,
    rng: new Rng(88)
  });
  for (let i = 0; i < 4; i++) table2.seatPlayer(`p${i}`, `P${i}`);
  table2.startHand();
  while (table2.actionSeat !== table2.dealerSeat) {
    table2.applyAction(table2.actionSeat, "fold");
  }
  table2.seats[table2.dealerSeat]!.holeCards = parseCards(["Ah", "Jh"]);
  table2.applyAction(table2.dealerSeat, "raise", 50);
  table2.applyAction(table2.sbSeat, "raise", 150);
  table2.applyAction(table2.bbSeat, "fold");

  assert.equal(table2.actionSeat, table2.dealerSeat);
  const lag = new LAGBot(20, 2);
  const [lagAct] = lag.act(table2, table2.dealerSeat);
  assert.notEqual(lagAct, "fold");
});

test("NeuralBot loads Twin-Q checkpoint, extracts finite features, and plays 40 hands with chip conservation", () => {
  const table = new PokerTable({
    maxSeats: 4,
    smallBlind: 10,
    bigBlind: 20,
    startingStack: 2000,
    rng: new Rng(314)
  });
  const tracker = new OpponentTracker();
  const neural = new NeuralBot("checkpoints/neural_policy.json", 16, 11);
  const bots = [
    neural,
    new CFRBot("checkpoints/cfr_policy.json", 16, 12),
    new TAGBot(16, 13),
    new LAGBot(16, 14)
  ];
  for (let i = 0; i < 4; i++) {
    table.seatPlayer(`n${i}`, `N${i}`, { stack: 2000, isBot: true });
  }

  let checkedFeatures = false;
  let deepShoves = 0;
  for (let h = 0; h < 40; h++) {
    for (const s of table.seats) {
      if (s) s.stack = 2000;
    }
    assert.equal(table.startHand(), true);
    tracker.onHandStart(table);

    let guard = 0;
    while (table.street !== Street.SHOWDOWN && table.actionSeat !== -1) {
      const idx = table.actionSeat;
      if (idx === 0 && !checkedFeatures) {
        const feats = extractNeuralFeatures(table, 0, 12, new Rng(7), tracker);
        assert.equal(feats.length, FEATURE_DIM);
        for (let f = 0; f < feats.length; f++) {
          assert.ok(Number.isFinite(feats[f]), `Feature ${f} not finite`);
        }
        const q = neural.getEnsemble().predictConservativeQ(feats);
        assert.equal(q.length, NEURAL_ACTION_COUNT);
        assert.equal(q[0], 0);
        checkedFeatures = true;
      }
      const stBefore = table.street;
      const seat = table.seats[idx]!;
      const ctx = tracker.captureContext(table, idx);
      const [act, amt] = bots[idx].act(table, idx, tracker);
      if (
        idx === 0 &&
        stBefore === Street.PREFLOP &&
        act === "raise" &&
        amt >= seat.betThisStreet + seat.stack &&
        table.raisesThisStreet < 2
      ) {
        deepShoves += 1;
      }
      table.applyAction(idx, act, amt);
      tracker.recordAction(seat.playerId, stBefore, act, ctx);
      guard += 1;
      assert.ok(guard < 120);
    }
    const total = table.seats.reduce((acc, s) => acc + (s?.stack ?? 0), 0);
    assert.equal(total, 8000);
  }
  assert.equal(checkedFeatures, true);
  assert.equal(deepShoves, 0);
});

test("opponent tracker detects 4-bet and postflop-raise maniacs and widens range context", () => {
  const tracker = new OpponentTracker();
  const table = new PokerTable({
    maxSeats: 2,
    smallBlind: 10,
    bigBlind: 20,
    startingStack: 2000,
    rng: new Rng(88)
  });
  table.seatPlayer("hero", "Hero");
  table.seatPlayer("maniac", "Maniac");

  for (let h = 0; h < 12; h++) {
    for (const s of table.seats) if (s) s.stack = 2000;
    table.startHand();
    tracker.onHandStart(table);
    tracker.recordAction("maniac", Street.PREFLOP, "raise", {
      raisesBefore: 0,
      currentBetBefore: 20,
      isStealSeat: true,
      isPfa: false
    });
    tracker.recordAction("maniac", Street.PREFLOP, "raise", {
      raisesBefore: 1,
      currentBetBefore: 60,
      isStealSeat: false,
      isPfa: false
    });
    tracker.recordAction("maniac", Street.PREFLOP, "raise", {
      raisesBefore: 2,
      currentBetBefore: 180,
      isStealSeat: false,
      isPfa: true
    });
    tracker.recordAction("maniac", Street.FLOP, "raise", {
      raisesBefore: 1,
      currentBetBefore: 100,
      isStealSeat: false,
      isPfa: true
    });
  }

  const prof = tracker.getOpponentProfile("maniac");
  assert.ok(prof.fourBetPct > 0.7, `Expected high fourBetPct, got ${prof.fourBetPct}`);
  assert.ok(prof.postflopRaisePct > 0.65, `Expected high postflopRaisePct, got ${prof.postflopRaisePct}`);

  table.startHand();
  const maniacIdx = table.seats[0]!.playerId === "maniac" ? 0 : 1;
  const heroIdx = 1 - maniacIdx;
  table.actionHistory = [
    [Street.PREFLOP, maniacIdx, "raise", 60],
    [Street.PREFLOP, heroIdx, "raise", 180],
    [Street.PREFLOP, maniacIdx, "raise", 450],
    [Street.FLOP, heroIdx, "bet", 60],
    [Street.FLOP, maniacIdx, "raise", 200]
  ];
  table.street = Street.FLOP;
  table.raisesThisStreet = 2;
  table.currentBet = 200;
  table.seats[heroIdx]!.betThisStreet = 60;
  table.pot = 400;

  const ctxVsTight = estimateRangeContext(table, heroIdx, null);
  const ctxVsManiac = estimateRangeContext(table, heroIdx, prof);
  assert.equal(ctxVsTight.postflopFilter, 2);
  assert.equal(ctxVsManiac.postflopFilter, 0);
  assert.ok(
    ctxVsManiac.rangeTopFrac > ctxVsTight.rangeTopFrac + 0.4,
    `Expected widened range vs maniac (${ctxVsManiac.rangeTopFrac}) > tight (${ctxVsTight.rangeTopFrac})`
  );
});

test("scary 4-flush/4-straight detection, stealth check-raise tracking, and isolated turn/river search", () => {
  const fourFlushBoard = parseCards(["As", "9s", "5s", "2s", "Kd"]);
  const fourStraightBoard = parseCards(["6h", "7c", "8d", "9s", "2c"]);
  const hero = parseCards(["Ah", "Qh"]);

  const dFlush = analyzeDrawAndTexture(hero, fourFlushBoard);
  assert.equal(dFlush.boardFourFlush, true);
  assert.equal(dFlush.boardFourStraight, false);

  const dStraight = analyzeDrawAndTexture(hero, fourStraightBoard);
  assert.equal(dStraight.boardFourFlush, false);
  assert.equal(dStraight.boardFourStraight, true);

  const tracker = new OpponentTracker();
  const table = new PokerTable({
    maxSeats: 2,
    smallBlind: 10,
    bigBlind: 20,
    startingStack: 2000,
    rng: new Rng(121)
  });
  table.seatPlayer("hero", "Hero");
  table.seatPlayer("stealth", "Stealth");

  for (let h = 0; h < 8; h++) {
    for (const s of table.seats) if (s) s.stack = 2000;
    table.startHand();
    tracker.onHandStart(table);
    tracker.recordAction("stealth", Street.TURN, "check", {
      raisesBefore: 0,
      currentBetBefore: 0,
      isStealSeat: false,
      isPfa: false
    });
    tracker.recordAction("stealth", Street.TURN, "raise", {
      raisesBefore: 1,
      currentBetBefore: 80,
      isStealSeat: false,
      isPfa: false
    });
  }

  const prof = tracker.getOpponentProfile("stealth");
  assert.ok(prof.checkRaisePct > 0.65, `Expected high checkRaisePct, got ${prof.checkRaisePct}`);
  assert.ok(prof.lateRaisePct > 0.65, `Expected high lateRaisePct, got ${prof.lateRaisePct}`);

  table.startHand();
  const oppIdx = table.seats[0]!.playerId === "stealth" ? 0 : 1;
  const heroIdx = 1 - oppIdx;
  const origOppHole = table.seats[oppIdx]!.holeCards.slice();
  table.communityCards = fourFlushBoard.slice(0, 4);
  table.street = Street.TURN;
  table.raisesThisStreet = 2;
  table.currentBet = 200;
  table.seats[heroIdx]!.betThisStreet = 60;
  table.pot = 360;
  table.actionHistory = [
    [Street.TURN, oppIdx, "check", 0],
    [Street.TURN, heroIdx, "bet", 60],
    [Street.TURN, oppIdx, "raise", 200]
  ];

  const ctx = estimateRangeContext(table, heroIdx, prof);
  assert.equal(ctx.postflopFilter, 0);

  const nn = new NeuralBot(null, 12, 42, 0.025, 0.48, 4);
  const [act] = nn.act(table, heroIdx, tracker);
  assert.ok(["fold", "call", "check", "raise", "bet"].includes(act));
  assert.deepEqual(table.seats[oppIdx]!.holeCards, origOppHole);
});

test("solveMinimaxPortfolio converges to exact Nash weights on RPS and asymmetric zero-sum games", () => {
  const rps = [
    [0, -1, 1],
    [1, 0, -1],
    [-1, 1, 0]
  ];
  const rpsSol = solveMinimaxPortfolio(rps, 3000);
  for (const w of rpsSol.weights) {
    assert.ok(Math.abs(w - 1 / 3) < 0.02, `Expected ~0.333, got ${w}`);
  }
  assert.ok(Math.abs(rpsSol.worstValue) < 0.02, `Expected ~0, got ${rpsSol.worstValue}`);

  const asym = [
    [3, -1],
    [-2, 4]
  ];
  const asymSol = solveMinimaxPortfolio(asym, 3000);
  assert.ok(Math.abs(asymSol.weights[0] - 0.6) < 0.02, `Expected 0.6, got ${asymSol.weights[0]}`);
  assert.ok(Math.abs(asymSol.weights[1] - 0.4) < 0.02, `Expected 0.4, got ${asymSol.weights[1]}`);
  assert.ok(Math.abs(asymSol.worstValue - 1.0) < 0.05, `Expected 1.0, got ${asymSol.worstValue}`);
});

test("NeuralPolicyPortfolio v4 round-trip serialization and live checkpoint loading", () => {
  const p0 = new TwinNeuralEnsemble(
    new NeuralQNetwork(FEATURE_DIM, 56, 32, NEURAL_ACTION_COUNT, 11),
    new NeuralQNetwork(FEATURE_DIM, 56, 32, NEURAL_ACTION_COUNT, 12)
  );
  const p1 = new TwinNeuralEnsemble(
    new NeuralQNetwork(FEATURE_DIM, 56, 32, NEURAL_ACTION_COUNT, 21),
    new NeuralQNetwork(FEATURE_DIM, 56, 32, NEURAL_ACTION_COUNT, 22)
  );
  const port = new NeuralPolicyPortfolio([p0, p1], [0.25, 0.75]);
  const weights = port.toWeights({ algorithm: "PSRO-Minimax-TwinQ-Portfolio", portfolioSize: 2 });
  assert.equal(weights.version, 4);
  assert.equal(weights.policies.length, 2);

  const restored = NeuralPolicyPortfolio.fromWeights(weights);
  assert.equal(restored.policies.length, 2);
  assert.ok(Math.abs(restored.metaWeights[0] - 0.25) < 1e-3);
  assert.ok(Math.abs(restored.metaWeights[1] - 0.75) < 1e-3);

  const rng = new Rng(99);
  let picks0 = 0;
  for (let i = 0; i < 400; i++) {
    if (restored.samplePolicy(rng) === restored.policies[0]) picks0 += 1;
  }
  assert.ok(picks0 > 65 && picks0 < 140, `Expected ~100/400 picks for policy 0, got ${picks0}`);

  const loadedBot = new NeuralBot("checkpoints/neural_policy.json", 16, 42, 0.025, 0.48, 4);
  const loadedPort = loadedBot.getPortfolio();
  assert.ok(loadedPort.policies.length >= 2, `Expected multi-policy v4 portfolio, got ${loadedPort.policies.length}`);
  const wSum = loadedPort.metaWeights.reduce((a, b) => a + b, 0);
  assert.ok(Math.abs(wSum - 1) < 1e-3);
});

test("preflop range-conditioned equity, deep-shove features, and all-in shove defense", () => {
  const k9o = parseCards(["Kh", "9d"]);
  const eqWide = estimateEquity(k9o, [], 1, 240, new Rng(17), 1.0, 0);
  const eqTight = estimateEquity(k9o, [], 1, 240, new Rng(17), 0.15, 0);
  assert.ok(
    eqTight < eqWide - 0.1,
    `Expected preflop equity vs top 15% (${eqTight.toFixed(3)}) << vs random (${eqWide.toFixed(3)})`
  );

  const table = new PokerTable({
    maxSeats: 2,
    smallBlind: 10,
    bigBlind: 20,
    startingStack: 2000,
    rng: new Rng(31)
  });
  table.seatPlayer("hero", "Hero");
  table.seatPlayer("shover", "Shover");
  const tracker = new OpponentTracker();

  for (let h = 0; h < 20; h++) {
    for (const s of table.seats) if (s) s.stack = 2000;
    table.startHand();
    tracker.onHandStart(table);
    tracker.recordAction("shover", Street.PREFLOP, h < 3 ? "raise" : "fold", {
      raisesBefore: 0,
      currentBetBefore: 20,
      isStealSeat: true,
      isPfa: false
    });
  }

  for (const s of table.seats) if (s) s.stack = 2000;
  table.startHand();
  if (table.actionSeat === 0) {
    table.applyAction(0, "raise", 50);
  }
  const shoverIdx = table.actionSeat;
  const heroIdx = 1 - shoverIdx;
  table.applyAction(shoverIdx, "raise", table.getLegalActions(shoverIdx).maxRaiseTo);

  const prof = tracker.getAggressorProfile(table, heroIdx);
  const rangeCtx = estimateRangeContext(table, heroIdx, prof);
  assert.ok(rangeCtx.rangeTopFrac < 0.25, `Expected tight shove rangeTopFrac, got ${rangeCtx.rangeTopFrac}`);

  table.seats[heroIdx]!.holeCards = k9o;
  const feats = extractNeuralFeatures(table, heroIdx, 32, new Rng(19), tracker);
  assert.equal(feats.length, FEATURE_DIM);
  assert.equal(feats[56], 1);
  assert.ok(feats[54] > 0.9, `Expected high stack fraction x[54], got ${feats[54]}`);
  assert.ok(feats[55] > 0.9, `Expected high log-BB x[55], got ${feats[55]}`);

  const nn = new NeuralBot("checkpoints/neural_policy.json", 32, 77, 0.0, 0.48, 6);
  const [actK9] = nn.act(table, heroIdx, tracker);
  assert.equal(actK9, "fold");

  table.seats[heroIdx]!.holeCards = parseCards(["As", "Ah"]);
  const [actAA] = nn.act(table, heroIdx, tracker);
  assert.notEqual(actAA, "fold");
});

test("sizing-aware opponent tracker defeats PFR/AF stat-poisoning and applies recency decay", () => {
  assert.equal(FEATURE_DIM, 64);

  const table = new PokerTable({
    maxSeats: 2,
    smallBlind: 10,
    bigBlind: 20,
    startingStack: 2000,
    rng: new Rng(141)
  });
  table.seatPlayer("hero", "Hero");
  table.seatPlayer("poison", "Poison");
  const tracker = new OpponentTracker();

  for (let h = 0; h < 60; h++) {
    for (const s of table.seats) if (s) s.stack = 2000;
    table.startHand();
    tracker.onHandStart(table);
    const poisonIdx = table.seats[0]!.playerId === "poison" ? 0 : 1;
    const heroIdx = 1 - poisonIdx;
    if (table.actionSeat !== poisonIdx) {
      table.applyAction(heroIdx, "call");
    }
    const ctxPre = tracker.captureContext(table, poisonIdx);
    const raiseTo = h === 0 ? 2000 : h % 2 === 0 ? 120 : 44;
    table.applyAction(poisonIdx, "raise", raiseTo);
    tracker.recordAction("poison", Street.PREFLOP, "raise", ctxPre);
    if (table.street !== Street.SHOWDOWN && table.actionSeat === heroIdx) {
      table.applyAction(heroIdx, "fold");
    }
  }

  const poisonProf = tracker.getOpponentProfile("poison");
  assert.ok(poisonProf.pfr > 0.75, `Expected high PFR from stat-poisoning, got ${poisonProf.pfr}`);
  assert.ok(
    poisonProf.preflopShovePct < 0.08,
    `Expected tiny preflopShovePct despite high PFR, got ${poisonProf.preflopShovePct}`
  );
  assert.ok(
    poisonProf.largeOpenPct > 0.4,
    `Expected elevated largeOpenPct from 6x opens, got ${poisonProf.largeOpenPct}`
  );

  for (const s of table.seats) if (s) s.stack = 2000;
  table.startHand();
  tracker.onHandStart(table);
  const poisonIdx = table.seats[0]!.playerId === "poison" ? 0 : 1;
  const heroIdx = 1 - poisonIdx;
  if (table.actionSeat !== poisonIdx) {
    table.applyAction(heroIdx, "raise", 50);
  }
  table.applyAction(poisonIdx, "raise", table.getLegalActions(poisonIdx).maxRaiseTo);

  const rangeCtx = estimateRangeContext(table, heroIdx, poisonProf);
  assert.ok(
    rangeCtx.rangeTopFrac <= 0.14,
    `Expected tight shove range despite high PFR, got ${rangeCtx.rangeTopFrac}`
  );

  table.seats[heroIdx]!.holeCards = parseCards(["Kh", "9d"]);
  const feats = extractNeuralFeatures(table, heroIdx, 32, new Rng(29), tracker);
  assert.equal(feats.length, 64);
  assert.ok(feats[58] < 0.1);
  assert.ok(feats[59] > 0.35);

  const nn = new NeuralBot("checkpoints/neural_policy.json", 32, 91, 0.0, 0.48, 6);
  const [actK9] = nn.act(table, heroIdx, tracker);
  assert.equal(actK9, "fold");

  table.seats[heroIdx]!.holeCards = parseCards(["As", "Ah"]);
  const [actAA] = nn.act(table, heroIdx, tracker);
  assert.notEqual(actAA, "fold");

  const decayTracker = new OpponentTracker();
  const decayTable = new PokerTable({
    maxSeats: 2,
    smallBlind: 10,
    bigBlind: 20,
    startingStack: 2000,
    rng: new Rng(202)
  });
  decayTable.seatPlayer("hero", "Hero");
  decayTable.seatPlayer("switcher", "Switcher");
  for (let h = 0; h < 240; h++) {
    for (const s of decayTable.seats) if (s) s.stack = 2000;
    decayTable.startHand();
    decayTracker.onHandStart(decayTable);
    const swIdx = decayTable.seats[0]!.playerId === "switcher" ? 0 : 1;
    const hIdx = 1 - swIdx;
    if (decayTable.actionSeat !== swIdx) {
      decayTable.applyAction(hIdx, "call");
    }
    const ctx = decayTracker.captureContext(decayTable, swIdx);
    const act = h < 120 ? "raise" : "fold";
    if (act === "raise") {
      decayTable.applyAction(swIdx, "raise", 120);
    } else if (decayTable.getLegalActions(swIdx).canCheck) {
      decayTable.applyAction(swIdx, "check");
    } else {
      decayTable.applyAction(swIdx, "fold");
    }
    decayTracker.recordAction("switcher", Street.PREFLOP, act === "raise" ? "raise" : "fold", ctx);
    if (decayTable.street !== Street.SHOWDOWN && decayTable.actionSeat === hIdx) {
      decayTable.applyAction(hIdx, "fold");
    }
  }
  const swProf = decayTracker.getOpponentProfile("switcher");
  assert.ok(
    swProf.pfr < 0.42,
    `Expected recency decay to lower PFR after 120 tight hands, got ${swProf.pfr}`
  );
});

test("unconditional 4-bet range math, small-bet flop relaxation, kicker quality, and nut-flush blocker", () => {
  const table = new PokerTable({
    maxSeats: 2,
    smallBlind: 10,
    bigBlind: 20,
    startingStack: 2000,
    rng: new Rng(319)
  });
  table.seatPlayer("hero", "Hero");
  table.seatPlayer("trapper", "Trapper");
  const tracker = new OpponentTracker();

  for (let h = 0; h < 40; h++) {
    for (const s of table.seats) if (s) s.stack = 2000;
    table.startHand();
    tracker.onHandStart(table);
    const trapIdx = table.seats[0]!.playerId === "trapper" ? 0 : 1;
    const heroIdx = 1 - trapIdx;
    if (table.actionSeat !== trapIdx) {
      table.applyAction(heroIdx, "call");
    }
    const open = h < 18;
    const ctxOpen = tracker.captureContext(table, trapIdx);
    if (open) {
      table.applyAction(trapIdx, "raise", 44);
      tracker.recordAction("trapper", Street.PREFLOP, "raise", ctxOpen);
      table.applyAction(heroIdx, "raise", 180);
      const ctx4b = tracker.captureContext(table, trapIdx);
      if (h < 7) {
        table.applyAction(trapIdx, "raise", 440);
        tracker.recordAction("trapper", Street.PREFLOP, "raise", ctx4b);
      } else {
        table.applyAction(trapIdx, "fold");
        tracker.recordAction("trapper", Street.PREFLOP, "fold", ctx4b);
      }
      if (table.street !== Street.SHOWDOWN && table.actionSeat === heroIdx) {
        table.applyAction(heroIdx, "fold");
      }
    } else {
      if (table.getLegalActions(trapIdx).canCheck) {
        table.applyAction(trapIdx, "check");
        tracker.recordAction("trapper", Street.PREFLOP, "check", ctxOpen);
      } else {
        table.applyAction(trapIdx, "fold");
        tracker.recordAction("trapper", Street.PREFLOP, "fold", ctxOpen);
      }
      while (table.street !== Street.SHOWDOWN && table.actionSeat !== -1) {
        table.applyAction(table.actionSeat, table.getLegalActions(table.actionSeat).canCheck ? "check" : "fold");
      }
    }
  }

  const trapProf = tracker.getOpponentProfile("trapper");
  for (const s of table.seats) if (s) s.stack = 2000;
  table.startHand();
  const trapIdx = table.seats[0]!.playerId === "trapper" ? 0 : 1;
  const heroIdx = 1 - trapIdx;
  table.street = Street.PREFLOP;
  table.raisesThisStreet = 3;
  table.currentBet = 440;
  table.pot = 620;
  table.seats[heroIdx]!.betThisStreet = 180;
  table.actionHistory = [
    [Street.PREFLOP, trapIdx, "raise", 44],
    [Street.PREFLOP, heroIdx, "raise", 180],
    [Street.PREFLOP, trapIdx, "raise", 440]
  ];

  const ctx4bRange = estimateRangeContext(table, heroIdx, trapProf);
  assert.ok(
    ctx4bRange.rangeTopFrac <= 0.28,
    `Expected tight unconditional 4-bet rangeTopFrac <= 0.28, got ${ctx4bRange.rangeTopFrac}`
  );

  const board = parseCards(["As", "7s", "3s"]);
  table.street = Street.FLOP;
  table.communityCards = board;
  table.raisesThisStreet = 0;
  table.currentBet = 0;
  table.seats[heroIdx]!.betThisStreet = 0;
  table.pot = 200;

  table.seats[heroIdx]!.holeCards = parseCards(["Ah", "Kd"]);
  const fAk = extractNeuralFeatures(table, heroIdx, 20, new Rng(11), tracker);
  table.seats[heroIdx]!.holeCards = parseCards(["Ah", "2d"]);
  const fA2 = extractNeuralFeatures(table, heroIdx, 20, new Rng(11), tracker);
  assert.ok(fAk[62] > fA2[62] + 0.25, `Expected AK kicker (${fAk[62]}) >> A2 kicker (${fA2[62]})`);

  table.seats[heroIdx]!.holeCards = parseCards(["Qs", "9d"]);
  const fQs = extractNeuralFeatures(table, heroIdx, 20, new Rng(11), tracker);
  table.seats[heroIdx]!.holeCards = parseCards(["Ks", "9d"]);
  const fKs = extractNeuralFeatures(table, heroIdx, 20, new Rng(11), tracker);
  table.seats[heroIdx]!.holeCards = parseCards(["2c", "9d"]);
  const fNoBlock = extractNeuralFeatures(table, heroIdx, 20, new Rng(11), tracker);
  assert.equal(fNoBlock[63], 0);
  assert.ok(fKs[63] > fQs[63] && fQs[63] > 0);
});

test("preflop 4-bet+ EV guard folds weak hands vs tight small-4-bet bait while continuing premiums and adapting to 4-bet bluff maniacs", () => {
  const table = new PokerTable({
    maxSeats: 2,
    smallBlind: 10,
    bigBlind: 20,
    startingStack: 2000,
    rng: new Rng(313)
  });
  table.seatPlayer("hero", "Hero");
  table.seatPlayer("baiter", "Baiter");
  const tracker = new OpponentTracker();

  for (let h = 0; h < 60; h++) {
    for (const s of table.seats) if (s) s.stack = 2000;
    table.startHand();
    tracker.onHandStart(table);
    tracker.recordAction("baiter", Street.PREFLOP, "raise", {
      raisesBefore: 0,
      currentBetBefore: 20,
      isStealSeat: true,
      isPfa: false
    });
    tracker.recordAction("baiter", Street.PREFLOP, h < 12 ? "raise" : "fold", {
      raisesBefore: 2,
      currentBetBefore: 160,
      isStealSeat: false,
      isPfa: true
    });
  }

  for (const s of table.seats) if (s) s.stack = 2000;
  table.startHand();
  const baitIdx = table.seats[0]!.playerId === "baiter" ? 0 : 1;
  if (table.actionSeat !== baitIdx) {
    table.startHand();
  }
  const bIdx = table.actionSeat;
  const hIdx = 1 - bIdx;
  table.applyAction(bIdx, "raise", 40);
  table.applyAction(hIdx, "raise", 160);
  table.applyAction(bIdx, "raise", 352);

  const nn = new NeuralBot("checkpoints/neural_policy.json", 24, 51, 0.0, 0.48, 6);
  table.seats[hIdx]!.holeCards = parseCards(["Kh", "8d"]);
  const k8Sel = nn.selectActionIndex(table, hIdx, tracker, 0.0);
  assert.ok(k8Sel.actionIdx <= 1, `Expected K8o not to 5-bet vs tight small 4-bet, got actionIdx=${k8Sel.actionIdx}`);
  assert.ok(k8Sel.qValues[5] < -0.35, `Expected K8o 5-bet jam Q < -0.35, got ${k8Sel.qValues[5].toFixed(3)}`);

  table.seats[hIdx]!.holeCards = parseCards(["8h", "3d"]);
  const junkSel = nn.selectActionIndex(table, hIdx, tracker, 0.0);
  assert.equal(junkSel.actionIdx, 0, `Expected 83o to fold vs tight small 4-bet, got actionIdx=${junkSel.actionIdx}`);

  table.seats[hIdx]!.holeCards = parseCards(["As", "Ah"]);
  const aaSel = nn.selectActionIndex(table, hIdx, tracker, 0.0);
  assert.ok(aaSel.actionIdx >= 1, `Expected AA to continue/5-bet vs small 4-bet, got actionIdx=${aaSel.actionIdx}`);

  table.seats[hIdx]!.holeCards = parseCards(["As", "5s"]);
  const nnTight = new NeuralBot("checkpoints/neural_policy.json", 24, 51, 0.0, 0.48, 6);
  const a5Tight = nnTight.selectActionIndex(table, hIdx, tracker, 0.0);

  const maniacTracker = new OpponentTracker();
  const savedHandNum = table.handNumber;
  for (let h = 0; h < 60; h++) {
    table.handNumber = savedHandNum + h + 1;
    maniacTracker.onHandStart(table);
    maniacTracker.recordAction("baiter", Street.PREFLOP, "raise", {
      raisesBefore: 0,
      currentBetBefore: 20,
      isStealSeat: true,
      isPfa: false
    });
    maniacTracker.recordAction("baiter", Street.PREFLOP, h < 42 ? "raise" : "fold", {
      raisesBefore: 2,
      currentBetBefore: 160,
      isStealSeat: false,
      isPfa: true
    });
  }
  table.handNumber = savedHandNum;
  const nnManiac = new NeuralBot("checkpoints/neural_policy.json", 24, 51, 0.0, 0.48, 6);
  const a5Maniac = nnManiac.selectActionIndex(table, hIdx, maniacTracker, 0.0);
  assert.ok(
    a5Maniac.qValues[5] > a5Tight.qValues[5] + 0.2,
    `Expected A5s 5-bet jam Q vs maniac (${a5Maniac.qValues[5].toFixed(3)}) >> tight (${a5Tight.qValues[5].toFixed(3)})`
  );
});

test("iso-limp tracking, 4-bet shove range estimation, and SB limp / 3-bet punisher defenses", () => {
  const table = new PokerTable({
    maxSeats: 2,
    smallBlind: 10,
    bigBlind: 20,
    startingStack: 2000,
    rng: new Rng(509)
  });
  table.seatPlayer("hero", "Hero");
  table.seatPlayer("isolimper", "IsoLimper");
  const atcTracker = new OpponentTracker();

  for (let h = 0; h < 20; h++) {
    for (const s of table.seats) if (s) s.stack = 2000;
    table.startHand();
    atcTracker.onHandStart(table);
    const isoIdx = table.seats[0]!.playerId === "isolimper" ? 0 : 1;
    const heroIdx = 1 - isoIdx;
    if (table.actionSeat === heroIdx) {
      table.applyAction(heroIdx, "call");
      const ctx = atcTracker.captureContext(table, isoIdx);
      table.applyAction(isoIdx, "raise", 240);
      atcTracker.recordAction("isolimper", Street.PREFLOP, "raise", ctx);
      table.applyAction(heroIdx, "fold");
    } else {
      const ctx = atcTracker.captureContext(table, isoIdx);
      table.applyAction(isoIdx, "raise", 44);
      atcTracker.recordAction("isolimper", Street.PREFLOP, "raise", ctx);
      table.applyAction(heroIdx, "fold");
    }
  }

  const atcProf = atcTracker.getOpponentProfile("isolimper");
  assert.ok(atcProf.isoLimpConfidence >= 0.9, `Expected high isoLimpConfidence, got ${atcProf.isoLimpConfidence}`);
  assert.ok(atcProf.largeIsoLimpPct >= 0.75, `Expected high largeIsoLimpPct, got ${atcProf.largeIsoLimpPct}`);

  const tightTracker = new OpponentTracker();
  for (let h = 0; h < 20; h++) {
    for (const s of table.seats) if (s) s.stack = 2000;
    table.startHand();
    tightTracker.onHandStart(table);
    const isoIdx = table.seats[0]!.playerId === "isolimper" ? 0 : 1;
    const heroIdx = 1 - isoIdx;
    if (table.actionSeat === heroIdx) {
      table.applyAction(heroIdx, "call");
      const ctx = tightTracker.captureContext(table, isoIdx);
      if (h < 4) {
        table.applyAction(isoIdx, "raise", 240);
        tightTracker.recordAction("isolimper", Street.PREFLOP, "raise", ctx);
        table.applyAction(heroIdx, "fold");
      } else {
        table.applyAction(isoIdx, "check");
        tightTracker.recordAction("isolimper", Street.PREFLOP, "check", ctx);
        while (table.street !== Street.SHOWDOWN && table.actionSeat !== -1) {
          const leg = table.getLegalActions(table.actionSeat);
          table.applyAction(table.actionSeat, leg.canCheck ? "check" : "fold");
        }
      }
    } else {
      const ctx = tightTracker.captureContext(table, isoIdx);
      table.applyAction(isoIdx, "raise", 44);
      tightTracker.recordAction("isolimper", Street.PREFLOP, "raise", ctx);
      table.applyAction(heroIdx, "fold");
    }
  }

  const tightProf = tightTracker.getOpponentProfile("isolimper");
  assert.ok(tightProf.largeIsoLimpPct <= 0.25, `Expected low largeIsoLimpPct, got ${tightProf.largeIsoLimpPct}`);

  for (const s of table.seats) if (s) s.stack = 2000;
  table.startHand();
  let isoIdx = table.seats[0]!.playerId === "isolimper" ? 0 : 1;
  let heroIdx = 1 - isoIdx;
  if (table.actionSeat !== heroIdx) {
    table.startHand();
    isoIdx = table.seats[0]!.playerId === "isolimper" ? 0 : 1;
    heroIdx = 1 - isoIdx;
  }

  table.seats[heroIdx]!.holeCards = parseCards(["Kh", "6d"]);
  const nnClean = new NeuralBot("checkpoints/neural_policy.json", 20, 61, 0.0, 0.48, 6);
  const sbVsTight = nnClean.selectActionIndex(table, heroIdx, tightTracker, 0.0);
  const nnAtc = new NeuralBot("checkpoints/neural_policy.json", 20, 61, 0.0, 0.48, 6);
  const sbVsAtc = nnAtc.selectActionIndex(table, heroIdx, atcTracker, 0.0);
  assert.ok(
    sbVsAtc.qValues[1] < sbVsTight.qValues[1] - 0.25,
    `Expected SB limp Q vs ATC iso-limper (${sbVsAtc.qValues[1].toFixed(3)}) << vs tight (${sbVsTight.qValues[1].toFixed(3)})`
  );

  table.applyAction(heroIdx, "call");
  table.applyAction(isoIdx, "raise", 240);

  const rcAtc = estimateRangeContext(table, heroIdx, atcProf);
  const rcTight = estimateRangeContext(table, heroIdx, tightProf);
  assert.ok(rcAtc.rangeTopFrac >= 0.75, `Expected wide rangeTopFrac vs ATC iso-limper, got ${rcAtc.rangeTopFrac}`);
  assert.ok(rcTight.rangeTopFrac <= 0.28, `Expected tight rangeTopFrac vs tight iso-limper, got ${rcTight.rangeTopFrac}`);

  const fbTracker = new OpponentTracker();
  const savedHand = table.handNumber;
  for (let h = 0; h < 24; h++) {
    table.handNumber = savedHand + h + 1;
    fbTracker.onHandStart(table);
    fbTracker.recordAction("isolimper", Street.PREFLOP, "raise", {
      raisesBefore: 0,
      currentBetBefore: 20,
      isStealSeat: true,
      isPfa: false
    });
    if (h < 12) {
      fbTracker.recordAction("isolimper", Street.PREFLOP, "raise", {
        raisesBefore: 2,
        currentBetBefore: 160,
        isStealSeat: false,
        isPfa: true,
        betAmount: 2000,
        stackBefore: 1956,
        betBefore: 44,
        bigBlind: 20
      });
    } else {
      fbTracker.recordAction("isolimper", Street.PREFLOP, "fold", {
        raisesBefore: 3,
        currentBetBefore: 440,
        isStealSeat: false,
        isPfa: false
      });
    }
  }
  table.handNumber = savedHand;

  const fbProf = fbTracker.getOpponentProfile("isolimper");
  assert.ok(
    fbProf.fourBetPct >= 0.8,
    `Expected folding to 4-bets (raisesBefore=3) not to dilute fourBetPct, got ${fbProf.fourBetPct}`
  );

  for (const s of table.seats) if (s) s.stack = 2000;
  table.startHand();
  isoIdx = table.seats[0]!.playerId === "isolimper" ? 0 : 1;
  heroIdx = 1 - isoIdx;
  if (table.actionSeat !== isoIdx) {
    table.startHand();
    isoIdx = table.seats[0]!.playerId === "isolimper" ? 0 : 1;
    heroIdx = 1 - isoIdx;
  }
  table.applyAction(isoIdx, "raise", 44);
  table.seats[heroIdx]!.holeCards = parseCards(["Kh", "9d"]);
  const nnVsPunisher = new NeuralBot("checkpoints/neural_policy.json", 20, 71, 0.0, 0.48, 6);
  const sel3bVsPunisher = nnVsPunisher.selectActionIndex(table, heroIdx, fbTracker, 0.0);
  const nnVsNormal = new NeuralBot("checkpoints/neural_policy.json", 20, 71, 0.0, 0.48, 6);
  const sel3bVsNormal = nnVsNormal.selectActionIndex(table, heroIdx, tightTracker, 0.0);
  assert.ok(
    sel3bVsPunisher.qValues[2] < sel3bVsNormal.qValues[2] - 0.35,
    `Expected K9o 3-bet Q vs 4-bet punisher (${sel3bVsPunisher.qValues[2].toFixed(3)}) << vs normal (${sel3bVsNormal.qValues[2].toFixed(3)})`
  );

  table.applyAction(heroIdx, "raise", 180);
  table.applyAction(isoIdx, "raise", table.getLegalActions(isoIdx).maxRaiseTo);
  const rc4bShove = estimateRangeContext(table, heroIdx, fbProf);
  assert.ok(
    rc4bShove.rangeTopFrac >= 0.5,
    `Expected wide 4-bet shove rangeTopFrac vs 100% 4-bet shover, got ${rc4bShove.rangeTopFrac}`
  );
});

test("river big-bet tracking avoids flop/turn dilution and postflop raise/turn-bet discipline adapts to sticky vs nitty opponents", () => {
  const table = new PokerTable({
    maxSeats: 2,
    smallBlind: 10,
    bigBlind: 20,
    startingStack: 2000,
    rng: new Rng(811)
  });
  table.seatPlayer("hero", "Hero");
  table.seatPlayer("villain", "Villain");
  table.startHand();

  const riverObTracker = new OpponentTracker();
  for (let h = 0; h < 20; h++) {
    table.handNumber = h + 1;
    riverObTracker.onHandStart(table);
    riverObTracker.recordAction("villain", Street.PREFLOP, "call", {
      raisesBefore: 0,
      currentBetBefore: 20,
      stackBefore: 2000,
      betBefore: 10,
      potBefore: 30,
      bigBlind: 20
    });
    for (let k = 0; k < 4; k++) {
      riverObTracker.recordAction("villain", k < 2 ? Street.FLOP : Street.TURN, "check", {
        raisesBefore: 0,
        currentBetBefore: 0,
        stackBefore: 1960,
        betBefore: 0,
        potBefore: 80,
        bigBlind: 20
      });
    }
    riverObTracker.recordAction("villain", Street.RIVER, h < 14 ? "bet" : "check", {
      raisesBefore: 0,
      currentBetBefore: 0,
      stackBefore: 1960,
      betBefore: 0,
      potBefore: 100,
      betAmount: 250,
      bigBlind: 20
    });
  }

  const obProf = riverObTracker.getOpponentProfile("villain");
  assert.ok(
    obProf.postflopBigBetPct <= 0.18,
    `Expected combined postflopBigBetPct to be diluted <= 0.18, got ${obProf.postflopBigBetPct}`
  );
  assert.ok(
    obProf.riverBigBetPct >= 0.6,
    `Expected undiluted riverBigBetPct >= 0.60, got ${obProf.riverBigBetPct}`
  );

  for (const s of table.seats) if (s) s.stack = 2000;
  table.startHand();
  const vIdx = table.seats[0]!.playerId === "villain" ? 0 : 1;
  const hIdx = 1 - vIdx;
  table.street = Street.RIVER;
  table.communityCards = parseCards(["Kc", "9d", "5s", "3h", "2c"]);
  table.seats[hIdx]!.holeCards = parseCards(["Kh", "9s"]);
  table.pot = 450;
  table.currentBet = 250;
  table.raisesThisStreet = 1;
  table.seats[hIdx]!.betThisStreet = 0;
  table.seats[vIdx]!.betThisStreet = 250;
  table.seats[hIdx]!.stack = 1900;
  table.seats[vIdx]!.stack = 1650;
  table.actionSeat = hIdx;
  table.actionHistory = [
    [Street.PREFLOP, vIdx, "call", 20],
    [Street.RIVER, vIdx, "bet", 250]
  ];

  const rcRiverOb = estimateRangeContext(table, hIdx, obProf);
  assert.equal(
    rcRiverOb.postflopFilter,
    0,
    `Expected river big-bet overbettor to relax postflopFilter to 0, got ${rcRiverOb.postflopFilter}`
  );

  const nnRiver = new NeuralBot("checkpoints/neural_policy.json", 24, 91, 0.0, 0.48, 6);
  const riverSel = nnRiver.selectActionIndex(table, hIdx, riverObTracker, 0.0);
  assert.ok(
    riverSel.actionIdx >= 1,
    `Expected top two pair (K9) not to fold vs frequent 2.5x river overbettor, got actionIdx=${riverSel.actionIdx}`
  );

  const stickyTracker = new OpponentTracker();
  const nitTracker = new OpponentTracker();
  for (let h = 0; h < 20; h++) {
    table.handNumber = 100 + h;
    stickyTracker.onHandStart(table);
    nitTracker.onHandStart(table);
    stickyTracker.recordAction("villain", Street.FLOP, "call", {
      raisesBefore: 2,
      currentBetBefore: 120,
      potBefore: 200,
      bigBlind: 20
    });
    nitTracker.recordAction("villain", Street.FLOP, "fold", {
      raisesBefore: 2,
      currentBetBefore: 120,
      potBefore: 200,
      bigBlind: 20
    });
  }
  assert.ok(stickyTracker.getOpponentProfile("villain").foldToPostRaisePct < 0.15);
  assert.ok(nitTracker.getOpponentProfile("villain").foldToPostRaisePct > 0.85);

  table.street = Street.TURN;
  table.communityCards = parseCards(["As", "Kd", "8c", "4h"]);
  table.seats[hIdx]!.holeCards = parseCards(["6d", "2s"]);
  table.pot = 240;
  table.currentBet = 100;
  table.raisesThisStreet = 1;
  table.seats[hIdx]!.betThisStreet = 0;
  table.seats[vIdx]!.betThisStreet = 100;
  table.seats[hIdx]!.stack = 1800;
  table.seats[vIdx]!.stack = 1700;
  table.actionSeat = hIdx;
  table.actionHistory = [[Street.TURN, vIdx, "bet", 100]];

  const nnSticky = new NeuralBot("checkpoints/neural_policy.json", 24, 107, 0.0, 0.48, 6);
  const selSticky = nnSticky.selectActionIndex(table, hIdx, stickyTracker, 0.0);
  const nnNit = new NeuralBot("checkpoints/neural_policy.json", 24, 107, 0.0, 0.48, 6);
  const selNit = nnNit.selectActionIndex(table, hIdx, nitTracker, 0.0);
  assert.ok(
    selSticky.qValues[3] < selNit.qValues[3] - 0.35,
    `Expected drawless-air turn raise Q vs sticky (${selSticky.qValues[3].toFixed(3)}) << vs nit (${selNit.qValues[3].toFixed(3)})`
  );
});

test("1,326-combo PBS range tracker and River DCFR subgame solver enforce exact blocker EV and integrate into NeuralBot", () => {
  const buildRiverFacingPot = (heroCards: string[]): PokerTable => {
    const t = new PokerTable({
      maxSeats: 2,
      smallBlind: 10,
      bigBlind: 20,
      startingStack: 2000,
      rng: new Rng(501)
    });
    t.seatPlayer("hero", "Hero");
    t.seatPlayer("villain", "Villain");
    t.startHand();
    t.street = Street.RIVER;
    t.communityCards = parseCards(["Ks", "9s", "5s", "2h", "3c"]);
    t.seats[0]!.holeCards = parseCards(heroCards);
    t.seats[1]!.holeCards = parseCards(["Kc", "Jc"]);
    t.pot = 480;
    t.currentBet = 240;
    t.minRaise = 240;
    t.raisesThisStreet = 1;
    t.seats[0]!.stack = 1880;
    t.seats[1]!.stack = 1640;
    t.seats[0]!.betThisStreet = 0;
    t.seats[1]!.betThisStreet = 240;
    t.actionSeat = 0;
    t.actionHistory = [
      [Street.PREFLOP, 0, "raise", 50],
      [Street.PREFLOP, 1, "call", 50],
      [Street.FLOP, 1, "check", 0],
      [Street.FLOP, 0, "raise", 70],
      [Street.FLOP, 1, "call", 70],
      [Street.TURN, 1, "check", 0],
      [Street.TURN, 0, "check", 0],
      [Street.RIVER, 1, "raise", 240]
    ];
    return t;
  };

  const tNut = buildRiverFacingPot(["As", "Qs"]);
  const pbs = buildPublicBeliefRanges(tNut, 0, 1);
  assert.equal(pbs.liveCombos.length, 1081);
  let sum0 = 0;
  let sum1 = 0;
  for (let i = 0; i < pbs.liveCombos.length; i++) {
    assert.ok(pbs.range0[i] > 0 && Number.isFinite(pbs.range0[i]));
    assert.ok(pbs.range1[i] > 0 && Number.isFinite(pbs.range1[i]));
    sum0 += pbs.range0[i];
    sum1 += pbs.range1[i];
  }
  assert.ok(Math.abs(sum0 - 1) < 1e-6);
  assert.ok(Math.abs(sum1 - 1) < 1e-6);

  const solNut = solveHeadsUpSubgame(tNut, 0, undefined, new Rng(11), { riverIterations: 28 });
  assert.ok(solNut !== null);
  const nutCall = solNut.actions.find((a) => a.kind === "call")!;
  const nutRaise = solNut.actions.find((a) => a.kind === "raise")!;
  assert.ok(nutCall.evBb > 15, `Expected nut flush call EV > 15 BB, got ${nutCall.evBb.toFixed(2)}`);
  assert.ok(
    nutRaise.evBb > nutCall.evBb,
    `Expected nut flush raise EV (${nutRaise.evBb.toFixed(2)}) > call EV (${nutCall.evBb.toFixed(2)})`
  );

  const solBlocker = solveHeadsUpSubgame(
    buildRiverFacingPot(["As", "8d"]),
    0,
    undefined,
    new Rng(11),
    { riverIterations: 28 }
  )!;
  const solNoBlocker = solveHeadsUpSubgame(
    buildRiverFacingPot(["7d", "4d"]),
    0,
    undefined,
    new Rng(11),
    { riverIterations: 28 }
  )!;
  const blkRaise = solBlocker.actions.find((a) => a.kind === "raise")!;
  const noBlkRaise = solNoBlocker.actions.find((a) => a.kind === "raise")!;
  const noBlkFold = solNoBlocker.actions.find((a) => a.kind === "fold")!;
  assert.ok(
    blkRaise.evBb > noBlkRaise.evBb,
    `Expected nut-flush blocker (As8d) raise EV (${blkRaise.evBb.toFixed(2)}) > non-blocker (7d4d) (${noBlkRaise.evBb.toFixed(2)})`
  );
  assert.ok(
    noBlkFold.prob > 0.75,
    `Expected non-blocker air (7d4d) to fold >75% vs pot river bet, got ${(noBlkFold.prob * 100).toFixed(1)}%`
  );

  const nnPhase2 = new NeuralBot("checkpoints/neural_policy.json", 24, 123, 0.0, 0.48, 6);
  const nutSel = nnPhase2.selectActionIndex(tNut, 0, undefined, 0.0);
  const airSel = nnPhase2.selectActionIndex(buildRiverFacingPot(["7d", "4d"]), 0, undefined, 0.0);
  assert.ok(
    nutSel.actionIdx >= 2,
    `Expected Phase-2 NeuralBot to value-raise nut flush vs pot river bet, got actionIdx=${nutSel.actionIdx}`
  );
  assert.equal(
    airSel.actionIdx,
    0,
    `Expected Phase-2 NeuralBot to fold non-blocker air vs pot river bet, got actionIdx=${airSel.actionIdx}`
  );
});

test("Phase-3 upgrades: ActionLikelihoodNet, RiverValueNet, Mini-ReBeL Turn DCFR, RNR bias, and deeper 96->48 portfolio", () => {
  const rangeNet = loadRangeModelCached();
  assert.ok(rangeNet !== null, "Expected checkpoints/range_model.json to load");
  const rf = new Float64Array(RANGE_MODEL_IN_DIM);
  fillRangeFeatures(rf, Street.TURN, 0.85, 0, 1, 0, 1, 0.7, 1, 12, null);
  const probs = new Float64Array(RANGE_MODEL_OUT_DIM);
  rangeNet.predictProbsInto(rf, probs);
  assert.equal(probs.length, 5);
  let pSum = 0;
  for (let i = 0; i < 5; i++) {
    assert.ok(probs[i] >= 0 && probs[i] <= 1 && Number.isFinite(probs[i]));
    pSum += probs[i];
  }
  assert.ok(Math.abs(pSum - 1) < 1e-6, `Expected normalized action probs, got sum=${pSum}`);

  const riverNet = loadRiverValueNetCached();
  assert.ok(riverNet !== null, "Expected checkpoints/river_value_net.json to load");
  const tex = extractRiverBoardTexture(parseCards(["Ks", "9s", "5h", "2d", "3c"]));
  riverNet.prepareContext(0.6, 1, 0.05, 0.05, 0.18, 0.13, tex);
  const dNut = riverNet.predictDeltaFast(0.95, 0.95, 0.01, 0.95, 0.1);
  const dAir = riverNet.predictDeltaFast(0.1, 0.1, 0.01, 0.1, 0.05);
  assert.ok(Number.isFinite(dNut) && Number.isFinite(dAir));
  assert.ok(
    dNut > dAir,
    `Expected RiverValueNet betting leverage delta for nuts (${dNut.toFixed(3)}) > air (${dAir.toFixed(3)})`
  );

  const mkTurnFacing = (heroCards: string[]): PokerTable => {
    const t = new PokerTable({
      maxSeats: 2,
      smallBlind: 10,
      bigBlind: 20,
      startingStack: 2000,
      rng: new Rng(611)
    });
    t.seatPlayer("hero", "Hero");
    t.seatPlayer("villain", "Villain");
    t.startHand();
    t.street = Street.TURN;
    t.communityCards = parseCards(["Ks", "9s", "5h", "2d"]);
    t.seats[0]!.holeCards = parseCards(heroCards);
    t.seats[1]!.holeCards = parseCards(["Kc", "Jc"]);
    t.pot = 420;
    t.currentBet = 180;
    t.minRaise = 180;
    t.raisesThisStreet = 1;
    t.seats[0]!.stack = 1880;
    t.seats[1]!.stack = 1700;
    t.seats[0]!.betThisStreet = 0;
    t.seats[1]!.betThisStreet = 180;
    t.actionSeat = 0;
    t.actionHistory = [
      [Street.PREFLOP, 0, "raise", 50],
      [Street.PREFLOP, 1, "call", 50],
      [Street.FLOP, 1, "check", 0],
      [Street.FLOP, 0, "raise", 70],
      [Street.FLOP, 1, "call", 70],
      [Street.TURN, 1, "raise", 180]
    ];
    return t;
  };

  const solSet = solveHeadsUpSubgame(mkTurnFacing(["Kh", "Kd"]), 0, undefined, new Rng(42), {
    enableTurn: true,
    turnIterations: 10,
    turnRunoutSamples: 4,
    useRangeModel: true,
    useRiverValueNet: true,
    enableRnr: true
  });
  const solTp = solveHeadsUpSubgame(mkTurnFacing(["Kc", "Qh"]), 0, undefined, new Rng(42), {
    enableTurn: true,
    turnIterations: 10,
    turnRunoutSamples: 4,
    useRangeModel: true,
    useRiverValueNet: true,
    enableRnr: true
  });
  const solAir = solveHeadsUpSubgame(mkTurnFacing(["7d", "4c"]), 0, undefined, new Rng(42), {
    enableTurn: true,
    turnIterations: 10,
    turnRunoutSamples: 4,
    useRangeModel: true,
    useRiverValueNet: true,
    enableRnr: true
  });
  assert.ok(solSet && solTp && solAir);
  const setRaise = solSet.actions.find((a) => a.kind === "raise")!;
  const tpCall = solTp.actions.find((a) => a.kind === "call")!;
  const airFold = solAir.actions.find((a) => a.kind === "fold")!;
  assert.ok(setRaise.evBb > 10, `Expected top set Turn raise EV > 10 BB, got ${setRaise.evBb.toFixed(2)}`);
  assert.ok(tpCall.prob > 0.5, `Expected top pair Turn call prob > 50%, got ${(tpCall.prob * 100).toFixed(1)}%`);
  assert.ok(airFold.prob > 0.7, `Expected drawless air Turn fold prob > 70%, got ${(airFold.prob * 100).toFixed(1)}%`);

  const mkRiverLead = (): PokerTable => {
    const t = new PokerTable({
      maxSeats: 2,
      smallBlind: 10,
      bigBlind: 20,
      startingStack: 2000,
      rng: new Rng(701)
    });
    t.seatPlayer("hero", "Hero");
    t.seatPlayer("villain", "Villain");
    t.startHand();
    t.street = Street.RIVER;
    t.communityCards = parseCards(["Ks", "9h", "5d", "2c", "3s"]);
    t.seats[0]!.holeCards = parseCards(["7c", "6c"]);
    t.seats[1]!.holeCards = parseCards(["Qh", "Jd"]);
    t.pot = 240;
    t.currentBet = 0;
    t.minRaise = 20;
    t.raisesThisStreet = 0;
    t.seats[0]!.stack = 1880;
    t.seats[1]!.stack = 1880;
    t.seats[0]!.betThisStreet = 0;
    t.seats[1]!.betThisStreet = 0;
    t.actionSeat = 0;
    t.actionHistory = [
      [Street.PREFLOP, 0, "raise", 50],
      [Street.PREFLOP, 1, "call", 50],
      [Street.FLOP, 1, "check", 0],
      [Street.FLOP, 0, "raise", 70],
      [Street.FLOP, 1, "call", 70],
      [Street.TURN, 1, "check", 0],
      [Street.TURN, 0, "check", 0],
      [Street.RIVER, 1, "check", 0]
    ];
    return t;
  };

  const nitTracker = new OpponentTracker();
  const stickyTracker = new OpponentTracker();
  const tTrack = mkRiverLead();
  for (let i = 0; i < 30; i++) {
    tTrack.handNumber = i + 1;
    nitTracker.onHandStart(tTrack);
    stickyTracker.onHandStart(tTrack);
    nitTracker.recordAction("villain", Street.RIVER, "fold", {
      raisesBefore: 2,
      currentBetBefore: 120,
      isStealSeat: false,
      isPfa: false,
      betAmount: 0
    });
    stickyTracker.recordAction("villain", Street.RIVER, "call", {
      raisesBefore: 2,
      currentBetBefore: 120,
      isStealSeat: false,
      isPfa: false,
      betAmount: 120
    });
  }
  const solNit = solveHeadsUpSubgame(mkRiverLead(), 0, nitTracker, new Rng(5), {
    riverIterations: 24,
    enableRnr: true,
    useRangeModel: true
  })!;
  const solSticky = solveHeadsUpSubgame(mkRiverLead(), 0, stickyTracker, new Rng(5), {
    riverIterations: 24,
    enableRnr: true,
    useRangeModel: true
  })!;
  const nitBetEv = Math.max(...solNit.actions.filter((a) => a.kind === "raise").map((a) => a.evBb));
  const stickyBetEv = Math.max(...solSticky.actions.filter((a) => a.kind === "raise").map((a) => a.evBb));
  assert.ok(
    nitBetEv > stickyBetEv,
    `Expected RNR River bluff EV vs over-folder (${nitBetEv.toFixed(2)}) > vs calling station (${stickyBetEv.toFixed(2)})`
  );

  const p3Bot = new NeuralBot("checkpoints/neural_policy.json", 24, 99);
  const portfolio = p3Bot.getPortfolio();
  assert.ok(
    portfolio.policies.some((p) => p.netA.h1Dim >= 96 && p.netA.h2Dim >= 48),
    "Expected Phase-3 minimax portfolio checkpoint to include a deeper 96->48 policy"
  );
  const tPlay = new PokerTable({ maxSeats: 2, smallBlind: 10, bigBlind: 20, startingStack: 2000, rng: new Rng(808) });
  tPlay.seatPlayer("p0", "P0", { preferredSeat: 0 });
  tPlay.seatPlayer("p1", "P1", { preferredSeat: 1 });
  const tagOpp = new TAGBot(16, 101);
  const trPlay = new OpponentTracker();
  for (let h = 0; h < 20; h++) {
    for (const s of tPlay.seats) if (s) s.stack = 2000;
    tPlay.startHand();
    trPlay.onHandStart(tPlay);
    while (tPlay.street !== Street.SHOWDOWN && tPlay.street !== Street.WAITING && tPlay.actionSeat >= 0) {
      const a = tPlay.actionSeat;
      const seat = tPlay.seats[a]!;
      const ctx = trPlay.captureContext(tPlay, a);
      const [act, amt] = a === 0 ? p3Bot.act(tPlay, a, trPlay) : tagOpp.act(tPlay, a, trPlay);
      trPlay.recordAction(seat.playerId, tPlay.street, act, { ...ctx, betAmount: amt });
      tPlay.applyAction(a, act, amt);
    }
    assert.equal(tPlay.seats[0]!.stack + tPlay.seats[1]!.stack, 4000);
  }
});

test("Phase-4 Native C++ kernel matches TS evaluator bit-exactly and solves River/Turn/Flop with Safe Gadget", () => {
  const addon = loadNativeDcfrAddon();
  assert.ok(addon, "Expected compiled native C++ DCFR N-API addon");
  const rng = new Rng(202607);
  const deck = Array.from({ length: 52 }, (_, i) => i);
  for (let t = 0; t < 2000; t++) {
    for (let i = 0; i < 7; i++) {
      const j = rng.nextInt(i, 51);
      const tmp = deck[i];
      deck[i] = deck[j];
      deck[j] = tmp;
    }
    const hand = deck.slice(0, 7);
    assert.equal(addon.evalHand(Int32Array.from(hand)), evaluateHand(hand));
  }

  const riverNet = loadRiverValueNetCached();
  const turnNet = loadTurnValueNetCached();
  assert.ok(riverNet, "Expected Phase-4 RiverValueNet checkpoint");
  assert.ok(turnNet, "Expected Phase-4 TurnValueNet checkpoint");

  const makePostflopTable = (targetStreet: Street): PokerTable => {
    const tbl = new PokerTable({
      maxSeats: 2,
      smallBlind: 10,
      bigBlind: 20,
      startingStack: 2000,
      rng: new Rng(54321)
    });
    tbl.seatPlayer("opp", "Opp", { preferredSeat: 0 });
    tbl.seatPlayer("hero", "Hero", { preferredSeat: 1 });
    tbl.startHand();
    while (tbl.street !== targetStreet && tbl.actionSeat >= 0) {
      const s = tbl.actionSeat;
      const legal = tbl.getLegalActions(s);
      if (tbl.street === Street.PREFLOP && tbl.raisesThisStreet === 0 && legal.canRaise) {
        tbl.applyAction(s, "raise", Math.min(legal.maxRaiseTo, 50));
      } else if (legal.canCheck) {
        tbl.applyAction(s, "check", 0);
      } else {
        tbl.applyAction(s, "call", 0);
      }
    }
    const s0 = tbl.actionSeat;
    const l0 = tbl.getLegalActions(s0);
    if (l0.canRaise) {
      tbl.applyAction(s0, "raise", Math.min(l0.maxRaiseTo, Math.max(l0.minRaiseTo, Math.trunc(tbl.pot * 0.6))));
    }
    return tbl;
  };

  // River parity: Native C++ vs pure JS fallback
  const rTable = makePostflopTable(Street.RIVER);
  const rSeat = rTable.actionSeat;
  const rNative = solveHeadsUpSubgame(rTable, rSeat, undefined, new Rng(9), {
    riverIterations: 32,
    useSafeGadget: false,
    multiContWeight: 0
  });
  const rJs = solveHeadsUpSubgame(rTable, rSeat, undefined, new Rng(9), {
    riverIterations: 32,
    useSafeGadget: false,
    multiContWeight: 0,
    forceJsFallback: true
  });
  assert.ok(rNative && rJs);
  for (let i = 0; i < rNative.actions.length; i++) {
    assert.ok(
      Math.abs(rNative.actions[i].evBb - rJs.actions[i].evBb) < 1e-4,
      `River EV mismatch: ${rNative.actions[i].evBb} vs ${rJs.actions[i].evBb}`
    );
  }

  // Turn + Safe Gadget & Flop + TurnValueNet sanity
  const tTable = makePostflopTable(Street.TURN);
  const tSol = solveHeadsUpSubgame(tTable, tTable.actionSeat, undefined, new Rng(9), {
    enableTurn: true,
    turnIterations: 10,
    turnRunoutSamples: 12,
    useSafeGadget: true,
    multiContWeight: 0.1
  });
  assert.ok(tSol && tSol.actions.length >= 2);
  for (const a of tSol.actions) assert.ok(Number.isFinite(a.evBb) && Number.isFinite(a.prob));

  const fTable = makePostflopTable(Street.FLOP);
  const fSol = solveHeadsUpSubgame(fTable, fTable.actionSeat, undefined, new Rng(9), {
    enableFlop: true,
    flopIterations: 8,
    flopRunoutSamples: 8,
    useTurnValueNet: true,
    useSafeGadget: true
  });
  assert.ok(fSol && fSol.actions.length >= 2);
  for (const a of fSol.actions) assert.ok(Number.isFinite(a.evBb) && Number.isFinite(a.prob));
});

test("Phase-4 169-class PreflopTable has valid GTO frequencies and canonical ordering", () => {
  const tbl = loadPreflopTableCached();
  assert.ok(tbl, "Expected trained checkpoints/preflop_mccfr.json");
  const aaIdx = canonicalHandIndex(cardFromStr("As"), cardFromStr("Ah"));
  const trashIdx = canonicalHandIndex(cardFromStr("7s"), cardFromStr("2d"));
  assert.notEqual(aaIdx, trashIdx);

  const huOpen = tbl.data.spots["HU_deep_SB_OPEN"];
  assert.ok(huOpen, "Expected HU_deep_SB_OPEN spot");
  const m = huOpen.actions.length;
  const foldIdx = huOpen.actions.indexOf("fold");
  assert.ok(foldIdx >= 0);

  let aaSum = 0;
  let trashSum = 0;
  for (let a = 0; a < m; a++) {
    aaSum += huOpen.probs[aaIdx * m + a];
    trashSum += huOpen.probs[trashIdx * m + a];
  }
  assert.ok(Math.abs(aaSum - 1) < 0.01);
  assert.ok(Math.abs(trashSum - 1) < 0.01);
  assert.ok(huOpen.probs[aaIdx * m + foldIdx] < 0.05, "AA should almost never fold preflop");
  assert.ok(huOpen.probs[trashIdx * m + foldIdx] > 0.5, "72o should mostly fold HU deep");

  // 6-Max BTN should open wider than EP
  const epOpen = tbl.data.spots["6M_deep_EP_OPEN"];
  const btnOpen = tbl.data.spots["6M_deep_BTN_OPEN"];
  assert.ok(epOpen && btnOpen);
  const avgFold = (spot: typeof epOpen) => {
    const fi = spot.actions.indexOf("fold");
    const sm = spot.actions.length;
    let sum = 0;
    for (let h = 0; h < 169; h++) sum += spot.probs[h * sm + fi];
    return sum / 169;
  };
  assert.ok(avgFold(epOpen) > avgFold(btnOpen) + 0.15, "EP should fold significantly more than BTN");
});

test("Client poker hand rankings catalog and live evaluator cover all 10 ranks plus preflop", () => {
  assert.equal(POKER_HAND_RANKINGS.length, 10);
  assert.equal(POKER_HAND_RANKINGS[0].rank, 1);
  assert.equal(POKER_HAND_RANKINGS[0].name, "Royal Flush");
  assert.equal(POKER_HAND_RANKINGS[9].rank, 10);
  assert.equal(POKER_HAND_RANKINGS[9].name, "High Card");

  // Preflop
  const prePair = evaluateCurrentPlayerHand(["As", "Ah"], []);
  assert.equal(prePair?.rank, 9);
  assert.equal(prePair?.isPreflop, true);

  const preHigh = evaluateCurrentPlayerHand(["Ks", "Qd"], []);
  assert.equal(preHigh?.rank, 10);
  assert.equal(preHigh?.isPreflop, true);

  // All 10 postflop ranks
  assert.equal(evaluateCurrentPlayerHand(["Ad", "Kd"], ["Qd", "Jd", "Td", "2c", "3s"])?.rank, 1);
  assert.equal(evaluateCurrentPlayerHand(["Js", "Ts"], ["9s", "8s", "7s", "2d", "Kc"])?.rank, 2);
  assert.equal(evaluateCurrentPlayerHand(["9h", "9c"], ["9d", "9s", "Kh", "2c", "4d"])?.rank, 3);
  assert.equal(evaluateCurrentPlayerHand(["Ah", "Ac"], ["Ad", "3s", "3h", "7c", "2d"])?.rank, 4);
  assert.equal(evaluateCurrentPlayerHand(["Kc", "Tc"], ["8c", "7c", "5c", "2d", "9h"])?.rank, 5);
  assert.equal(evaluateCurrentPlayerHand(["Th", "9c"], ["8d", "7s", "6h", "2c", "Kd"])?.rank, 6);
  // Wheel straight A-2-3-4-5
  assert.equal(evaluateCurrentPlayerHand(["As", "2d"], ["3c", "4h", "5s", "Kd", "9c"])?.rank, 6);
  assert.equal(evaluateCurrentPlayerHand(["7h", "7d"], ["7c", "Qs", "3h", "2d", "9s"])?.rank, 7);
  assert.equal(evaluateCurrentPlayerHand(["Jh", "Jc"], ["5d", "5s", "7h", "2c", "Kd"])?.rank, 8);
  assert.equal(evaluateCurrentPlayerHand(["Ah", "Ac"], ["Kd", "Js", "7h", "2c", "4d"])?.rank, 9);
  assert.equal(evaluateCurrentPlayerHand(["Kh", "Qc"], ["8d", "7s", "2h", "4c", "9d"])?.rank, 10);
});

test("Per-hand/seat CRN determinism across 6-max rotations and pairedDiffStats safety", () => {
  assert.deepEqual(pairedDiffStats([]), { meanBbPer100: 0, seBbPer100: 0 });
  assert.deepEqual(pairedDiffStats([2.5]), { meanBbPer100: 250, seBbPer100: 0 });
  const two = pairedDiffStats([3.0, 1.0], [1.0, 1.0]);
  assert.ok(Math.abs(two.meanBbPer100 - 100) < 1e-9);
  assert.ok(Math.abs(two.seBbPer100 - 100) < 1e-9);

  const seed = 202608;
  const runDeal = (rot: number): number[] => {
    const table = new PokerTable({
      maxSeats: 6,
      smallBlind: 10,
      bigBlind: 20,
      startingStack: 2000,
      rng: new Rng(seed)
    });
    const bots = Array.from({ length: 6 }, (_, i) => new TAGBot(16, seed + rot * 100 + i));
    for (let i = 0; i < 6; i++) {
      table.seatPlayer(`p${i}`, `p${i}`, { stack: 2000, isBot: true });
    }
    const tracker = new OpponentTracker();
    const stacks: number[] = [];
    for (let h = 0; h < 6; h++) {
      for (let s = 0; s < 6; s++) {
        bots[s].reseedForHand(mixSeed(seed, h, s));
      }
      for (const s of table.seats) {
        if (s) s.stack = 2000;
      }
      table.startHand();
      let guard = 0;
      while (table.street !== Street.SHOWDOWN && table.street !== Street.WAITING && guard < 80) {
        const idx = table.actionSeat;
        if (idx < 0) break;
        const [action, amount] = bots[idx].act(table, idx, tracker);
        table.applyAction(idx, action, amount);
        guard += 1;
      }
      stacks.push(table.seats[0]!.stack);
    }
    return stacks;
  };

  assert.deepEqual(runDeal(0), runDeal(3));
});

test("solveMinimaxPortfolio preserves raw negative payoff ordering", () => {
  const solved = solveMinimaxPortfolio(
    [
      [-300, -50],
      [-95, -80]
    ],
    2000
  );
  assert.ok(
    solved.weights[1] > solved.weights[0],
    `Expected safer row [-95, -80] to dominate [-300, -50], got ${solved.weights}`
  );
});

