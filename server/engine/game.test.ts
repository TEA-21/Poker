import test from "node:test";
import assert from "node:assert/strict";
import { cardFromStr, describeHand, evaluateHand } from "./cards";
import { PokerTable, Street } from "./game";
import { Rng } from "./rng";
import { CFRBot } from "../bot/cfrBot";
import { LAGBot, RandomBot, TAGBot } from "../bot/heuristicBot";
import {
  analyzeDrawAndTexture,
  estimateEquity,
  evaluateHeroHandState,
  legalAbstractIndices
} from "../bot/abstraction";
import { OpponentTracker } from "../bot/opponentModel";
import { DCFRTrainer } from "../bot/trainer";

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

