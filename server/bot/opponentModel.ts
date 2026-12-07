import { PokerTable, Street } from "../engine/game";

export interface OpponentStats {
  handsSeen: number;
  vpipHands: number;
  pfrHands: number;
  aggrActions: number;
  passiveActions: number;
  stealOpps: number;
  stealAttempts: number;
  threeBetOpps: number;
  threeBetHands: number;
  faced3Bet: number;
  foldTo3Bet: number;
  cbetOpps: number;
  cbetHands: number;
  fourBetOpps: number;
  fourBetHands: number;
  postflopRaiseOpps: number;
  postflopRaises: number;
  checkRaiseOpps: number;
  checkRaises: number;
  lateStreetRaiseOpps: number;
  lateStreetRaises: number;
  preflopShoveHands: number;
  largeOpenOpps: number;
  largeOpenHands: number;
  postflopBigBetOpps: number;
  postflopBigBets: number;
  donkOpps: number;
  donkBets: number;
  isoLimpOpps: number;
  isoLimpHands: number;
  largeIsoLimpHands: number;
  riverBigBetOpps: number;
  riverBigBets: number;
  facedPostRaise: number;
  foldToPostRaise: number;
}

export interface TableTendencies {
  avgVpip: number;
  avgPfr: number;
  avgAggression: number;
  sampleConfidence: number;
}

export interface OpponentProfile {
  playerId: string;
  handsSeen: number;
  vpip: number;
  pfr: number;
  af: number;
  stealPct: number;
  threeBetPct: number;
  foldTo3BetPct: number;
  cbetPct: number;
  confidence: number;
  threeBetConfidence: number;
  foldTo3BetConfidence: number;
  fourBetPct: number;
  fourBetConfidence: number;
  postflopRaisePct: number;
  postflopRaiseConfidence: number;
  checkRaisePct: number;
  checkRaiseConfidence: number;
  lateRaisePct: number;
  lateRaiseConfidence: number;
  preflopShovePct: number;
  preflopShoveConfidence: number;
  largeOpenPct: number;
  largeOpenConfidence: number;
  postflopBigBetPct: number;
  postflopBigBetConfidence: number;
  donkBetPct: number;
  donkBetConfidence: number;
  isoLimpPct: number;
  largeIsoLimpPct: number;
  isoLimpConfidence: number;
  riverBigBetPct: number;
  riverBigBetConfidence: number;
  foldToPostRaisePct: number;
  foldToPostRaiseConfidence: number;
}

export interface ActionRecordContext {
  table?: PokerTable;
  seatIdx?: number;
  raisesBefore?: number;
  currentBetBefore?: number;
  stackBefore?: number;
  betBefore?: number;
  potBefore?: number;
  bigBlind?: number;
  betAmount?: number;
  isStealSeat?: boolean;
  isPfa?: boolean;
  isFacingLimp?: boolean;
}

export class OpponentTracker {
  private stats = new Map<string, OpponentStats>();
  private handVpip = new Set<string>();
  private handPfr = new Set<string>();
  private handPreflopShove = new Set<string>();
  private handLargeOpenOpp = new Set<string>();
  private handIsoLimpOpp = new Set<string>();
  private handFaced3Bet = new Set<string>();
  private handStealOpp = new Set<string>();
  private handThreeBetOpp = new Set<string>();
  private handFourBetOpp = new Set<string>();
  private handCbetOpp = new Set<string>();
  private handCheckedStreet = new Set<string>();
  private lastHandNumber = -1;

  private applyDecay(st: OpponentStats): void {
    const d = 0.992;
    st.handsSeen *= d;
    st.vpipHands *= d;
    st.pfrHands *= d;
    st.aggrActions *= d;
    st.passiveActions *= d;
    st.stealOpps *= d;
    st.stealAttempts *= d;
    st.threeBetOpps *= d;
    st.threeBetHands *= d;
    st.faced3Bet *= d;
    st.foldTo3Bet *= d;
    st.cbetOpps *= d;
    st.cbetHands *= d;
    st.fourBetOpps *= d;
    st.fourBetHands *= d;
    st.postflopRaiseOpps *= d;
    st.postflopRaises *= d;
    st.checkRaiseOpps *= d;
    st.checkRaises *= d;
    st.lateStreetRaiseOpps *= d;
    st.lateStreetRaises *= d;
    st.preflopShoveHands *= d;
    st.largeOpenOpps *= d;
    st.largeOpenHands *= d;
    st.postflopBigBetOpps *= d;
    st.postflopBigBets *= d;
    st.donkOpps *= d;
    st.donkBets *= d;
    st.isoLimpOpps *= d;
    st.isoLimpHands *= d;
    st.largeIsoLimpHands *= d;
    st.riverBigBetOpps *= d;
    st.riverBigBets *= d;
    st.facedPostRaise *= d;
    st.foldToPostRaise *= d;
  }

  onHandStart(table: PokerTable): void {
    if (table.handNumber === this.lastHandNumber) return;
    this.lastHandNumber = table.handNumber;
    this.handVpip.clear();
    this.handPfr.clear();
    this.handPreflopShove.clear();
    this.handLargeOpenOpp.clear();
    this.handIsoLimpOpp.clear();
    this.handFaced3Bet.clear();
    this.handStealOpp.clear();
    this.handThreeBetOpp.clear();
    this.handFourBetOpp.clear();
    this.handCbetOpp.clear();
    this.handCheckedStreet.clear();
    for (const s of table.seats) {
      if (s && s.inHand) {
        const st = this.ensure(s.playerId);
        if (st.handsSeen >= 140) {
          this.applyDecay(st);
        }
        st.handsSeen += 1;
      }
    }
  }

  captureContext(table: PokerTable, seatIdx: number): ActionRecordContext {
    const seat = table.seats[seatIdx];
    const isFacingLimp =
      table.street === Street.PREFLOP &&
      table.raisesThisStreet === 0 &&
      seatIdx === table.bbSeat &&
      seat !== null &&
      seat.betThisStreet === table.currentBet &&
      table.actionHistory.some(([st, , a]) => st === Street.PREFLOP && a === "call");
    return {
      table,
      seatIdx,
      raisesBefore: table.raisesThisStreet,
      currentBetBefore: table.currentBet,
      stackBefore: seat ? seat.stack : undefined,
      betBefore: seat ? seat.betThisStreet : undefined,
      potBefore: table.pot,
      bigBlind: table.bigBlind,
      isStealSeat: this.isStealSeat(table, seatIdx),
      isPfa: table.preflopAggressorSeat === seatIdx,
      isFacingLimp
    };
  }

  private isStealSeat(table: PokerTable, seatIdx: number): boolean {
    if (seatIdx === table.dealerSeat || seatIdx === table.sbSeat) return true;
    const active = table.seats
      .filter((s) => s !== null && s.inHand && !s.folded)
      .map((s) => s!.seatIdx);
    if (active.length <= 3) return seatIdx !== table.bbSeat;
    const order = active.sort(
      (a, b) =>
        ((a - table.dealerSeat - 1 + table.maxSeats * 2) % table.maxSeats) -
        ((b - table.dealerSeat - 1 + table.maxSeats * 2) % table.maxSeats)
    );
    const idx = order.indexOf(seatIdx);
    return idx >= order.length - 2;
  }

  private resolveTargetBet(
    street: Street,
    act: string,
    ctx?: ActionRecordContext
  ): number {
    if (ctx?.betAmount !== undefined) return ctx.betAmount;
    const table = ctx?.table;
    const seatIdx = ctx?.seatIdx;
    if (!table || seatIdx === undefined) return 0;
    for (let i = table.actionHistory.length - 1; i >= 0; i--) {
      const [st, sIdx, a, amt] = table.actionHistory[i];
      if (st === street && sIdx === seatIdx && a === act) {
        return amt;
      }
      if (st !== street) break;
    }
    return 0;
  }

  recordAction(
    playerId: string,
    street: Street,
    action: string,
    ctx?: ActionRecordContext
  ): void {
    const st = this.ensure(playerId);
    const act = action.toLowerCase();
    const isAgg = act === "raise" || act === "bet";
    const table = ctx?.table;
    const seatIdx = ctx?.seatIdx;
    const raisesBefore = ctx?.raisesBefore ?? (table ? table.raisesThisStreet : undefined);
    const currentBetBefore = ctx?.currentBetBefore ?? (table ? table.currentBet : undefined);
    const stackBefore = ctx?.stackBefore;
    const betBefore = ctx?.betBefore ?? 0;
    const potBefore = ctx?.potBefore ?? (table ? table.pot : 0);
    const bb = Math.max(1, ctx?.bigBlind ?? (table ? table.bigBlind : 20));
    const targetBet = isAgg ? this.resolveTargetBet(street, act, ctx) : 0;
    const putIn = isAgg ? Math.max(0, targetBet - betBefore) : 0;
    const isStealSeat =
      ctx?.isStealSeat ?? (table && seatIdx !== undefined ? this.isStealSeat(table, seatIdx) : false);
    const isPfa =
      ctx?.isPfa ?? (table && seatIdx !== undefined ? table.preflopAggressorSeat === seatIdx : false);
    const isFacingLimp = ctx?.isFacingLimp ?? false;

    if (street === Street.PREFLOP) {
      const isDeepPreShove =
        isAgg &&
        targetBet > 0 &&
        (targetBet >= bb * 22 ||
          (stackBefore !== undefined && stackBefore > 0 && putIn >= stackBefore * 0.65));
      const isLargeOpen =
        isAgg &&
        !isDeepPreShove &&
        raisesBefore === 0 &&
        targetBet >= bb * 4.0;

      if (raisesBefore !== undefined) {
        if (raisesBefore === 0 && !this.handLargeOpenOpp.has(playerId)) {
          this.handLargeOpenOpp.add(playerId);
          st.largeOpenOpps += 1;
          if (isLargeOpen) st.largeOpenHands += 1;
        }
        if (isFacingLimp && !this.handIsoLimpOpp.has(playerId)) {
          this.handIsoLimpOpp.add(playerId);
          st.isoLimpOpps += 1;
          if (isAgg) st.isoLimpHands += 1;
          if (isAgg && targetBet >= bb * 4.0) st.largeIsoLimpHands += 1;
        }
        if (raisesBefore === 0 && isStealSeat && !this.handStealOpp.has(playerId)) {
          this.handStealOpp.add(playerId);
          st.stealOpps += 1;
          if (isAgg) st.stealAttempts += 1;
        }
        if (raisesBefore === 1 && !this.handThreeBetOpp.has(playerId)) {
          this.handThreeBetOpp.add(playerId);
          st.threeBetOpps += 1;
          if (isAgg) st.threeBetHands += 1;
        }
        if (raisesBefore === 2 && !this.handFourBetOpp.has(playerId)) {
          this.handFourBetOpp.add(playerId);
          st.fourBetOpps += 1;
          if (isAgg) st.fourBetHands += 1;
        }
        if (
          raisesBefore >= 2 &&
          this.handPfr.has(playerId) &&
          !this.handFaced3Bet.has(playerId)
        ) {
          this.handFaced3Bet.add(playerId);
          st.faced3Bet += 1;
          if (act === "fold") st.foldTo3Bet += 1;
        }
      }

      if ((act === "call" || isAgg) && !this.handVpip.has(playerId)) {
        this.handVpip.add(playerId);
        st.vpipHands += 1;
      }
      if (isAgg && !this.handPfr.has(playerId)) {
        this.handPfr.add(playerId);
        st.pfrHands += 1;
      }
      if (isDeepPreShove && !this.handPreflopShove.has(playerId)) {
        this.handPreflopShove.add(playerId);
        st.preflopShoveHands += 1;
      }
    } else {
      if (act === "check") {
        this.handCheckedStreet.add(`${street}:${playerId}`);
      }
      st.postflopBigBetOpps += 1;
      if (
        isAgg &&
        ((stackBefore !== undefined && stackBefore > 0 && putIn >= stackBefore * 0.6) ||
          (potBefore > 0 && putIn >= potBefore * 1.25))
      ) {
        st.postflopBigBets += 1;
      }
      if (street === Street.RIVER) {
        st.riverBigBetOpps += 1;
        if (
          isAgg &&
          ((stackBefore !== undefined && stackBefore > 0 && putIn >= stackBefore * 0.55) ||
            (potBefore > 0 && putIn >= potBefore * 1.1))
        ) {
          st.riverBigBets += 1;
        }
      }
      if (currentBetBefore === 0 && !isPfa) {
        st.donkOpps += 1;
        if (isAgg) st.donkBets += 1;
      }
      if (
        street === Street.FLOP &&
        isPfa &&
        currentBetBefore === 0 &&
        !this.handCbetOpp.has(playerId)
      ) {
        this.handCbetOpp.add(playerId);
        st.cbetOpps += 1;
        if (isAgg) st.cbetHands += 1;
      }
      if (currentBetBefore !== undefined && currentBetBefore > 0) {
        st.postflopRaiseOpps += 1;
        if (isAgg) st.postflopRaises += 1;
        if (raisesBefore !== undefined && raisesBefore >= 2) {
          st.facedPostRaise += 1;
          if (act === "fold") st.foldToPostRaise += 1;
        }
        if (this.handCheckedStreet.has(`${street}:${playerId}`)) {
          st.checkRaiseOpps += 1;
          if (isAgg) st.checkRaises += 1;
        }
        if (street === Street.TURN || street === Street.RIVER) {
          st.lateStreetRaiseOpps += 1;
          if (isAgg) st.lateStreetRaises += 1;
        }
      }
    }

    if (isAgg) {
      st.aggrActions += 1;
    } else if (act === "call") {
      st.passiveActions += 1;
    }
  }

  getOpponentProfile(playerId: string): OpponentProfile {
    const st = this.stats.get(playerId);
    if (!st || st.handsSeen === 0) {
      return {
        playerId,
        handsSeen: 0,
        vpip: 0.28,
        pfr: 0.18,
        af: 1.2,
        stealPct: 0.35,
        threeBetPct: 0.09,
        foldTo3BetPct: 0.52,
        cbetPct: 0.62,
        confidence: 0,
        threeBetConfidence: 0,
        foldTo3BetConfidence: 0,
        fourBetPct: 0.08,
        fourBetConfidence: 0,
        postflopRaisePct: 0.12,
        postflopRaiseConfidence: 0,
        checkRaisePct: 0.1,
        checkRaiseConfidence: 0,
        lateRaisePct: 0.1,
        lateRaiseConfidence: 0,
        preflopShovePct: 0.08,
        preflopShoveConfidence: 0,
        largeOpenPct: 0.08,
        largeOpenConfidence: 0,
        postflopBigBetPct: 0.1,
        postflopBigBetConfidence: 0,
        donkBetPct: 0.12,
        donkBetConfidence: 0,
        isoLimpPct: 0.45,
        largeIsoLimpPct: 0.08,
        isoLimpConfidence: 0,
        riverBigBetPct: 0.14,
        riverBigBetConfidence: 0,
        foldToPostRaisePct: 0.5,
        foldToPostRaiseConfidence: 0
      };
    }

    const vpip = (st.vpipHands + 4 * 0.28) / (st.handsSeen + 4);
    const pfr = (st.pfrHands + 4 * 0.18) / (st.handsSeen + 4);
    const af = (st.aggrActions + 2.4) / (st.passiveActions + 2.0);
    const stealPct = (st.stealAttempts + 3 * 0.35) / (st.stealOpps + 3);
    const threeBetPct = (st.threeBetHands + 3 * 0.09) / (st.threeBetOpps + 3);
    const foldTo3BetPct = (st.foldTo3Bet + 3 * 0.52) / (st.faced3Bet + 3);
    const cbetPct = (st.cbetHands + 3 * 0.62) / (st.cbetOpps + 3);
    const fourBetPct = (st.fourBetHands + 1.5 * 0.08) / (st.fourBetOpps + 1.5);
    const postflopRaisePct = (st.postflopRaises + 4 * 0.12) / (st.postflopRaiseOpps + 4);
    const checkRaisePct = (st.checkRaises + 3 * 0.1) / (st.checkRaiseOpps + 3);
    const lateRaisePct = (st.lateStreetRaises + 3 * 0.1) / (st.lateStreetRaiseOpps + 3);
    const preflopShovePct = (st.preflopShoveHands + 3 * 0.08) / (st.handsSeen + 3);
    const largeOpenPct = (st.largeOpenHands + 3 * 0.08) / (st.largeOpenOpps + 3);
    const postflopBigBetPct = (st.postflopBigBets + 4 * 0.1) / (st.postflopBigBetOpps + 4);
    const donkBetPct = (st.donkBets + 4 * 0.12) / (st.donkOpps + 4);
    const isoLimpPct = (st.isoLimpHands + 2 * 0.45) / (st.isoLimpOpps + 2);
    const largeIsoLimpPct = (st.largeIsoLimpHands + 2 * 0.08) / (st.isoLimpOpps + 2);
    const riverBigBetPct = (st.riverBigBets + 2 * 0.14) / (st.riverBigBetOpps + 2);
    const foldToPostRaisePct = (st.foldToPostRaise + 3 * 0.5) / (st.facedPostRaise + 3);

    return {
      playerId,
      handsSeen: Math.round(st.handsSeen),
      vpip,
      pfr,
      af,
      stealPct,
      threeBetPct,
      foldTo3BetPct,
      cbetPct,
      confidence: Math.min(1, st.handsSeen / 10),
      threeBetConfidence: Math.min(1, st.threeBetOpps / 5),
      foldTo3BetConfidence: Math.min(1, st.faced3Bet / 4),
      fourBetPct,
      fourBetConfidence: Math.min(1, st.fourBetOpps / 4),
      postflopRaisePct,
      postflopRaiseConfidence: Math.min(1, st.postflopRaiseOpps / 5),
      checkRaisePct,
      checkRaiseConfidence: Math.min(1, st.checkRaiseOpps / 4),
      lateRaisePct,
      lateRaiseConfidence: Math.min(1, st.lateStreetRaiseOpps / 4),
      preflopShovePct,
      preflopShoveConfidence: Math.min(1, st.handsSeen / 15),
      largeOpenPct,
      largeOpenConfidence: Math.min(1, st.largeOpenOpps / 6),
      postflopBigBetPct,
      postflopBigBetConfidence: Math.min(1, st.postflopBigBetOpps / 8),
      donkBetPct,
      donkBetConfidence: Math.min(1, st.donkOpps / 6),
      isoLimpPct,
      largeIsoLimpPct,
      isoLimpConfidence: Math.min(1, st.isoLimpOpps / 8),
      riverBigBetPct,
      riverBigBetConfidence: Math.min(1, st.riverBigBetOpps / 5),
      foldToPostRaisePct,
      foldToPostRaiseConfidence: Math.min(1, st.facedPostRaise / 5)
    };
  }

  getAggressorProfile(table: PokerTable, selfSeatIdx: number): OpponentProfile | null {
    for (let i = table.actionHistory.length - 1; i >= 0; i--) {
      const [st, sIdx, act] = table.actionHistory[i];
      if (st === table.street && sIdx !== selfSeatIdx && (act === "raise" || act === "bet")) {
        const seat = table.seats[sIdx];
        if (seat && seat.inHand && !seat.folded) {
          return this.getOpponentProfile(seat.playerId);
        }
      }
    }
    if (
      table.preflopAggressorSeat >= 0 &&
      table.preflopAggressorSeat !== selfSeatIdx
    ) {
      const pfa = table.seats[table.preflopAggressorSeat];
      if (pfa && pfa.inHand && !pfa.folded) {
        return this.getOpponentProfile(pfa.playerId);
      }
    }
    let bestOppId: string | null = null;
    let bestHands = -1;
    for (const s of table.seats) {
      if (!s || s.seatIdx === selfSeatIdx || !s.inHand || s.folded) continue;
      const st = this.stats.get(s.playerId);
      const seen = st ? st.handsSeen : 0;
      if (seen > bestHands) {
        bestHands = seen;
        bestOppId = s.playerId;
      }
    }
    return bestOppId ? this.getOpponentProfile(bestOppId) : null;
  }

  getActiveOpponentTendencies(table: PokerTable, selfSeatIdx: number): TableTendencies {
    let totalWeight = 0;
    let vpipSum = 0;
    let pfrSum = 0;
    let aggrSum = 0;

    for (const s of table.seats) {
      if (!s || s.seatIdx === selfSeatIdx || !s.inHand || s.folded) continue;
      const st = this.stats.get(s.playerId);
      if (!st || st.handsSeen < 3) continue;
      const w = Math.min(20, st.handsSeen);
      totalWeight += w;
      vpipSum += w * (st.vpipHands / st.handsSeen);
      pfrSum += w * (st.pfrHands / st.handsSeen);
      const af = (st.aggrActions + 1) / (st.passiveActions + 1);
      aggrSum += w * af;
    }

    if (totalWeight === 0) {
      return { avgVpip: 0.3, avgPfr: 0.18, avgAggression: 1.2, sampleConfidence: 0 };
    }

    return {
      avgVpip: vpipSum / totalWeight,
      avgPfr: pfrSum / totalWeight,
      avgAggression: aggrSum / totalWeight,
      sampleConfidence: Math.min(1, totalWeight / 16)
    };
  }

  getPlayerHud(playerId: string): { hands: number; vpip: number; pfr: number; af: number } {
    const st = this.stats.get(playerId);
    if (!st || st.handsSeen === 0) {
      return { hands: 0, vpip: 0, pfr: 0, af: 0 };
    }
    return {
      hands: Math.round(st.handsSeen),
      vpip: Math.round((st.vpipHands / st.handsSeen) * 100),
      pfr: Math.round((st.pfrHands / st.handsSeen) * 100),
      af: Math.round(((st.aggrActions + 0.5) / (st.passiveActions + 0.5)) * 10) / 10
    };
  }

  private ensure(playerId: string): OpponentStats {
    let st = this.stats.get(playerId);
    if (!st) {
      st = {
        handsSeen: 0,
        vpipHands: 0,
        pfrHands: 0,
        aggrActions: 0,
        passiveActions: 0,
        stealOpps: 0,
        stealAttempts: 0,
        threeBetOpps: 0,
        threeBetHands: 0,
        faced3Bet: 0,
        foldTo3Bet: 0,
        cbetOpps: 0,
        cbetHands: 0,
        fourBetOpps: 0,
        fourBetHands: 0,
        postflopRaiseOpps: 0,
        postflopRaises: 0,
        checkRaiseOpps: 0,
        checkRaises: 0,
        lateStreetRaiseOpps: 0,
        lateStreetRaises: 0,
        preflopShoveHands: 0,
        largeOpenOpps: 0,
        largeOpenHands: 0,
        postflopBigBetOpps: 0,
        postflopBigBets: 0,
        donkOpps: 0,
        donkBets: 0,
        isoLimpOpps: 0,
        isoLimpHands: 0,
        largeIsoLimpHands: 0,
        riverBigBetOpps: 0,
        riverBigBets: 0,
        facedPostRaise: 0,
        foldToPostRaise: 0
      };
      this.stats.set(playerId, st);
    }
    return st;
  }
}
