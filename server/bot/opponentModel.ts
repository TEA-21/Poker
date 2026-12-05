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
}

export interface ActionRecordContext {
  table?: PokerTable;
  seatIdx?: number;
  raisesBefore?: number;
  currentBetBefore?: number;
  isStealSeat?: boolean;
  isPfa?: boolean;
}

export class OpponentTracker {
  private stats = new Map<string, OpponentStats>();
  private handVpip = new Set<string>();
  private handPfr = new Set<string>();
  private handFaced3Bet = new Set<string>();
  private handStealOpp = new Set<string>();
  private handThreeBetOpp = new Set<string>();
  private handCbetOpp = new Set<string>();
  private lastHandNumber = -1;

  onHandStart(table: PokerTable): void {
    if (table.handNumber === this.lastHandNumber) return;
    this.lastHandNumber = table.handNumber;
    this.handVpip.clear();
    this.handPfr.clear();
    this.handFaced3Bet.clear();
    this.handStealOpp.clear();
    this.handThreeBetOpp.clear();
    this.handCbetOpp.clear();
    for (const s of table.seats) {
      if (s && s.inHand) {
        const st = this.ensure(s.playerId);
        st.handsSeen += 1;
      }
    }
  }

  captureContext(table: PokerTable, seatIdx: number): ActionRecordContext {
    return {
      raisesBefore: table.raisesThisStreet,
      currentBetBefore: table.currentBet,
      isStealSeat: this.isStealSeat(table, seatIdx),
      isPfa: table.preflopAggressorSeat === seatIdx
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
    const isStealSeat =
      ctx?.isStealSeat ?? (table && seatIdx !== undefined ? this.isStealSeat(table, seatIdx) : false);
    const isPfa =
      ctx?.isPfa ?? (table && seatIdx !== undefined ? table.preflopAggressorSeat === seatIdx : false);

    if (street === Street.PREFLOP) {
      if (raisesBefore !== undefined) {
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
    } else if (
      street === Street.FLOP &&
      isPfa &&
      currentBetBefore === 0 &&
      !this.handCbetOpp.has(playerId)
    ) {
      this.handCbetOpp.add(playerId);
      st.cbetOpps += 1;
      if (isAgg) st.cbetHands += 1;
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
        foldTo3BetConfidence: 0
      };
    }

    const vpip = (st.vpipHands + 4 * 0.28) / (st.handsSeen + 4);
    const pfr = (st.pfrHands + 4 * 0.18) / (st.handsSeen + 4);
    const af = (st.aggrActions + 2.4) / (st.passiveActions + 2.0);
    const stealPct = (st.stealAttempts + 3 * 0.35) / (st.stealOpps + 3);
    const threeBetPct = (st.threeBetHands + 3 * 0.09) / (st.threeBetOpps + 3);
    const foldTo3BetPct = (st.foldTo3Bet + 3 * 0.52) / (st.faced3Bet + 3);
    const cbetPct = (st.cbetHands + 3 * 0.62) / (st.cbetOpps + 3);

    return {
      playerId,
      handsSeen: st.handsSeen,
      vpip,
      pfr,
      af,
      stealPct,
      threeBetPct,
      foldTo3BetPct,
      cbetPct,
      confidence: Math.min(1, st.handsSeen / 10),
      threeBetConfidence: Math.min(1, st.threeBetOpps / 5),
      foldTo3BetConfidence: Math.min(1, st.faced3Bet / 4)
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
    return null;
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
      hands: st.handsSeen,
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
        cbetHands: 0
      };
      this.stats.set(playerId, st);
    }
    return st;
  }
}
