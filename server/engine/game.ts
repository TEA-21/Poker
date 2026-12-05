import { Deck, cardToStr, describeHand, rankPluralName } from "./cards";
import { Rng } from "./rng";

export enum Street {
  WAITING = "WAITING",
  PREFLOP = "PREFLOP",
  FLOP = "FLOP",
  TURN = "TURN",
  RIVER = "RIVER",
  SHOWDOWN = "SHOWDOWN"
}

export interface Seat {
  seatIdx: number;
  playerId: string;
  name: string;
  stack: number;
  totalBuyIn: number;
  isBot: boolean;
  botType: string;
  inHand: boolean;
  folded: boolean;
  allIn: boolean;
  sittingOut: boolean;
  waitingForNextHand: boolean;
  connected: boolean;
  holeCards: number[];
  betThisStreet: number;
  totalContributed: number;
  hasActed: boolean;
  lastAction: string;
}

export interface LegalActions {
  canFold: boolean;
  canCheck: boolean;
  callAmount: number;
  canRaise: boolean;
  minRaiseTo: number;
  maxRaiseTo: number;
}

export interface PotAward {
  potAmount: number;
  winnerSeats: number[];
  handName: string;
  amounts: Record<number, number>;
}

export interface ActionLogEntry {
  street: string;
  text: string;
}

export interface TableOptions {
  maxSeats?: number;
  smallBlind?: number;
  bigBlind?: number;
  startingStack?: number;
  rng?: Rng;
}

const BALANCED_SEAT_ORDER_6MAX = [0, 3, 1, 4, 2, 5];

export class PokerTable {
  public maxSeats: number;
  public smallBlind: number;
  public bigBlind: number;
  public startingStack: number;
  public rng: Rng;
  public deck: Deck;

  public seats: Array<Seat | null>;
  public street: Street = Street.WAITING;
  public handNumber = 0;
  public dealerSeat = -1;
  public sbSeat = -1;
  public bbSeat = -1;
  public actionSeat = -1;

  public communityCards: number[] = [];
  public pot = 0;
  public deadPotChips = 0;
  public currentBet = 0;
  public minRaise: number;
  public raisesThisStreet = 0;
  public preflopAggressorSeat = -1;
  public actionHistory: Array<[string, number, string, number]> = [];
  public actionLog: ActionLogEntry[] = [];
  public lastAwards: PotAward[] = [];
  public showdownRevealed = false;

  constructor(options: TableOptions = {}) {
    this.maxSeats = options.maxSeats ?? 6;
    this.smallBlind = options.smallBlind ?? 10;
    this.bigBlind = options.bigBlind ?? 20;
    this.startingStack = options.startingStack ?? 2000;
    this.rng = options.rng ?? new Rng();
    this.deck = new Deck(this.rng);
    this.seats = Array.from({ length: this.maxSeats }, () => null);
    this.minRaise = this.bigBlind;
  }

  clone(rng?: Rng): PokerTable {
    const copy = new PokerTable({
      maxSeats: this.maxSeats,
      smallBlind: this.smallBlind,
      bigBlind: this.bigBlind,
      startingStack: this.startingStack,
      rng: rng ?? new Rng()
    });
    copy.deck.cards = this.deck.cards.slice();
    copy.seats = this.seats.map((s) =>
      s
        ? {
            ...s,
            holeCards: s.holeCards.slice()
          }
        : null
    );
    copy.street = this.street;
    copy.handNumber = this.handNumber;
    copy.dealerSeat = this.dealerSeat;
    copy.sbSeat = this.sbSeat;
    copy.bbSeat = this.bbSeat;
    copy.actionSeat = this.actionSeat;
    copy.communityCards = this.communityCards.slice();
    copy.pot = this.pot;
    copy.deadPotChips = this.deadPotChips;
    copy.currentBet = this.currentBet;
    copy.minRaise = this.minRaise;
    copy.raisesThisStreet = this.raisesThisStreet;
    copy.preflopAggressorSeat = this.preflopAggressorSeat;
    copy.actionHistory = this.actionHistory.slice();
    copy.actionLog = this.actionLog.slice();
    copy.lastAwards = this.lastAwards.slice();
    copy.showdownRevealed = this.showdownRevealed;
    return copy;
  }

  seatPlayer(
    playerId: string,
    name: string,
    options?: {
      stack?: number;
      isBot?: boolean;
      botType?: string;
      preferredSeat?: number;
      balanced?: boolean;
    }
  ): number {
    for (const seat of this.seats) {
      if (seat && seat.playerId === playerId) {
        return seat.seatIdx;
      }
    }

    let targetIdx = -1;
    const preferredSeat = options?.preferredSeat;
    if (
      preferredSeat !== undefined &&
      preferredSeat >= 0 &&
      preferredSeat < this.maxSeats &&
      this.seats[preferredSeat] === null
    ) {
      targetIdx = preferredSeat;
    } else if (options?.balanced && this.maxSeats === 6) {
      for (const idx of BALANCED_SEAT_ORDER_6MAX) {
        if (this.seats[idx] === null) {
          targetIdx = idx;
          break;
        }
      }
    } else {
      for (let idx = 0; idx < this.maxSeats; idx++) {
        if (this.seats[idx] === null) {
          targetIdx = idx;
          break;
        }
      }
    }

    if (targetIdx === -1) {
      throw new Error("Table is full.");
    }

    const handRunning = this.street !== Street.WAITING && this.street !== Street.SHOWDOWN;
    const initialStack = options?.stack ?? this.startingStack;
    this.seats[targetIdx] = {
      seatIdx: targetIdx,
      playerId,
      name,
      stack: initialStack,
      totalBuyIn: initialStack,
      isBot: options?.isBot ?? false,
      botType: options?.botType ?? "cfr",
      inHand: false,
      folded: false,
      allIn: false,
      sittingOut: false,
      waitingForNextHand: handRunning,
      connected: true,
      holeCards: [],
      betThisStreet: 0,
      totalContributed: 0,
      hasActed: false,
      lastAction: ""
    };
    return targetIdx;
  }

  removePlayer(playerId: string): number | null {
    const seat = this.getSeatByPlayer(playerId);
    if (!seat) return null;

    const idx = seat.seatIdx;
    const handRunning = this.street !== Street.WAITING && this.street !== Street.SHOWDOWN;
    if (handRunning && seat.totalContributed > 0) {
      this.deadPotChips += seat.totalContributed;
    }

    if (seat.inHand && !seat.folded && handRunning) {
      if (this.actionSeat === idx) {
        this.applyAction(idx, "fold");
        this.seats[idx] = null;
        return idx;
      }
      seat.folded = true;
      seat.inHand = false;
      this.seats[idx] = null;

      const contenders = this.activeNonFolded();
      if (contenders.length === 1) {
        this.awardUncontested(contenders[0]);
      } else if (this.countCanAct() <= 1 && this.allBetsSettled()) {
        this.runOutBoard();
      }
      return idx;
    }

    this.seats[idx] = null;
    return idx;
  }

  getSeatByPlayer(playerId: string): Seat | null {
    for (const seat of this.seats) {
      if (seat && seat.playerId === playerId) {
        return seat;
      }
    }
    return null;
  }

  rebuyPlayer(playerId: string, amount?: number): number {
    const seat = this.getSeatByPlayer(playerId);
    if (!seat) {
      throw new Error("Player not seated.");
    }
    const handRunning = this.street !== Street.WAITING && this.street !== Street.SHOWDOWN;
    if (seat.inHand && handRunning) {
      throw new Error("Cannot rebuy while active in a hand.");
    }
    const target = amount ?? this.startingStack;
    if (seat.stack < target) {
      seat.totalBuyIn += target - seat.stack;
      seat.stack = target;
    } else if (amount !== undefined && amount > 0) {
      seat.totalBuyIn += amount;
      seat.stack += amount;
    }
    seat.sittingOut = false;
    if (handRunning && !seat.inHand) {
      seat.waitingForNextHand = true;
    }
    return seat.stack;
  }

  eligibleSeats(): number[] {
    const result: number[] = [];
    for (const s of this.seats) {
      if (s !== null && !s.sittingOut && s.stack > 0) {
        result.push(s.seatIdx);
      }
    }
    return result;
  }

  canStartHand(): boolean {
    return this.eligibleSeats().length >= 2;
  }

  private nextOccupiedFrom(startIdx: number, eligible: Set<number>): number {
    for (let offset = 1; offset <= this.maxSeats; offset++) {
      const idx = (startIdx + offset) % this.maxSeats;
      if (eligible.has(idx)) {
        return idx;
      }
    }
    return -1;
  }

  private pushLog(text: string): void {
    this.actionLog.push({ street: this.street, text });
    if (this.actionLog.length > 40) {
      this.actionLog.shift();
    }
  }

  startHand(): boolean {
    const eligible = this.eligibleSeats();
    if (eligible.length < 2) {
      this.street = Street.WAITING;
      this.actionSeat = -1;
      return false;
    }

    this.handNumber += 1;
    this.deck.shuffle();
    this.communityCards = [];
    this.pot = 0;
    this.deadPotChips = 0;
    this.currentBet = 0;
    this.minRaise = this.bigBlind;
    this.raisesThisStreet = 0;
    this.preflopAggressorSeat = -1;
    this.actionHistory = [];
    this.actionLog = [];
    this.lastAwards = [];
    this.showdownRevealed = false;

    const eligibleSet = new Set(eligible);
    for (const s of this.seats) {
      if (!s) continue;
      s.holeCards = [];
      s.betThisStreet = 0;
      s.totalContributed = 0;
      s.hasActed = false;
      s.lastAction = "";
      s.folded = false;
      s.allIn = false;
      s.waitingForNextHand = false;
      s.inHand = eligibleSet.has(s.seatIdx);
    }

    if (this.dealerSeat === -1) {
      this.dealerSeat = eligible[0];
    } else {
      this.dealerSeat = this.nextOccupiedFrom(this.dealerSeat, eligibleSet);
    }

    if (eligible.length === 2) {
      this.sbSeat = this.dealerSeat;
      this.bbSeat = this.nextOccupiedFrom(this.sbSeat, eligibleSet);
    } else {
      this.sbSeat = this.nextOccupiedFrom(this.dealerSeat, eligibleSet);
      this.bbSeat = this.nextOccupiedFrom(this.sbSeat, eligibleSet);
    }

    for (const idx of eligible) {
      const seat = this.seats[idx];
      if (!seat) continue;
      seat.holeCards = this.deck.deal(2);
    }

    this.street = Street.PREFLOP;
    this.postBlind(this.sbSeat, this.smallBlind, "SB");
    this.postBlind(this.bbSeat, this.bigBlind, "BB");
    this.currentBet = Math.max(
      this.seats[this.sbSeat]?.betThisStreet ?? 0,
      this.seats[this.bbSeat]?.betThisStreet ?? 0
    );
    this.minRaise = this.bigBlind;

    if (this.countCanAct() <= 1 && this.allBetsSettled()) {
      this.runOutBoard();
      return true;
    }

    this.actionSeat = this.nextToAct(this.bbSeat);
    if (this.actionSeat === -1) {
      this.runOutBoard();
    }
    return true;
  }

  private postBlind(seatIdx: number, blindAmount: number, label: string): void {
    const seat = this.seats[seatIdx];
    if (!seat) return;
    const actual = Math.min(seat.stack, blindAmount);
    seat.stack -= actual;
    seat.betThisStreet += actual;
    seat.totalContributed += actual;
    this.pot += actual;
    seat.lastAction = `${label} ${actual}`;
    this.pushLog(`${seat.name} posted ${label} ${actual}`);
    if (seat.stack === 0) {
      seat.allIn = true;
    }
  }

  private activeNonFolded(): Seat[] {
    return this.seats.filter((s): s is Seat => s !== null && s.inHand && !s.folded);
  }

  private countCanAct(): number {
    let count = 0;
    for (const s of this.seats) {
      if (s !== null && s.inHand && !s.folded && !s.allIn) {
        count += 1;
      }
    }
    return count;
  }

  private allBetsSettled(): boolean {
    for (const s of this.seats) {
      if (s !== null && s.inHand && !s.folded && !s.allIn) {
        if (s.betThisStreet !== this.currentBet) {
          return false;
        }
      }
    }
    return true;
  }

  private nextToAct(fromIdx: number): number {
    for (let offset = 1; offset <= this.maxSeats; offset++) {
      const idx = (fromIdx + offset) % this.maxSeats;
      const s = this.seats[idx];
      if (s !== null && s.inHand && !s.folded && !s.allIn) {
        if (!s.hasActed || s.betThisStreet < this.currentBet) {
          return idx;
        }
      }
    }
    return -1;
  }

  getLegalActions(seatIdx: number): LegalActions {
    const seat = this.seats[seatIdx];
    if (!seat || this.actionSeat !== seatIdx || !seat.inHand || seat.folded || seat.allIn) {
      return {
        canFold: false,
        canCheck: false,
        callAmount: 0,
        canRaise: false,
        minRaiseTo: 0,
        maxRaiseTo: 0
      };
    }

    const toCall = Math.max(0, this.currentBet - seat.betThisStreet);
    const callAmount = Math.min(toCall, seat.stack);
    const canCheck = toCall === 0;
    const canFold = true;

    const maxRaiseTo = seat.betThisStreet + seat.stack;
    const minRaiseTo =
      this.currentBet === 0
        ? Math.min(maxRaiseTo, this.bigBlind)
        : Math.min(maxRaiseTo, this.currentBet + this.minRaise);

    const otherCanAct = this.seats.some(
      (s) => s !== null && s.seatIdx !== seatIdx && s.inHand && !s.folded && !s.allIn
    );
    const canRaise =
      !seat.hasActed && seat.stack > toCall && otherCanAct && maxRaiseTo > this.currentBet;

    return {
      canFold,
      canCheck,
      callAmount,
      canRaise,
      minRaiseTo: canRaise ? minRaiseTo : 0,
      maxRaiseTo: canRaise ? maxRaiseTo : 0
    };
  }

  applyAction(seatIdx: number, action: string, amount = 0): void {
    if (this.street === Street.WAITING || this.street === Street.SHOWDOWN) {
      throw new Error("No active hand.");
    }
    if (seatIdx !== this.actionSeat) {
      throw new Error(`Not seat ${seatIdx}'s turn.`);
    }

    const seat = this.seats[seatIdx];
    if (!seat) {
      throw new Error("Empty seat cannot act.");
    }

    const legal = this.getLegalActions(seatIdx);
    const act = action.toLowerCase().trim();

    if (act === "fold") {
      seat.folded = true;
      seat.hasActed = true;
      seat.lastAction = "Fold";
      this.actionHistory.push([this.street, seatIdx, "fold", 0]);
      this.pushLog(`${seat.name} folded`);
    } else if (act === "check") {
      if (!legal.canCheck) {
        throw new Error("Cannot check when facing a bet.");
      }
      seat.hasActed = true;
      seat.lastAction = "Check";
      this.actionHistory.push([this.street, seatIdx, "check", 0]);
      this.pushLog(`${seat.name} checked`);
    } else if (act === "call") {
      if (legal.callAmount === 0) {
        seat.hasActed = true;
        seat.lastAction = "Check";
        this.actionHistory.push([this.street, seatIdx, "check", 0]);
        this.pushLog(`${seat.name} checked`);
      } else {
        const paid = Math.min(legal.callAmount, seat.stack);
        seat.stack -= paid;
        seat.betThisStreet += paid;
        seat.totalContributed += paid;
        this.pot += paid;
        seat.hasActed = true;
        if (seat.stack === 0) {
          seat.allIn = true;
          seat.lastAction = `All-In ${seat.betThisStreet}`;
          this.pushLog(`${seat.name} called all-in (${seat.betThisStreet})`);
        } else {
          seat.lastAction = `Call ${paid}`;
          this.pushLog(`${seat.name} called ${paid}`);
        }
        this.actionHistory.push([this.street, seatIdx, "call", paid]);
      }
    } else if (act === "bet" || act === "raise") {
      if (!legal.canRaise) {
        throw new Error("Raising is not allowed here.");
      }
      let targetBet = Math.trunc(amount);
      if (!Number.isFinite(targetBet) || targetBet < legal.minRaiseTo) {
        targetBet = legal.minRaiseTo;
      }
      if (targetBet > legal.maxRaiseTo) {
        targetBet = legal.maxRaiseTo;
      }

      const added = targetBet - seat.betThisStreet;
      if (added <= 0 || added > seat.stack) {
        throw new Error("Invalid raise amount.");
      }

      const prevBet = this.currentBet;
      const raiseDelta = targetBet - prevBet;
      const isFullRaise = raiseDelta >= this.minRaise || prevBet === 0;

      seat.stack -= added;
      seat.betThisStreet = targetBet;
      seat.totalContributed += added;
      this.pot += added;
      this.currentBet = targetBet;
      this.raisesThisStreet += 1;
      if (this.street === Street.PREFLOP) {
        this.preflopAggressorSeat = seatIdx;
      }

      if (isFullRaise) {
        this.minRaise = Math.max(this.minRaise, raiseDelta);
        for (const s of this.seats) {
          if (s !== null && s.inHand && !s.folded && !s.allIn) {
            s.hasActed = false;
          }
        }
      }

      seat.hasActed = true;
      if (seat.stack === 0) {
        seat.allIn = true;
        seat.lastAction = `All-In ${targetBet}`;
        this.pushLog(`${seat.name} went all-in to ${targetBet}`);
      } else {
        const verb = prevBet === 0 ? "Bet" : "Raise";
        seat.lastAction = `${verb} ${targetBet}`;
        this.pushLog(`${seat.name} ${prevBet === 0 ? "bet" : "raised to"} ${targetBet}`);
      }
      this.actionHistory.push([this.street, seatIdx, "raise", targetBet]);
    } else {
      throw new Error(`Unknown action: ${action}`);
    }

    this.checkHandOrStreetProgress();
  }

  private awardUncontested(winner: Seat): void {
    winner.stack += this.pot;
    this.lastAwards = [
      {
        potAmount: this.pot,
        winnerSeats: [winner.seatIdx],
        handName: "Uncontested",
        amounts: { [winner.seatIdx]: this.pot }
      }
    ];
    this.street = Street.SHOWDOWN;
    this.actionSeat = -1;
    this.showdownRevealed = false;
    this.pushLog(`${winner.name} won ${this.pot} (Uncontested)`);
  }

  private checkHandOrStreetProgress(): void {
    const contenders = this.activeNonFolded();
    if (contenders.length === 1) {
      this.awardUncontested(contenders[0]);
      return;
    }

    const nextSeat = this.nextToAct(this.actionSeat);
    if (nextSeat !== -1) {
      this.actionSeat = nextSeat;
      return;
    }

    if (this.countCanAct() <= 1) {
      this.runOutBoard();
      return;
    }

    this.advanceStreet();
  }

  private resetStreetState(): void {
    this.currentBet = 0;
    this.minRaise = this.bigBlind;
    this.raisesThisStreet = 0;
    for (const s of this.seats) {
      if (s !== null && s.inHand) {
        s.betThisStreet = 0;
        s.hasActed = false;
        if (!s.folded && !s.allIn) {
          s.lastAction = "";
        }
      }
    }
  }

  private advanceStreet(): void {
    this.resetStreetState();
    if (this.street === Street.PREFLOP) {
      const dealt = this.deck.deal(3);
      this.communityCards.push(...dealt);
      this.street = Street.FLOP;
      this.pushLog(`Flop: ${dealt.map(cardToStr).join(" ")}`);
    } else if (this.street === Street.FLOP) {
      const dealt = this.deck.deal(1);
      this.communityCards.push(...dealt);
      this.street = Street.TURN;
      this.pushLog(`Turn: ${cardToStr(dealt[0])}`);
    } else if (this.street === Street.TURN) {
      const dealt = this.deck.deal(1);
      this.communityCards.push(...dealt);
      this.street = Street.RIVER;
      this.pushLog(`River: ${cardToStr(dealt[0])}`);
    } else if (this.street === Street.RIVER) {
      this.resolveShowdown();
      return;
    }

    this.actionSeat = this.nextToAct(this.dealerSeat);
    if (this.actionSeat === -1) {
      this.runOutBoard();
    }
  }

  private runOutBoard(): void {
    while (this.communityCards.length < 5) {
      this.communityCards.push(this.deck.dealOne());
    }
    this.resolveShowdown();
  }

  private buildSidePots(): Array<[number, number[]]> {
    const contributors = this.seats.filter(
      (s): s is Seat => s !== null && s.totalContributed > 0
    );
    const levels = Array.from(new Set(contributors.map((s) => s.totalContributed))).sort(
      (a, b) => a - b
    );
    const pots: Array<[number, number[]]> = [];
    let prevLevel = 0;

    for (const level of levels) {
      const sliceSize = level - prevLevel;
      if (sliceSize <= 0) continue;
      const involved = contributors.filter((s) => s.totalContributed >= level);
      const potAmount = sliceSize * involved.length;
      const eligible = involved
        .filter((s) => s.inHand && !s.folded)
        .map((s) => s.seatIdx);

      if (
        pots.length > 0 &&
        pots[pots.length - 1][1].length === eligible.length &&
        pots[pots.length - 1][1].every((v, i) => v === eligible[i])
      ) {
        pots[pots.length - 1] = [pots[pots.length - 1][0] + potAmount, eligible];
      } else {
        pots.push([potAmount, eligible]);
      }
      prevLevel = level;
    }

    if (this.deadPotChips > 0) {
      const allEligible = this.activeNonFolded().map((s) => s.seatIdx);
      if (pots.length > 0 && pots[0][1].length > 0) {
        pots[0] = [pots[0][0] + this.deadPotChips, pots[0][1]];
      } else if (allEligible.length > 0) {
        pots.unshift([this.deadPotChips, allEligible]);
      }
    }

    return pots;
  }

  private resolveShowdown(): void {
    this.street = Street.SHOWDOWN;
    this.actionSeat = -1;
    this.showdownRevealed = true;

    const contenders = this.activeNonFolded();
    const scores = new Map<number, [number, string]>();
    for (const s of contenders) {
      scores.set(s.seatIdx, describeHand([...s.holeCards, ...this.communityCards]));
    }

    const pots = this.buildSidePots();
    const awards: PotAward[] = [];

    for (const [potAmount, eligible] of pots) {
      if (eligible.length === 0) continue;
      let bestScore = -1;
      for (const idx of eligible) {
        const sc = scores.get(idx)?.[0] ?? -1;
        if (sc > bestScore) bestScore = sc;
      }
      const winners = eligible.filter((idx) => (scores.get(idx)?.[0] ?? -1) === bestScore);
      const winnersOrdered = winners.sort(
        (a, b) =>
          ((a - this.dealerSeat - 1 + this.maxSeats * 2) % this.maxSeats) -
          ((b - this.dealerSeat - 1 + this.maxSeats * 2) % this.maxSeats)
      );

      const share = Math.floor(potAmount / winnersOrdered.length);
      const remainder = potAmount % winnersOrdered.length;
      const payouts: Record<number, number> = {};

      winnersOrdered.forEach((wIdx, i) => {
        const won = share + (i < remainder ? 1 : 0);
        const seat = this.seats[wIdx];
        if (seat) {
          seat.stack += won;
          payouts[wIdx] = won;
        }
      });

      const handName = scores.get(winnersOrdered[0])?.[1] ?? "High Card";
      const winnerNames = winnersOrdered
        .map((idx) => this.seats[idx]?.name ?? `Seat ${idx + 1}`)
        .join(", ");
      this.pushLog(`${winnerNames} won ${potAmount} (${handName})`);

      awards.push({
        potAmount,
        winnerSeats: winnersOrdered,
        handName,
        amounts: payouts
      });
    }

    this.lastAwards = awards;
  }

  getObservation(viewerSeat: number | null = null) {
    const seatsPayload = this.seats.map((s, idx) => {
      if (!s) return null;
      const revealCards =
        viewerSeat === idx || (this.showdownRevealed && s.inHand && !s.folded);
      const cards = revealCards && s.holeCards.length > 0 ? s.holeCards.map(cardToStr) : [];
      return {
        seat_idx: s.seatIdx,
        player_id: s.playerId,
        name: s.name,
        stack: s.stack,
        net_chips: s.stack - s.totalBuyIn,
        is_bot: s.isBot,
        bot_type: s.botType,
        in_hand: s.inHand,
        folded: s.folded,
        all_in: s.allIn,
        sitting_out: s.sittingOut,
        waiting_for_next_hand: s.waitingForNextHand,
        connected: s.connected,
        bet_this_street: s.betThisStreet,
        total_contributed: s.totalContributed,
        last_action: s.lastAction,
        hole_cards: cards,
        has_cards: s.holeCards.length === 2 && !s.folded
      };
    });

    let legalPayload = null;
    if (viewerSeat !== null && viewerSeat === this.actionSeat) {
      const legal = this.getLegalActions(viewerSeat);
      legalPayload = {
        can_fold: legal.canFold,
        can_check: legal.canCheck,
        call_amount: legal.callAmount,
        can_raise: legal.canRaise,
        min_raise_to: legal.minRaiseTo,
        max_raise_to: legal.maxRaiseTo
      };
    }

    let viewerHandName: string | null = null;
    if (viewerSeat !== null) {
      const vs = this.seats[viewerSeat];
      if (vs && vs.inHand && !vs.folded && vs.holeCards.length === 2) {
        if (this.communityCards.length >= 3) {
          viewerHandName = describeHand([...vs.holeCards, ...this.communityCards])[1];
        } else {
          const r1 = Math.floor(vs.holeCards[0] / 4) + 2;
          const r2 = Math.floor(vs.holeCards[1] / 4) + 2;
          viewerHandName = r1 === r2 ? `Pocket ${rankPluralName(r1)}` : null;
        }
      }
    }

    return {
      street: this.street,
      hand_number: this.handNumber,
      small_blind: this.smallBlind,
      big_blind: this.bigBlind,
      starting_stack: this.startingStack,
      max_seats: this.maxSeats,
      dealer_seat: this.dealerSeat,
      sb_seat: this.sbSeat,
      bb_seat: this.bbSeat,
      action_seat: this.actionSeat,
      pot: this.pot,
      current_bet: this.currentBet,
      min_raise: this.minRaise,
      raises_this_street: this.raisesThisStreet,
      community_cards: this.communityCards.map(cardToStr),
      seats: seatsPayload,
      viewer_seat: viewerSeat,
      viewer_hand_name: viewerHandName,
      legal_actions: legalPayload,
      action_log: this.actionLog,
      last_awards: this.lastAwards.map((a) => ({
        pot_amount: a.potAmount,
        winner_seats: a.winnerSeats,
        hand_name: a.handName,
        amounts: Object.fromEntries(Object.entries(a.amounts).map(([k, v]) => [String(k), v]))
      }))
    };
  }
}
