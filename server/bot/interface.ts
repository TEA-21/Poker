import { PokerTable } from "../engine/game";
import { OpponentTracker } from "./opponentModel";

export interface BaseBot {
  readonly name: string;
  act(table: PokerTable, seatIdx: number, tracker?: OpponentTracker): [string, number];
  reseedForHand?(seed: number): void;
}
