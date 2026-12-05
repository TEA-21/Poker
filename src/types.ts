export interface SeatState {
  seat_idx: number;
  player_id: string;
  name: string;
  stack: number;
  net_chips?: number;
  is_bot: boolean;
  bot_type: string;
  in_hand: boolean;
  folded: boolean;
  all_in: boolean;
  sitting_out: boolean;
  waiting_for_next_hand: boolean;
  connected: boolean;
  bet_this_street: number;
  total_contributed: number;
  last_action: string;
  hole_cards: string[];
  has_cards: boolean;
}

export interface PlayerHudStats {
  hands: number;
  vpip: number;
  pfr: number;
  af: number;
}

export interface LegalActions {
  can_fold: boolean;
  can_check: boolean;
  call_amount: number;
  can_raise: boolean;
  min_raise_to: number;
  max_raise_to: number;
}

export interface PotAward {
  pot_amount: number;
  winner_seats: number[];
  hand_name: string;
  amounts: Record<string, number>;
}

export interface ActionLogEntry {
  street: string;
  text: string;
}

export interface TableState {
  street: "WAITING" | "PREFLOP" | "FLOP" | "TURN" | "RIVER" | "SHOWDOWN";
  hand_number: number;
  small_blind: number;
  big_blind: number;
  starting_stack: number;
  max_seats: number;
  dealer_seat: number;
  sb_seat: number;
  bb_seat: number;
  action_seat: number;
  pot: number;
  current_bet: number;
  min_raise: number;
  raises_this_street: number;
  community_cards: string[];
  seats: Array<SeatState | null>;
  viewer_seat: number | null;
  viewer_hand_name: string | null;
  legal_actions: LegalActions | null;
  last_awards: PotAward[];
  action_log: ActionLogEntry[];
}

export interface RoomStateMessage {
  type: "state";
  room_code: string;
  host_player_id: string;
  you_player_id: string;
  is_host: boolean;
  turn_timeout_seconds: number;
  turn_remaining_seconds: number;
  auto_deal: boolean;
  can_start: boolean;
  player_stats?: Record<string, PlayerHudStats>;
  notice?: string;
  table: TableState;
}

export interface SavedSession {
  room_code: string;
  player_id: string;
  token: string;
  nickname: string;
}
