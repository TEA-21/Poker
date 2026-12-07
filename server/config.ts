export interface GameConfig {
  readonly maxSeats: number;
  readonly defaultSmallBlind: number;
  readonly defaultBigBlind: number;
  readonly defaultStartingStack: number;
  readonly turnTimeoutSeconds: number;
  readonly botDelayMinMs: number;
  readonly botDelayMaxMs: number;
  readonly handEndDelayMs: number;
  readonly defaultCheckpointPath: string;
  readonly defaultNeuralCheckpointPath: string;
}

export const CONFIG: GameConfig = {
  maxSeats: 6,
  defaultSmallBlind: 10,
  defaultBigBlind: 20,
  defaultStartingStack: 2000,
  turnTimeoutSeconds: 30,
  botDelayMinMs: 450,
  botDelayMaxMs: 900,
  handEndDelayMs: 5500,
  defaultCheckpointPath: process.env.CFR_CHECKPOINT_PATH || "checkpoints/cfr_policy.json",
  defaultNeuralCheckpointPath: process.env.NEURAL_CHECKPOINT_PATH || "checkpoints/neural_policy.json"
};
