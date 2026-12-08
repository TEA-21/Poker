import fs from "node:fs";
import path from "node:path";
import { RiverValueNet, RiverValueNetWeights, RIVER_VAL_IN_DIM } from "./riverValueNet";

export const TURN_VAL_IN_DIM = RIVER_VAL_IN_DIM;

// TurnValueNet predicts counterfactual value residual (delta over raw 6-card showdown equity)
// at the start of the Turn street (4 board cards), trained from ReBeL Turn DCFR subgame solves
// (which in turn use RiverValueNet at the River depth limit).
// Shares the exact 16 -> 32 -> 20 -> 1 architecture so it runs natively inside the C++ DCFR kernel.
export type TurnValueNetWeights = RiverValueNetWeights;
export class TurnValueNet extends RiverValueNet {}

const DEFAULT_TURN_VALUE_PATH = path.resolve(
  process.cwd(),
  "checkpoints/turn_value_net.json"
);
let cachedTurnValueNet: TurnValueNet | null | undefined;

export function clearTurnValueNetCache(): void {
  cachedTurnValueNet = undefined;
}

export function loadTurnValueNetCached(
  checkpointPath = DEFAULT_TURN_VALUE_PATH
): TurnValueNet | null {
  if (cachedTurnValueNet !== undefined && checkpointPath === DEFAULT_TURN_VALUE_PATH) {
    return cachedTurnValueNet;
  }
  try {
    if (!fs.existsSync(checkpointPath)) {
      if (checkpointPath === DEFAULT_TURN_VALUE_PATH) cachedTurnValueNet = null;
      return null;
    }
    const raw = fs.readFileSync(checkpointPath, "utf-8");
    const parsed = JSON.parse(raw) as TurnValueNetWeights;
    if (parsed.version === 1 && parsed.inDim === TURN_VAL_IN_DIM) {
      const net = TurnValueNet.fromWeights(parsed) as TurnValueNet;
      if (checkpointPath === DEFAULT_TURN_VALUE_PATH) cachedTurnValueNet = net;
      return net;
    }
    return null;
  } catch {
    return null;
  }
}
