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
const turnValueNetCache = new Map<string, TurnValueNet | null>();

export function clearTurnValueNetCache(): void {
  turnValueNetCache.clear();
}

export function loadTurnValueNetCached(
  checkpointPath = DEFAULT_TURN_VALUE_PATH
): TurnValueNet | null {
  const resolvedPath = path.resolve(checkpointPath);
  if (turnValueNetCache.has(resolvedPath)) {
    return turnValueNetCache.get(resolvedPath) ?? null;
  }
  try {
    if (!fs.existsSync(resolvedPath)) {
      turnValueNetCache.set(resolvedPath, null);
      return null;
    }
    const raw = fs.readFileSync(resolvedPath, "utf-8");
    const parsed = JSON.parse(raw) as TurnValueNetWeights;
    if (parsed.version === 1 && parsed.inDim === TURN_VAL_IN_DIM) {
      const net = TurnValueNet.fromWeights(parsed) as TurnValueNet;
      turnValueNetCache.set(resolvedPath, net);
      return net;
    }
    return null;
  } catch {
    return null;
  }
}
