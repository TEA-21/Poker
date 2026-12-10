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

function resolveCheckpointPath(checkpointPath: string | undefined, defaultRelPath: string): string {
  const raw = checkpointPath ?? defaultRelPath;
  const envDir = process.env.POKER_CHECKPOINT_DIR?.trim();
  if (envDir) {
    if (checkpointPath === undefined) {
      return path.resolve(envDir, path.basename(defaultRelPath));
    }
    const norm = raw.replace(/\\/g, "/");
    if (
      norm.startsWith("checkpoints/") ||
      norm.startsWith("./checkpoints/") ||
      path.resolve(raw) === path.resolve(process.cwd(), "checkpoints", path.basename(raw))
    ) {
      return path.resolve(envDir, path.basename(raw));
    }
  }
  return path.resolve(raw);
}

interface CachedEntry<T> {
  mtimeMs: number;
  size: number;
  value: T;
}

const turnValueNetCache = new Map<string, CachedEntry<TurnValueNet>>();

export function clearTurnValueNetCache(): void {
  turnValueNetCache.clear();
}

export function loadTurnValueNetCached(checkpointPath?: string): TurnValueNet | null {
  const resolvedPath = resolveCheckpointPath(checkpointPath, "checkpoints/turn_value_net.json");
  let stat: fs.Stats;
  try {
    stat = fs.statSync(resolvedPath);
  } catch {
    turnValueNetCache.delete(resolvedPath);
    return null;
  }
  const existing = turnValueNetCache.get(resolvedPath);
  if (existing && existing.mtimeMs === stat.mtimeMs && existing.size === stat.size) {
    return existing.value;
  }
  try {
    const raw = fs.readFileSync(resolvedPath, "utf-8");
    const parsed = JSON.parse(raw) as TurnValueNetWeights;
    if (parsed.version === 1 && parsed.inDim === TURN_VAL_IN_DIM) {
      const net = TurnValueNet.fromWeights(parsed) as TurnValueNet;
      turnValueNetCache.set(resolvedPath, { mtimeMs: stat.mtimeMs, size: stat.size, value: net });
      return net;
    }
    return null;
  } catch {
    return null;
  }
}
