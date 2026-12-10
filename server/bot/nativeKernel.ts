import { createRequire } from "node:module";
import path from "node:path";
import fs from "node:fs";

export interface NativeValueNetConfig {
  inDim: number;
  h1Dim: number;
  h2Dim: number;
  w1: Float64Array;
  b1: Float64Array;
  w2: Float64Array;
  b2: Float64Array;
  w3: Float64Array;
  b3: number;
}

export interface NativeSolveConfig {
  nodeType: Uint8Array;
  nodeActor: Uint8Array;
  nodeFolder: Uint8Array;
  nodePut0: Float64Array;
  nodePut1: Float64Array;
  nodeActStart: Int32Array;
  nodeActCount: Int32Array;
  childNode: Int32Array;
  actionKind: Uint8Array;
  liveCombos: Int16Array;
  range0: Float64Array;
  range1: Float64Array;
  boardPrefix: Int32Array;
  runoutCards: Int32Array;
  runoutStride: number;
  runoutNorm: number;
  pot0: number;
  stack0: number;
  stack1: number;
  bb: number;
  heroIsIp: boolean;
  iters: number;
  heroLiveIdx: number;
  computeFullEv?: boolean;
  valueNet?: NativeValueNetConfig | null;
  multiContWeight?: number;
  hasRnr?: boolean;
  rnrFoldShift?: number;
  rnrRaiseShift?: number;
  rnrStrength?: number;
  useSafeGadget?: boolean;
  gadgetSafetyMargin?: number;
  cbv1?: Float64Array;
}

export interface NativeSolveResult {
  heroProbs?: number[];
  heroEvBb?: number[];
  ev0?: Float64Array;
  ev1?: Float64Array;
}

export interface NativeDcfrAddon {
  evalHand(cards: Int32Array): number;
  solveSubgame(cfg: NativeSolveConfig): NativeSolveResult;
}

let cachedAddon: NativeDcfrAddon | null | undefined;

export function loadNativeDcfrAddon(): NativeDcfrAddon | null {
  if (cachedAddon !== undefined) return cachedAddon;
  const req = createRequire(import.meta.url);
  const candidates = [
    path.resolve(process.cwd(), `server/bot/native/dcfr_addon.${process.platform}-${process.arch}.node`),
    path.resolve(process.cwd(), "server/bot/native/dcfr_addon.node"),
  ];
  for (const addonPath of candidates) {
    try {
      if (!fs.existsSync(addonPath)) continue;
      const mod = req(addonPath) as NativeDcfrAddon;
      if (typeof mod?.evalHand === "function" && typeof mod?.solveSubgame === "function") {
        cachedAddon = mod;
        return mod;
      }
    } catch {
      // Skip incompatible platform binaries (e.g. Linux ELF on Windows) and try next candidate
    }
  }
  cachedAddon = null;
  return null;
}

export function isNativeKernelAvailable(): boolean {
  return loadNativeDcfrAddon() !== null;
}
