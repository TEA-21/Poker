import fs from "node:fs";
import path from "node:path";
import { cardRank, cardSuit } from "../engine/cards";
import { Rng } from "../engine/rng";

export const RIVER_VAL_IN_DIM = 16;

export interface RiverValueNetWeights {
  version: 1;
  inDim: number;
  h1Dim: number;
  h2Dim: number;
  w1: number[];
  b1: number[];
  w2: number[];
  b2: number[];
  w3: number[];
  b3: number;
  meta?: {
    subgames: number;
    samples: number;
    valMaePot: number;
    baselineShowdownMaePot: number;
  };
}

export interface RiverBoardTexture {
  flush3: number;
  flush4: number;
  paired: number;
  straight4: number;
}

export function extractRiverBoardTexture(board5: readonly number[]): RiverBoardTexture {
  const suits = [0, 0, 0, 0];
  const ranks = new Uint8Array(15);
  let rankMask = 0;
  for (let i = 0; i < board5.length; i++) {
    suits[cardSuit(board5[i])] += 1;
    const r = cardRank(board5[i]);
    ranks[r] += 1;
    rankMask |= 1 << r;
    if (r === 14) rankMask |= 1 << 1;
  }
  let maxSuit = 0;
  for (let s = 0; s < 4; s++) {
    if (suits[s] > maxSuit) maxSuit = suits[s];
  }
  let paired = 0;
  for (let r = 2; r <= 14; r++) {
    if (ranks[r] >= 2) {
      paired = 1;
      break;
    }
  }
  let straight4 = 0;
  for (let low = 1; low <= 10; low++) {
    let cnt = 0;
    for (let off = 0; off < 5; off++) {
      if ((rankMask & (1 << (low + off))) !== 0) cnt += 1;
    }
    if (cnt >= 4) {
      straight4 = 1;
      break;
    }
  }
  return {
    flush3: maxSuit >= 3 ? 1 : 0,
    flush4: maxSuit >= 4 ? 1 : 0,
    paired,
    straight4
  };
}

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

export class RiverValueNet {
  public readonly inDim: number;
  public readonly h1Dim: number;
  public readonly h2Dim: number;
  public w1: Float64Array;
  public b1: Float64Array;
  public w2: Float64Array;
  public b2: Float64Array;
  public w3: Float64Array;
  public b3: number;
  private readonly h1Base: Float64Array;
  private readonly h1Buf: Float64Array;
  private readonly h2Buf: Float64Array;

  constructor(inDim = RIVER_VAL_IN_DIM, h1Dim = 32, h2Dim = 20, seed = 109) {
    this.inDim = inDim;
    this.h1Dim = h1Dim;
    this.h2Dim = h2Dim;
    const rng = new Rng(seed);
    this.w1 = new Float64Array(inDim * h1Dim);
    this.b1 = new Float64Array(h1Dim);
    this.w2 = new Float64Array(h1Dim * h2Dim);
    this.b2 = new Float64Array(h2Dim);
    this.w3 = new Float64Array(h2Dim);
    this.b3 = 0;
    this.h1Base = new Float64Array(h1Dim);
    this.h1Buf = new Float64Array(h1Dim);
    this.h2Buf = new Float64Array(h2Dim);

    const s1 = Math.sqrt(2 / (inDim + h1Dim));
    for (let i = 0; i < this.w1.length; i++) this.w1[i] = (rng.next() * 2 - 1) * s1;
    const s2 = Math.sqrt(2 / (h1Dim + h2Dim));
    for (let i = 0; i < this.w2.length; i++) this.w2[i] = (rng.next() * 2 - 1) * s2;
    const s3 = Math.sqrt(2 / (h2Dim + 1)) * 0.2;
    for (let i = 0; i < this.w3.length; i++) this.w3[i] = (rng.next() * 2 - 1) * s3;
  }

  static fromWeights(data: RiverValueNetWeights): RiverValueNet {
    const net = new RiverValueNet(data.inDim, data.h1Dim, data.h2Dim, 1);
    net.w1.set(data.w1);
    net.b1.set(data.b1);
    net.w2.set(data.w2);
    net.b2.set(data.b2);
    net.w3.set(data.w3);
    net.b3 = data.b3;
    return net;
  }

  toWeights(meta?: RiverValueNetWeights["meta"]): RiverValueNetWeights {
    const roundArr = (arr: Float64Array) =>
      Array.from(arr, (v) => Math.round(v * 100000) / 100000);
    return {
      version: 1,
      inDim: this.inDim,
      h1Dim: this.h1Dim,
      h2Dim: this.h2Dim,
      w1: roundArr(this.w1),
      b1: roundArr(this.b1),
      w2: roundArr(this.w2),
      b2: roundArr(this.b2),
      w3: roundArr(this.w3),
      b3: Math.round(this.b3 * 100000) / 100000,
      meta
    };
  }

  prepareContext(
    sprNorm: number,
    isInPosition: number,
    rangeAdv: number,
    nutAdv: number,
    selfTop15Mass: number,
    oppTop15Mass: number,
    tex: RiverBoardTexture
  ): void {
    const { inDim, h1Dim, w1, b1, h1Base } = this;
    for (let j = 0; j < h1Dim; j++) {
      const off = j * inDim;
      h1Base[j] =
        b1[j] +
        w1[off + 6] * sprNorm +
        w1[off + 7] * isInPosition +
        w1[off + 8] * rangeAdv +
        w1[off + 9] * nutAdv +
        w1[off + 10] * selfTop15Mass +
        w1[off + 11] * oppTop15Mass +
        w1[off + 12] * tex.flush3 +
        w1[off + 13] * tex.flush4 +
        w1[off + 14] * tex.paired +
        w1[off + 15] * tex.straight4;
    }
  }

  predictDeltaFast(
    eq: number,
    win: number,
    tie: number,
    selfRankPct: number,
    oppNutBlocked: number
  ): number {
    const { inDim, h1Dim, h2Dim, w1, w2, b2, w3, b3, h1Base, h1Buf, h2Buf } = this;
    const eq2 = eq * eq;
    for (let j = 0; j < h1Dim; j++) {
      const off = j * inDim;
      const sum =
        h1Base[j] +
        w1[off + 0] * eq +
        w1[off + 1] * eq2 +
        w1[off + 2] * win +
        w1[off + 3] * tie +
        w1[off + 4] * selfRankPct +
        w1[off + 5] * oppNutBlocked;
      h1Buf[j] = Math.tanh(sum);
    }
    let out = b3;
    for (let k = 0; k < h2Dim; k++) {
      let sum = b2[k];
      const off = k * h1Dim;
      for (let j = 0; j < h1Dim; j++) sum += w2[off + j] * h1Buf[j];
      const act = Math.tanh(sum);
      h2Buf[k] = act;
      out += w3[k] * act;
    }
    return clamp(out, -0.85, 0.85);
  }

  predictFull(x: Float64Array): number {
    const { inDim, h1Dim, h2Dim, w1, b1, w2, b2, w3, b3, h1Buf, h2Buf } = this;
    for (let j = 0; j < h1Dim; j++) {
      let sum = b1[j];
      const off = j * inDim;
      for (let i = 0; i < inDim; i++) sum += w1[off + i] * x[i];
      h1Buf[j] = Math.tanh(sum);
    }
    let out = b3;
    for (let k = 0; k < h2Dim; k++) {
      let sum = b2[k];
      const off = k * h1Dim;
      for (let j = 0; j < h1Dim; j++) sum += w2[off + j] * h1Buf[j];
      const act = Math.tanh(sum);
      h2Buf[k] = act;
      out += w3[k] * act;
    }
    return out;
  }

  trainOnDataset(
    features: Float64Array,
    targets: Float32Array,
    weights: Float32Array,
    sampleCount: number,
    epochs = 20,
    batchSize = 512,
    lr = 0.0035,
    l2 = 1e-4,
    seed = 211
  ): { valMaePot: number; baselineShowdownMaePot: number } {
    const rng = new Rng(seed);
    const valCount = Math.max(1, Math.floor(sampleCount * 0.1));
    const trainCount = sampleCount - valCount;
    const perm = new Int32Array(trainCount);
    for (let i = 0; i < trainCount; i++) perm[i] = i;

    const { inDim, h1Dim, h2Dim } = this;
    const gw1 = new Float64Array(this.w1.length);
    const gb1 = new Float64Array(this.b1.length);
    const gw2 = new Float64Array(this.w2.length);
    const gb2 = new Float64Array(this.b2.length);
    const gw3 = new Float64Array(this.w3.length);
    let gb3 = 0;

    const mw1 = new Float64Array(this.w1.length);
    const mb1 = new Float64Array(this.b1.length);
    const mw2 = new Float64Array(this.w2.length);
    const mb2 = new Float64Array(this.b2.length);
    const mw3 = new Float64Array(this.w3.length);
    let mb3 = 0;

    const vw1 = new Float64Array(this.w1.length);
    const vb1 = new Float64Array(this.b1.length);
    const vw2 = new Float64Array(this.w2.length);
    const vb2 = new Float64Array(this.b2.length);
    const vw3 = new Float64Array(this.w3.length);
    let vb3 = 0;

    const xBuf = new Float64Array(inDim);
    const dH2 = new Float64Array(h2Dim);
    const dH1 = new Float64Array(h1Dim);
    let step = 0;
    const huberDelta = 0.18;

    const adamStep = (
      p: Float64Array,
      g: Float64Array,
      m: Float64Array,
      v: Float64Array,
      curLr: number,
      invW: number,
      decay: number,
      b1c: number,
      b2c: number
    ) => {
      for (let i = 0; i < p.length; i++) {
        const gi = g[i] * invW + decay * p[i];
        m[i] = 0.9 * m[i] + 0.1 * gi;
        v[i] = 0.999 * v[i] + 0.001 * gi * gi;
        p[i] -= (curLr * (m[i] / b1c)) / (Math.sqrt(v[i] / b2c) + 1e-8);
      }
    };

    for (let ep = 0; ep < epochs; ep++) {
      for (let i = trainCount - 1; i > 0; i--) {
        const j = rng.nextInt(0, i);
        const tmp = perm[i];
        perm[i] = perm[j];
        perm[j] = tmp;
      }
      const curLr = lr * (0.5 * (1 + Math.cos((Math.PI * ep) / epochs)) * 0.85 + 0.15);

      for (let start = 0; start < trainCount; start += batchSize) {
        const end = Math.min(trainCount, start + batchSize);
        gw1.fill(0);
        gb1.fill(0);
        gw2.fill(0);
        gb2.fill(0);
        gw3.fill(0);
        gb3 = 0;
        let wSum = 0;

        for (let b = start; b < end; b++) {
          const idx = perm[b];
          const xOff = idx * inDim;
          for (let i = 0; i < inDim; i++) xBuf[i] = features[xOff + i];
          const pred = this.predictFull(xBuf);
          const err = pred - targets[idx];
          const sw = weights[idx];
          wSum += sw;
          const dOut =
            sw *
            (Math.abs(err) <= huberDelta ? err : huberDelta * Math.sign(err));

          gb3 += dOut;
          dH2.fill(0);
          for (let k = 0; k < h2Dim; k++) {
            gw3[k] += dOut * this.h2Buf[k];
            dH2[k] = dOut * this.w3[k];
          }

          dH1.fill(0);
          for (let k = 0; k < h2Dim; k++) {
            const h2v = this.h2Buf[k];
            const dz2 = dH2[k] * (1 - h2v * h2v);
            gb2[k] += dz2;
            const off = k * h1Dim;
            for (let j = 0; j < h1Dim; j++) {
              gw2[off + j] += dz2 * this.h1Buf[j];
              dH1[j] += dz2 * this.w2[off + j];
            }
          }

          for (let j = 0; j < h1Dim; j++) {
            const h1v = this.h1Buf[j];
            const dz1 = dH1[j] * (1 - h1v * h1v);
            gb1[j] += dz1;
            const off = j * inDim;
            for (let i = 0; i < inDim; i++) {
              gw1[off + i] += dz1 * xBuf[i];
            }
          }
        }

        step += 1;
        const b1c = 1 - Math.pow(0.9, step);
        const b2c = 1 - Math.pow(0.999, step);
        const invW = 1 / Math.max(1e-6, wSum);
        adamStep(this.w1, gw1, mw1, vw1, curLr, invW, l2, b1c, b2c);
        adamStep(this.b1, gb1, mb1, vb1, curLr, invW, 0, b1c, b2c);
        adamStep(this.w2, gw2, mw2, vw2, curLr, invW, l2, b1c, b2c);
        adamStep(this.b2, gb2, mb2, vb2, curLr, invW, 0, b1c, b2c);
        adamStep(this.w3, gw3, mw3, vw3, curLr, invW, l2, b1c, b2c);
        const g3 = gb3 * invW;
        mb3 = 0.9 * mb3 + 0.1 * g3;
        vb3 = 0.999 * vb3 + 0.001 * g3 * g3;
        this.b3 -= (curLr * (mb3 / b1c)) / (Math.sqrt(vb3 / b2c) + 1e-8);
      }
    }

    let mae = 0;
    let baseMae = 0;
    let wTot = 0;
    for (let idx = trainCount; idx < sampleCount; idx++) {
      const xOff = idx * inDim;
      for (let i = 0; i < inDim; i++) xBuf[i] = features[xOff + i];
      const pred = clamp(this.predictFull(xBuf), -0.85, 0.85);
      const y = targets[idx];
      const sw = weights[idx];
      mae += sw * Math.abs(pred - y);
      baseMae += sw * Math.abs(y);
      wTot += sw;
    }

    return {
      valMaePot: mae / Math.max(1e-6, wTot),
      baselineShowdownMaePot: baseMae / Math.max(1e-6, wTot)
    };
  }
}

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

const riverValueNetCache = new Map<string, CachedEntry<RiverValueNet>>();

export function clearRiverValueNetCache(): void {
  riverValueNetCache.clear();
}

export function loadRiverValueNetCached(checkpointPath?: string): RiverValueNet | null {
  const resolvedPath = resolveCheckpointPath(checkpointPath, "checkpoints/river_value_net.json");
  let stat: fs.Stats;
  try {
    stat = fs.statSync(resolvedPath);
  } catch {
    riverValueNetCache.delete(resolvedPath);
    return null;
  }
  const existing = riverValueNetCache.get(resolvedPath);
  if (existing && existing.mtimeMs === stat.mtimeMs && existing.size === stat.size) {
    return existing.value;
  }
  try {
    const raw = fs.readFileSync(resolvedPath, "utf-8");
    const parsed = JSON.parse(raw) as RiverValueNetWeights;
    if (parsed.version === 1 && parsed.inDim === RIVER_VAL_IN_DIM) {
      const net = RiverValueNet.fromWeights(parsed);
      riverValueNetCache.set(resolvedPath, { mtimeMs: stat.mtimeMs, size: stat.size, value: net });
      return net;
    }
    return null;
  } catch {
    return null;
  }
}
