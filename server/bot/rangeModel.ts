import fs from "node:fs";
import path from "node:path";
import { Street } from "../engine/game";
import { Rng } from "../engine/rng";
import { OpponentProfile } from "./opponentModel";

export const RANGE_MODEL_IN_DIM = 18;
export const RANGE_MODEL_OUT_DIM = 5;

export interface RangeModelWeights {
  version: 1;
  inDim: number;
  h1Dim: number;
  h2Dim: number;
  outDim: number;
  w1: number[];
  b1: number[];
  w2: number[];
  b2: number[];
  w3: number[];
  b3: number[];
  meta?: {
    samples: number;
    valCrossEntropy: number;
    valAccuracy: number;
  };
}

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

export function classifyActionBucket(
  street: string,
  act: string,
  putIn: number,
  potBefore: number,
  betBb: number,
  raisesBefore: number
): number {
  if (act === "fold") return 0;
  if (act === "check" || act === "call") return 1;
  if (street === Street.PREFLOP) {
    if (raisesBefore === 0) {
      if (betBb <= 2.9) return 2;
      if (betBb <= 4.5) return 3;
      return 4;
    }
    if (raisesBefore === 1) {
      return betBb >= 16 ? 4 : 3;
    }
    return 4;
  }
  const ratio = putIn / Math.max(1, potBefore);
  if (ratio <= 0.52 && raisesBefore === 0) return 2;
  if (ratio <= 1.12 && raisesBefore <= 1) return 3;
  return 4;
}

export function fillRangeFeatures(
  out: Float64Array,
  street: string,
  strength: number,
  isDraw: number,
  isSuited: number,
  isPair: number,
  facingBet: number,
  callRatio: number,
  raisesBefore: number,
  potBb: number,
  profile: OpponentProfile | null
): void {
  out[0] = street === Street.PREFLOP ? 1 : 0;
  out[1] = street === Street.FLOP ? 1 : 0;
  out[2] = street === Street.TURN ? 1 : 0;
  out[3] = street === Street.RIVER ? 1 : 0;
  const s = clamp(strength, 0, 1);
  out[4] = s;
  out[5] = s * s;
  out[6] = clamp(isDraw, 0, 1);
  out[7] = clamp(isSuited, 0, 1);
  out[8] = clamp(isPair, 0, 1);
  out[9] = facingBet > 0 ? 1 : 0;
  out[10] = clamp(callRatio, 0, 2.5) / 2.5;
  out[11] = clamp(raisesBefore, 0, 3) / 3;
  out[12] = clamp(Math.log1p(Math.max(0, potBb)) / 4.8, 0, 1);
  const conf = profile ? clamp(profile.confidence, 0, 1) : 0;
  out[13] = profile ? (1 - conf) * 0.42 + conf * clamp(profile.vpip, 0, 1) : 0.42;
  out[14] = profile ? (1 - conf) * 0.24 + conf * clamp(profile.pfr, 0, 1) : 0.24;
  out[15] = profile ? (1 - conf) * 0.35 + conf * clamp(profile.af / 4, 0, 1) : 0.35;
  out[16] = profile
    ? (1 - conf) * 0.14 + conf * clamp(profile.postflopRaisePct, 0, 1)
    : 0.14;
  const rConf = profile ? clamp(profile.riverBigBetConfidence, 0, 1) : 0;
  out[17] = profile
    ? (1 - rConf) * 0.14 + rConf * clamp(profile.riverBigBetPct, 0, 1)
    : 0.14;
}

export class ActionLikelihoodNet {
  public readonly inDim: number;
  public readonly h1Dim: number;
  public readonly h2Dim: number;
  public readonly outDim: number;
  public w1: Float64Array;
  public b1: Float64Array;
  public w2: Float64Array;
  public b2: Float64Array;
  public w3: Float64Array;
  public b3: Float64Array;
  private readonly h1Buf: Float64Array;
  private readonly h2Buf: Float64Array;
  private readonly logitsBuf: Float64Array;

  constructor(
    inDim = RANGE_MODEL_IN_DIM,
    h1Dim = 32,
    h2Dim = 24,
    outDim = RANGE_MODEL_OUT_DIM,
    seed = 42
  ) {
    this.inDim = inDim;
    this.h1Dim = h1Dim;
    this.h2Dim = h2Dim;
    this.outDim = outDim;
    const rng = new Rng(seed);
    this.w1 = new Float64Array(inDim * h1Dim);
    this.b1 = new Float64Array(h1Dim);
    this.w2 = new Float64Array(h1Dim * h2Dim);
    this.b2 = new Float64Array(h2Dim);
    this.w3 = new Float64Array(h2Dim * outDim);
    this.b3 = new Float64Array(outDim);
    this.h1Buf = new Float64Array(h1Dim);
    this.h2Buf = new Float64Array(h2Dim);
    this.logitsBuf = new Float64Array(outDim);

    const s1 = Math.sqrt(2 / (inDim + h1Dim));
    for (let i = 0; i < this.w1.length; i++) this.w1[i] = (rng.next() * 2 - 1) * s1;
    const s2 = Math.sqrt(2 / (h1Dim + h2Dim));
    for (let i = 0; i < this.w2.length; i++) this.w2[i] = (rng.next() * 2 - 1) * s2;
    const s3 = Math.sqrt(2 / (h2Dim + outDim)) * 0.25;
    for (let i = 0; i < this.w3.length; i++) this.w3[i] = (rng.next() * 2 - 1) * s3;
  }

  static fromWeights(data: RangeModelWeights): ActionLikelihoodNet {
    const net = new ActionLikelihoodNet(
      data.inDim,
      data.h1Dim,
      data.h2Dim,
      data.outDim,
      1
    );
    net.w1.set(data.w1);
    net.b1.set(data.b1);
    net.w2.set(data.w2);
    net.b2.set(data.b2);
    net.w3.set(data.w3);
    net.b3.set(data.b3);
    return net;
  }

  toWeights(meta?: RangeModelWeights["meta"]): RangeModelWeights {
    const roundArr = (arr: Float64Array) =>
      Array.from(arr, (v) => Math.round(v * 100000) / 100000);
    return {
      version: 1,
      inDim: this.inDim,
      h1Dim: this.h1Dim,
      h2Dim: this.h2Dim,
      outDim: this.outDim,
      w1: roundArr(this.w1),
      b1: roundArr(this.b1),
      w2: roundArr(this.w2),
      b2: roundArr(this.b2),
      w3: roundArr(this.w3),
      b3: roundArr(this.b3),
      meta
    };
  }

  predictProbsInto(x: Float64Array, outProbs: Float64Array): void {
    const { inDim, h1Dim, h2Dim, outDim, w1, b1, w2, b2, w3, b3, h1Buf, h2Buf, logitsBuf } =
      this;
    for (let j = 0; j < h1Dim; j++) {
      let sum = b1[j];
      const off = j * inDim;
      for (let i = 0; i < inDim; i++) sum += w1[off + i] * x[i];
      h1Buf[j] = Math.tanh(sum);
    }
    for (let k = 0; k < h2Dim; k++) {
      let sum = b2[k];
      const off = k * h1Dim;
      for (let j = 0; j < h1Dim; j++) sum += w2[off + j] * h1Buf[j];
      h2Buf[k] = Math.tanh(sum);
    }
    let maxL = -1e9;
    for (let a = 0; a < outDim; a++) {
      let sum = b3[a];
      const off = a * h2Dim;
      for (let k = 0; k < h2Dim; k++) sum += w3[off + k] * h2Buf[k];
      logitsBuf[a] = sum;
      if (sum > maxL) maxL = sum;
    }
    let expSum = 0;
    for (let a = 0; a < outDim; a++) {
      const e = Math.exp(logitsBuf[a] - maxL);
      outProbs[a] = e;
      expSum += e;
    }
    const inv = 1 / Math.max(1e-12, expSum);
    for (let a = 0; a < outDim; a++) outProbs[a] *= inv;
  }

  trainOnDataset(
    features: Float64Array,
    labels: Uint8Array,
    sampleCount: number,
    epochs = 18,
    batchSize = 256,
    lr = 0.004,
    l2 = 1e-4,
    seed = 77
  ): { valCrossEntropy: number; valAccuracy: number } {
    const rng = new Rng(seed);
    const valCount = Math.max(1, Math.floor(sampleCount * 0.1));
    const trainCount = sampleCount - valCount;
    const perm = new Int32Array(trainCount);
    for (let i = 0; i < trainCount; i++) perm[i] = i;

    const params = [this.w1, this.b1, this.w2, this.b2, this.w3, this.b3];
    const grads = params.map((p) => new Float64Array(p.length));
    const mArr = params.map((p) => new Float64Array(p.length));
    const vArr = params.map((p) => new Float64Array(p.length));
    const [gw1, gb1, gw2, gb2, gw3, gb3] = grads;
    const { inDim, h1Dim, h2Dim, outDim } = this;

    const xBuf = new Float64Array(inDim);
    const probs = new Float64Array(outDim);
    const dLogits = new Float64Array(outDim);
    const dH2 = new Float64Array(h2Dim);
    const dH1 = new Float64Array(h1Dim);
    let step = 0;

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
        const bLen = end - start;
        for (const g of grads) g.fill(0);

        for (let b = start; b < end; b++) {
          const idx = perm[b];
          const xOff = idx * inDim;
          for (let i = 0; i < inDim; i++) xBuf[i] = features[xOff + i];
          this.predictProbsInto(xBuf, probs);
          const y = labels[idx];
          for (let a = 0; a < outDim; a++) {
            dLogits[a] = probs[a] - (a === y ? 1 : 0);
          }

          dH2.fill(0);
          for (let a = 0; a < outDim; a++) {
            const dl = dLogits[a];
            gb3[a] += dl;
            const off = a * h2Dim;
            for (let k = 0; k < h2Dim; k++) {
              gw3[off + k] += dl * this.h2Buf[k];
              dH2[k] += dl * this.w3[off + k];
            }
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
        const b1Corr = 1 - Math.pow(0.9, step);
        const b2Corr = 1 - Math.pow(0.999, step);
        const invB = 1 / bLen;
        for (let pIdx = 0; pIdx < params.length; pIdx++) {
          const p = params[pIdx];
          const g = grads[pIdx];
          const m = mArr[pIdx];
          const v = vArr[pIdx];
          const decay = pIdx % 2 === 0 ? l2 : 0;
          for (let i = 0; i < p.length; i++) {
            const gi = g[i] * invB + decay * p[i];
            m[i] = 0.9 * m[i] + 0.1 * gi;
            v[i] = 0.999 * v[i] + 0.001 * gi * gi;
            const mh = m[i] / b1Corr;
            const vh = v[i] / b2Corr;
            p[i] -= (curLr * mh) / (Math.sqrt(vh) + 1e-8);
          }
        }
      }
    }

    let ce = 0;
    let correct = 0;
    for (let idx = trainCount; idx < sampleCount; idx++) {
      const xOff = idx * inDim;
      for (let i = 0; i < inDim; i++) xBuf[i] = features[xOff + i];
      this.predictProbsInto(xBuf, probs);
      const y = labels[idx];
      ce -= Math.log(Math.max(1e-9, probs[y]));
      let best = 0;
      for (let a = 1; a < outDim; a++) {
        if (probs[a] > probs[best]) best = a;
      }
      if (best === y) correct += 1;
    }

    return {
      valCrossEntropy: ce / valCount,
      valAccuracy: correct / valCount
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

const rangeModelCache = new Map<string, CachedEntry<ActionLikelihoodNet>>();

export function clearRangeModelCache(): void {
  rangeModelCache.clear();
}

export function loadRangeModelCached(checkpointPath?: string): ActionLikelihoodNet | null {
  const resolvedPath = resolveCheckpointPath(checkpointPath, "checkpoints/range_model.json");
  let stat: fs.Stats;
  try {
    stat = fs.statSync(resolvedPath);
  } catch {
    rangeModelCache.delete(resolvedPath);
    return null;
  }
  const existing = rangeModelCache.get(resolvedPath);
  if (existing && existing.mtimeMs === stat.mtimeMs && existing.size === stat.size) {
    return existing.value;
  }
  try {
    const raw = fs.readFileSync(resolvedPath, "utf-8");
    const parsed = JSON.parse(raw) as RangeModelWeights;
    if (
      parsed.version === 1 &&
      parsed.inDim === RANGE_MODEL_IN_DIM &&
      parsed.outDim === RANGE_MODEL_OUT_DIM
    ) {
      const net = ActionLikelihoodNet.fromWeights(parsed);
      rangeModelCache.set(resolvedPath, { mtimeMs: stat.mtimeMs, size: stat.size, value: net });
      return net;
    }
    return null;
  } catch {
    return null;
  }
}
