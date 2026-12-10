export class Rng {
  private state: number | null;

  constructor(seed?: number) {
    this.state = seed !== undefined ? (seed >>> 0) || 1 : null;
  }

  next(): number {
    if (this.state === null) {
      return Math.random();
    }
    let t = (this.state += 0x6d2b79f5);
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  }

  nextInt(minInclusive: number, maxInclusive: number): number {
    if (maxInclusive <= minInclusive) return minInclusive;
    return minInclusive + Math.floor(this.next() * (maxInclusive - minInclusive + 1));
  }

  uniform(min: number, max: number): number {
    return min + this.next() * (max - min);
  }

  shuffle<T>(arr: T[]): void {
    for (let i = arr.length - 1; i > 0; i--) {
      const j = Math.floor(this.next() * (i + 1));
      const tmp = arr[i];
      arr[i] = arr[j];
      arr[j] = tmp;
    }
  }

  sample<T>(arr: readonly T[], k: number): T[] {
    const copy = arr.slice();
    const n = copy.length;
    const count = Math.min(k, n);
    for (let i = 0; i < count; i++) {
      const j = i + Math.floor(this.next() * (n - i));
      const tmp = copy[i];
      copy[i] = copy[j];
      copy[j] = tmp;
    }
    return copy.slice(0, count);
  }

  choice<T>(arr: readonly T[]): T {
    return arr[Math.floor(this.next() * arr.length)];
  }

  reseed(seed: number): void {
    this.state = (seed >>> 0) || 1;
  }
}

export function mixSeed(seed: number, handIdx: number, seatIdx: number): number {
  let x =
    (seed >>> 0) ^
    Math.imul((handIdx + 1) >>> 0, 0x9e3779b1) ^
    Math.imul((seatIdx + 1) >>> 0, 0x85ebca6b);
  x ^= x >>> 16;
  x = Math.imul(x, 0x7feb352d);
  x ^= x >>> 15;
  x = Math.imul(x, 0x846ca68b);
  x ^= x >>> 16;
  return (x >>> 0) || 1;
}

export function pairedDiffStats(
  deltasA: number[],
  deltasB?: number[]
): { meanBbPer100: number; seBbPer100: number } {
  const n = deltasB ? Math.min(deltasA.length, deltasB.length) : deltasA.length;
  if (n === 0) {
    return { meanBbPer100: 0, seBbPer100: 0 };
  }
  const diffs = new Array<number>(n);
  let sum = 0;
  for (let i = 0; i < n; i++) {
    const d = deltasB ? deltasA[i] - deltasB[i] : deltasA[i];
    diffs[i] = d;
    sum += d;
  }
  const meanBb = sum / n;
  if (n < 2) {
    return { meanBbPer100: meanBb * 100, seBbPer100: 0 };
  }
  let varSum = 0;
  for (let i = 0; i < n; i++) {
    const dev = diffs[i] - meanBb;
    varSum += dev * dev;
  }
  const sd = Math.sqrt(varSum / (n - 1));
  return {
    meanBbPer100: meanBb * 100,
    seBbPer100: (sd / Math.sqrt(n)) * 100
  };
}
