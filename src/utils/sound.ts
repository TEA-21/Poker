type SoundKind = "deal" | "check" | "chip" | "fold" | "win";

let audioCtx: AudioContext | null = null;

function getContext(): AudioContext | null {
  if (typeof window === "undefined") return null;
  const Ctor =
    window.AudioContext ||
    (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
  if (!Ctor) return null;
  if (!audioCtx) {
    try {
      audioCtx = new Ctor();
    } catch {
      return null;
    }
  }
  if (audioCtx.state === "suspended") {
    audioCtx.resume().catch(() => {});
  }
  return audioCtx;
}

function playTone(
  ctx: AudioContext,
  freq: number,
  endFreq: number,
  duration: number,
  gainPeak: number,
  type: OscillatorType,
  delay = 0
): void {
  const now = ctx.currentTime + delay;
  const osc = ctx.createOscillator();
  const gain = ctx.createGain();
  osc.type = type;
  osc.frequency.setValueAtTime(freq, now);
  osc.frequency.exponentialRampToValueAtTime(Math.max(40, endFreq), now + duration);
  gain.gain.setValueAtTime(0.0001, now);
  gain.gain.linearRampToValueAtTime(gainPeak, now + 0.008);
  gain.gain.exponentialRampToValueAtTime(0.0001, now + duration);
  osc.connect(gain);
  gain.connect(ctx.destination);
  osc.start(now);
  osc.stop(now + duration + 0.01);
}

export function playTableSound(kind: SoundKind, enabled: boolean): void {
  if (!enabled) return;
  const ctx = getContext();
  if (!ctx) return;
  try {
    if (kind === "deal") {
      playTone(ctx, 520, 220, 0.055, 0.05, "triangle");
    } else if (kind === "check") {
      playTone(ctx, 240, 110, 0.06, 0.07, "sine");
      playTone(ctx, 210, 100, 0.055, 0.05, "sine", 0.075);
    } else if (kind === "chip") {
      playTone(ctx, 1850, 1450, 0.05, 0.045, "sine");
      playTone(ctx, 2520, 1980, 0.045, 0.035, "triangle", 0.02);
    } else if (kind === "fold") {
      playTone(ctx, 260, 120, 0.08, 0.04, "sine");
    } else if (kind === "win") {
      playTone(ctx, 523.25, 523.25, 0.14, 0.055, "triangle", 0);
      playTone(ctx, 659.25, 659.25, 0.14, 0.055, "triangle", 0.07);
      playTone(ctx, 783.99, 783.99, 0.22, 0.06, "triangle", 0.14);
    }
  } catch {
    return;
  }
}
