// Офлайн-рендер фрагмента цифровой последовательности в 16-битный WAV через OfflineAudioContext

import type { SynthScale } from "../hooks/usePiSynth";

const EXPORT_SCALE_FREQS: Record<SynthScale, number[]> = {
  pentatonic: [261.63, 293.66, 329.63, 392.0, 440.0, 523.25, 587.33, 659.25, 783.99, 880.0],
  minor: [220.0, 261.63, 293.66, 329.63, 392.0, 440.0, 493.88, 523.25, 587.33, 659.25],
  lydian: [174.61, 220.0, 246.94, 261.63, 329.63, 349.23, 392.0, 440.0, 493.88, 523.25],
  chromatic: [261.63, 277.18, 293.66, 311.13, 329.63, 349.23, 369.99, 392.0, 415.3, 440.0],
};

function encodeAudioBufferToWav(buffer: AudioBuffer): Blob {
  const numChannels = buffer.numberOfChannels;
  const sampleRate = buffer.sampleRate;
  const length = buffer.length;
  const bytesPerSample = 2;
  const dataBytes = length * numChannels * bytesPerSample;
  const out = new ArrayBuffer(44 + dataBytes);
  const view = new DataView(out);

  const writeStr = (offset: number, s: string) => {
    for (let i = 0; i < s.length; i++) view.setUint8(offset + i, s.charCodeAt(i));
  };

  writeStr(0, "RIFF");
  view.setUint32(4, 36 + dataBytes, true);
  writeStr(8, "WAVE");
  writeStr(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, numChannels, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * numChannels * bytesPerSample, true);
  view.setUint16(32, numChannels * bytesPerSample, true);
  view.setUint16(34, 16, true);
  writeStr(36, "data");
  view.setUint32(40, dataBytes, true);

  const chData = Array.from({ length: numChannels }, (_, c) => buffer.getChannelData(c));
  let offset = 44;
  for (let i = 0; i < length; i++) {
    for (let ch = 0; ch < numChannels; ch++) {
      const sample = Math.max(-1, Math.min(1, chData[ch][i]));
      view.setInt16(offset, sample < 0 ? sample * 0x8000 : sample * 0x7fff, true);
      offset += 2;
    }
  }
  return new Blob([out], { type: "audio/wav" });
}

function scheduleOfflineVoice(
  ctx: OfflineAudioContext,
  dest: AudioNode,
  freq: number,
  when: number,
  tailSec: number,
  gainAmp: number,
  panPos: number,
): void {
  const lpf = ctx.createBiquadFilter();
  lpf.type = "lowpass";
  lpf.frequency.setValueAtTime(Math.min(2800, freq * 3.8), when);
  lpf.frequency.exponentialRampToValueAtTime(Math.max(240, freq * 1.1), when + tailSec * 0.7);

  const env = ctx.createGain();
  env.gain.setValueAtTime(0.0001, when);
  env.gain.linearRampToValueAtTime(gainAmp, when + 0.015);
  env.gain.exponentialRampToValueAtTime(0.0004, when + tailSec);

  const osc1 = ctx.createOscillator();
  osc1.type = "triangle";
  osc1.frequency.setValueAtTime(freq, when);

  const osc2 = ctx.createOscillator();
  osc2.type = "sine";
  osc2.frequency.setValueAtTime(freq * 2, when);
  const ovGain = ctx.createGain();
  ovGain.gain.value = 0.22;

  osc1.connect(lpf);
  osc2.connect(ovGain);
  ovGain.connect(lpf);
  lpf.connect(env);

  if (typeof ctx.createStereoPanner === "function") {
    const pan = ctx.createStereoPanner();
    pan.pan.setValueAtTime(panPos, when);
    env.connect(pan);
    pan.connect(dest);
  } else {
    env.connect(dest);
  }
  osc1.start(when);
  osc2.start(when);
  osc1.stop(when + tailSec + 0.03);
  osc2.stop(when + tailSec + 0.03);
}

export interface WavExportOptions {
  label: string;
  digits: number[];
  mask?: number[] | null;
  startStep: number;
  steps?: number;
  scale: SynthScale;
  octaveShift: -1 | 0 | 1;
  bpm: number;
  chordMode: boolean;
  phrasing: boolean;
}

export async function renderSequenceToWavBlob(opts: WavExportOptions): Promise<Blob> {
  const OfflineCtx =
    window.OfflineAudioContext ||
    (window as unknown as { webkitOfflineAudioContext: typeof OfflineAudioContext }).webkitOfflineAudioContext;
  const stepCount = Math.min(32, Math.max(8, opts.steps ?? 32));
  const stepSec = Math.max(0.09, 60 / Math.max(70, opts.bpm));
  const totalSec = stepCount * stepSec + 1.4;
  const sampleRate = 44100;
  const ctx = new OfflineCtx(2, Math.ceil(totalSec * sampleRate), sampleRate);

  const master = ctx.createGain();
  master.gain.value = 0.65;
  master.connect(ctx.destination);

  const freqs = EXPORT_SCALE_FREQS[opts.scale];
  const mult = Math.pow(2, opts.octaveShift);
  const len = Math.max(1, opts.digits.length);

  for (let s = 0; s < stepCount; s++) {
    const idx = (opts.startStep + s) % len;
    const prevIdx = (idx - 1 + len) % len;
    const d = Math.abs(opts.digits[idx] ?? 0) % 10;
    const prevD = Math.abs(opts.digits[prevIdx] ?? d) % 10;
    const isTrig = opts.mask ? opts.mask[idx] === 1 : false;

    if (opts.phrasing && !isTrig && d === 0 && s % 2 === 1) continue;
    const baseFreq = (freqs[d] ?? 440) * mult;
    const beatPos = s % 8;
    const gainScale = opts.phrasing ? (beatPos === 0 ? 0.24 : beatPos === 4 ? 0.21 : 0.17) : 0.21;
    const tailSec = opts.phrasing && Math.abs(d - prevD) >= 5 ? 1.25 : 0.85;
    const pan = (d - 4.5) * 0.06;
    const t = 0.04 + s * stepSec;

    if (opts.chordMode) {
      [d, (d + 2) % 10, (d + 4) % 10].forEach((st, ci) => {
        const cf = (freqs[st] ?? baseFreq / mult) * mult;
        const voiceF = ci > 0 && cf <= baseFreq ? cf * 2 : cf;
        scheduleOfflineVoice(ctx, master, voiceF, t + ci * 0.014, tailSec, gainScale * (ci === 0 ? 0.85 : 0.58), pan);
      });
    } else {
      scheduleOfflineVoice(ctx, master, baseFreq, t, tailSec, gainScale, pan);
    }
    if (isTrig) {
      scheduleOfflineVoice(ctx, master, baseFreq * 1.5, t, 0.9, 0.16, pan);
    }
  }

  const rendered = await ctx.startRendering();
  return encodeAudioBufferToWav(rendered);
}

export async function downloadSequenceWav(opts: WavExportOptions): Promise<void> {
  const blob = await renderSequenceToWavBlob(opts);
  const url = URL.createObjectURL(blob);
  const asciiLabel = opts.label.replace(/π/g, "pi").replace(/[₀₁₂₃₄₅₆₇₈₉]/g, "");
  const slug = asciiLabel.replace(/[^a-zA-Z0-9_-]+/g, "_").replace(/^_+|_+$/g, "").toLowerCase() || "stream";
  const a = document.createElement("a");
  a.href = url;
  a.download = `pi_lab_${slug}_step${opts.startStep}.wav`;
  a.click();
  window.setTimeout(() => URL.revokeObjectURL(url), 1200);
}
