import { useCallback, useEffect, useRef, useState } from "react";

export type SynthScale = "pentatonic" | "minor" | "lydian" | "chromatic";
export type SynthTimbre = "felt" | "rhodes" | "guitar" | "bass" | "celesta" | "drums";
export type SynthPlayMode = "solo" | "ensemble" | "breakcore";
export type DrumHitType =
  | "kick"
  | "sub808"
  | "snare"
  | "clap"
  | "hat_c"
  | "hat_o"
  | "rim"
  | "tom"
  | "crash";

export interface EnsembleStepPayload {
  step: number;
  lead?: { digit: number; trigger?: boolean; muted?: boolean };
  guitar?: { digit: number; trigger?: boolean; muted?: boolean };
  bass?: { digit: number; trigger?: boolean; muted?: boolean };
  drums?: {
    digit: number;
    prevDigit?: number;
    carry?: boolean;
    trigger?: boolean;
    muted?: boolean;
  };
}

// Консонантные интервалы, чтобы любые аккорды и переходы звучали гармонично
const SCALE_FREQS: Record<SynthScale, number[]> = {
  pentatonic: [261.63, 293.66, 329.63, 392.0, 440.0, 523.25, 587.33, 659.25, 783.99, 880.0],
  minor: [220.0, 261.63, 293.66, 329.63, 392.0, 440.0, 493.88, 523.25, 587.33, 659.25],
  lydian: [174.61, 220.0, 246.94, 261.63, 329.63, 349.23, 392.0, 440.0, 493.88, 523.25],
  chromatic: [261.63, 277.18, 293.66, 311.13, 329.63, 349.23, 369.99, 392.0, 415.3, 440.0],
};

export const SCALE_NOTE_NAMES: Record<SynthScale, string[]> = {
  pentatonic: ["C4", "D4", "E4", "G4", "A4", "C5", "D5", "E5", "G5", "A5"],
  minor: ["A3", "C4", "D4", "E4", "G4", "A4", "B4", "C5", "D5", "E5"],
  lydian: ["F3", "A3", "B3", "C4", "E4", "F4", "G4", "A4", "B4", "C5"],
  chromatic: ["C4", "C#4", "D4", "D#4", "E4", "F4", "F#4", "G4", "G#4", "A4"],
};

export const DRUM_PAD_NAMES = [
  "808 DROP",
  "KICK",
  "SNARE",
  "CLAP",
  "RIM",
  "CH-HAT",
  "OP-HAT",
  "TOM",
  "CHOP 8",
  "ROLL 9!",
];

function createWarmHallImpulse(ctx: AudioContext, seconds = 2.0, decay = 3.0): AudioBuffer {
  const rate = ctx.sampleRate;
  const length = Math.floor(rate * seconds);
  const impulse = ctx.createBuffer(2, length, rate);
  for (let ch = 0; ch < 2; ch++) {
    const data = impulse.getChannelData(ch);
    let lp = 0;
    for (let i = 0; i < length; i++) {
      const env = Math.pow(1 - i / length, decay);
      const white = Math.random() * 2 - 1;
      lp = lp * 0.72 + white * 0.28;
      data[i] = lp * env;
    }
  }
  return impulse;
}

function createNoiseBuffer(ctx: AudioContext, seconds = 1.0): AudioBuffer {
  const rate = ctx.sampleRate;
  const len = Math.floor(rate * seconds);
  const buf = ctx.createBuffer(1, len, rate);
  const data = buf.getChannelData(0);
  for (let i = 0; i < len; i++) {
    data[i] = Math.random() * 2 - 1;
  }
  return buf;
}

function createDriveCurve(amount = 18): Float32Array<ArrayBuffer> {
  const n = 256;
  const buf = new ArrayBuffer(n * 4);
  const curve = new Float32Array(buf);
  for (let i = 0; i < n; i++) {
    const x = (i * 2) / n - 1;
    curve[i] = ((3 + amount) * x * 20 * (Math.PI / 180)) / (Math.PI + amount * Math.abs(x));
  }
  return curve;
}

interface VoiceRoute {
  ctx: AudioContext;
  dryBus: GainNode;
  wetSend: GainNode;
  drumBus: GainNode;
  noiseBuffer: AudioBuffer;
}

function triggerMelodicVoice(
  route: VoiceRoute,
  freq: number,
  digit: number,
  timbre: Exclude<SynthTimbre, "drums">,
  when: number,
  tailSec: number,
  gainScale = 1.0,
  breakcoreAcid = false,
) {
  const { ctx, dryBus, wetSend, noiseBuffer } = route;
  const panVal = (digit - 4.5) * (timbre === "bass" ? 0.015 : 0.065);
  const panner = ctx.createStereoPanner ? ctx.createStereoPanner() : null;
  if (panner) panner.pan.setValueAtTime(panVal, when);

  const filter = ctx.createBiquadFilter();
  filter.type = "lowpass";
  const env = ctx.createGain();

  if (timbre === "bass") {
    const bassFreq = freq > 260 ? freq * 0.25 : freq * 0.5;
    filter.Q.setValueAtTime(breakcoreAcid ? 4.2 : 1.1, when);
    filter.frequency.setValueAtTime(breakcoreAcid ? bassFreq * 7.5 : bassFreq * 4.2, when);
    filter.frequency.exponentialRampToValueAtTime(
      Math.max(120, bassFreq * 1.4),
      when + Math.min(0.42, tailSec * 0.65),
    );

    env.gain.setValueAtTime(0.0001, when);
    env.gain.linearRampToValueAtTime(0.28 * gainScale, when + 0.012);
    env.gain.exponentialRampToValueAtTime(0.0006, when + tailSec);

    const oscSub = ctx.createOscillator();
    oscSub.type = "sine";
    oscSub.frequency.setValueAtTime(bassFreq, when);

    const oscGrowl = ctx.createOscillator();
    oscGrowl.type = breakcoreAcid ? "sawtooth" : "triangle";
    oscGrowl.frequency.setValueAtTime(bassFreq, when);
    oscGrowl.detune.setValueAtTime(breakcoreAcid ? 9 : 4, when);
    const growlGain = ctx.createGain();
    growlGain.gain.value = breakcoreAcid ? 0.42 : 0.34;

    oscSub.connect(filter);
    oscGrowl.connect(growlGain);
    growlGain.connect(filter);
    filter.connect(env);

    env.connect(panner ?? dryBus);
    if (panner) {
      panner.connect(dryBus);
      panner.connect(wetSend);
    }
    oscSub.start(when);
    oscGrowl.start(when);
    oscSub.stop(when + tailSec + 0.04);
    oscGrowl.stop(when + tailSec + 0.04);
    return;
  }

  if (timbre === "guitar") {
    filter.Q.setValueAtTime(1.6, when);
    filter.frequency.setValueAtTime(Math.min(4800, freq * 6.2), when);
    filter.frequency.exponentialRampToValueAtTime(Math.max(360, freq * 1.35), when + 0.24);

    env.gain.setValueAtTime(0.0001, when);
    env.gain.linearRampToValueAtTime(0.2 * gainScale, when + 0.006);
    env.gain.exponentialRampToValueAtTime(0.0005, when + tailSec);

    const oscSaw = ctx.createOscillator();
    oscSaw.type = "sawtooth";
    oscSaw.frequency.setValueAtTime(freq, when);
    const sawGain = ctx.createGain();
    sawGain.gain.value = 0.26;

    const oscTri = ctx.createOscillator();
    oscTri.type = "triangle";
    oscTri.frequency.setValueAtTime(freq, when);
    oscTri.detune.setValueAtTime(3.2, when);

    const pluckNoise = ctx.createBufferSource();
    pluckNoise.buffer = noiseBuffer;
    const pluckBp = ctx.createBiquadFilter();
    pluckBp.type = "bandpass";
    pluckBp.frequency.setValueAtTime(Math.min(3600, freq * 3.5), when);
    const pluckGain = ctx.createGain();
    pluckGain.gain.setValueAtTime(0.08 * gainScale, when);
    pluckGain.gain.exponentialRampToValueAtTime(0.0005, when + 0.022);
    pluckNoise.connect(pluckBp);
    pluckBp.connect(pluckGain);
    pluckGain.connect(filter);

    oscSaw.connect(sawGain);
    sawGain.connect(filter);
    oscTri.connect(filter);
    filter.connect(env);

    if (panner) {
      env.connect(panner);
      panner.connect(dryBus);
      panner.connect(wetSend);
    } else {
      env.connect(dryBus);
      env.connect(wetSend);
    }

    oscSaw.start(when);
    oscTri.start(when);
    pluckNoise.start(when);
    oscSaw.stop(when + tailSec + 0.04);
    oscTri.stop(when + tailSec + 0.04);
    pluckNoise.stop(when + 0.03);
    return;
  }

  filter.Q.setValueAtTime(0.7, when);
  const startCut = timbre === "celesta" ? freq * 6.0 : timbre === "rhodes" ? freq * 4.5 : freq * 3.6;
  const endCut = Math.max(420, freq * 1.35);
  filter.frequency.setValueAtTime(Math.min(5200, startCut), when);
  filter.frequency.exponentialRampToValueAtTime(endCut, when + Math.min(0.6, tailSec * 0.6));

  const peakGain = (timbre === "felt" ? 0.22 : timbre === "rhodes" ? 0.2 : 0.17) * gainScale;
  env.gain.setValueAtTime(0.0001, when);
  env.gain.linearRampToValueAtTime(peakGain, when + 0.016);
  env.gain.exponentialRampToValueAtTime(0.0005, when + tailSec);

  const oscMain = ctx.createOscillator();
  oscMain.type = timbre === "felt" ? "triangle" : "sine";
  oscMain.frequency.setValueAtTime(freq, when);
  oscMain.detune.setValueAtTime(-3.5, when);

  const oscBody = ctx.createOscillator();
  oscBody.type = "sine";
  oscBody.frequency.setValueAtTime(freq, when);
  oscBody.detune.setValueAtTime(3.5, when);
  const bodyGain = ctx.createGain();
  bodyGain.gain.value = 0.55;

  const oscOvertone = ctx.createOscillator();
  oscOvertone.type = "sine";
  oscOvertone.frequency.setValueAtTime(timbre === "celesta" ? freq * 3 : freq * 2, when);
  const overtoneEnv = ctx.createGain();
  overtoneEnv.gain.setValueAtTime(0.0001, when);
  overtoneEnv.gain.linearRampToValueAtTime((timbre === "rhodes" ? 0.09 : 0.07) * gainScale, when + 0.01);
  overtoneEnv.gain.exponentialRampToValueAtTime(
    0.0004,
    when + (timbre === "rhodes" ? 0.22 : tailSec * 0.45),
  );

  oscMain.connect(filter);
  oscBody.connect(bodyGain);
  bodyGain.connect(filter);
  oscOvertone.connect(overtoneEnv);
  overtoneEnv.connect(filter);
  filter.connect(env);

  if (panner) {
    env.connect(panner);
    panner.connect(dryBus);
    panner.connect(wetSend);
  } else {
    env.connect(dryBus);
    env.connect(wetSend);
  }

  oscMain.start(when);
  oscBody.start(when);
  oscOvertone.start(when);
  oscMain.stop(when + tailSec + 0.04);
  oscBody.stop(when + tailSec + 0.04);
  oscOvertone.stop(when + tailSec + 0.04);
}

function triggerDrumVoice(
  route: VoiceRoute,
  hit: DrumHitType,
  when: number,
  velocity = 0.85,
  breakcore = false,
) {
  const { ctx, drumBus, wetSend, noiseBuffer } = route;

  if (hit === "kick" || hit === "sub808") {
    const isSub = hit === "sub808";
    const osc = ctx.createOscillator();
    const g = ctx.createGain();
    osc.type = "sine";
    osc.frequency.setValueAtTime(isSub ? 125 : breakcore ? 185 : 148, when);
    osc.frequency.exponentialRampToValueAtTime(isSub ? 36 : 44, when + (isSub ? 0.14 : breakcore ? 0.08 : 0.1));

    g.gain.setValueAtTime(0.0001, when);
    g.gain.linearRampToValueAtTime((isSub ? 0.7 : 0.62) * velocity, when + 0.004);
    g.gain.exponentialRampToValueAtTime(0.001, when + (isSub ? 0.48 : breakcore ? 0.22 : 0.3));

    osc.connect(g);
    g.connect(drumBus);
    osc.start(when);
    osc.stop(when + (isSub ? 0.5 : 0.32));

    const click = ctx.createOscillator();
    const cg = ctx.createGain();
    click.type = "triangle";
    click.frequency.setValueAtTime(780, when);
    click.frequency.exponentialRampToValueAtTime(110, when + 0.015);
    cg.gain.setValueAtTime(0.24 * velocity, when);
    cg.gain.exponentialRampToValueAtTime(0.001, when + 0.018);
    click.connect(cg);
    cg.connect(drumBus);
    click.start(when);
    click.stop(when + 0.025);
    return;
  }

  if (hit === "snare") {
    const dur = breakcore ? 0.14 : 0.19;
    const body = ctx.createOscillator();
    const bg = ctx.createGain();
    body.type = "triangle";
    body.frequency.setValueAtTime(breakcore ? 225 : 185, when);
    body.frequency.exponentialRampToValueAtTime(125, when + 0.07);
    bg.gain.setValueAtTime(0.26 * velocity, when);
    bg.gain.exponentialRampToValueAtTime(0.001, when + 0.11);
    body.connect(bg);
    bg.connect(drumBus);
    body.start(when);
    body.stop(when + 0.12);

    const noise = ctx.createBufferSource();
    noise.buffer = noiseBuffer;
    const hpf = ctx.createBiquadFilter();
    hpf.type = "highpass";
    hpf.frequency.setValueAtTime(breakcore ? 1400 : 1050, when);
    const ng = ctx.createGain();
    ng.gain.setValueAtTime(0.32 * velocity, when);
    ng.gain.exponentialRampToValueAtTime(0.001, when + dur);
    noise.connect(hpf);
    hpf.connect(ng);
    ng.connect(drumBus);
    ng.connect(wetSend);
    noise.start(when);
    noise.stop(when + dur + 0.02);
    return;
  }

  if (hit === "clap") {
    // 3 коротких микро-всплеска шума дают эффект живого хлопка
    [0, 0.011, 0.022].forEach((offset, idx) => {
      const noise = ctx.createBufferSource();
      noise.buffer = noiseBuffer;
      const bp = ctx.createBiquadFilter();
      bp.type = "bandpass";
      bp.frequency.setValueAtTime(1900, when + offset);
      bp.Q.setValueAtTime(1.4, when + offset);
      const ng = ctx.createGain();
      const tail = idx === 2 ? 0.16 : 0.032;
      ng.gain.setValueAtTime(0.24 * velocity, when + offset);
      ng.gain.exponentialRampToValueAtTime(0.001, when + offset + tail);
      noise.connect(bp);
      bp.connect(ng);
      ng.connect(drumBus);
      ng.connect(wetSend);
      noise.start(when + offset);
      noise.stop(when + offset + tail + 0.02);
    });
    return;
  }

  if (hit === "tom") {
    const osc = ctx.createOscillator();
    const g = ctx.createGain();
    osc.type = "sine";
    osc.frequency.setValueAtTime(210, when);
    osc.frequency.exponentialRampToValueAtTime(92, when + 0.16);
    g.gain.setValueAtTime(0.34 * velocity, when);
    g.gain.exponentialRampToValueAtTime(0.001, when + 0.2);
    osc.connect(g);
    g.connect(drumBus);
    g.connect(wetSend);
    osc.start(when);
    osc.stop(when + 0.22);
    return;
  }

  if (hit === "rim") {
    const osc = ctx.createOscillator();
    const g = ctx.createGain();
    osc.type = "square";
    osc.frequency.setValueAtTime(490, when);
    osc.frequency.exponentialRampToValueAtTime(320, when + 0.028);
    const bp = ctx.createBiquadFilter();
    bp.type = "bandpass";
    bp.frequency.setValueAtTime(1600, when);
    bp.Q.setValueAtTime(2.5, when);
    g.gain.setValueAtTime(0.24 * velocity, when);
    g.gain.exponentialRampToValueAtTime(0.001, when + 0.045);
    osc.connect(bp);
    bp.connect(g);
    g.connect(drumBus);
    g.connect(wetSend);
    osc.start(when);
    osc.stop(when + 0.055);
    return;
  }

  const isCrash = hit === "crash";
  const isOpen = hit === "hat_o";
  const dur = isCrash ? 0.65 : isOpen ? 0.24 : 0.048;
  const noise = ctx.createBufferSource();
  noise.buffer = noiseBuffer;
  const hpf = ctx.createBiquadFilter();
  hpf.type = "highpass";
  hpf.frequency.setValueAtTime(isCrash ? 4800 : 7200, when);

  const g = ctx.createGain();
  g.gain.setValueAtTime((isCrash ? 0.22 : isOpen ? 0.15 : 0.11) * velocity, when);
  g.gain.exponentialRampToValueAtTime(0.0008, when + dur);

  noise.connect(hpf);
  hpf.connect(g);
  g.connect(drumBus);
  if (isCrash || isOpen) g.connect(wetSend);
  noise.start(when);
  noise.stop(when + dur + 0.02);
}

// 10 уникальных драм-пэдов для игры на клавиатуре и Соло-потока (0 и 9 — эффектные сбивки)
function triggerStandaloneDrumPad(route: VoiceRoute, digit: number, when: number, isBc = false) {
  switch (digit) {
    case 0:
      // 0: Глубокий 808 дроп + тихий отскок хэта
      triggerDrumVoice(route, "sub808", when, 1.0, isBc);
      triggerDrumVoice(route, "hat_o", when + 0.06, 0.45, isBc);
      break;
    case 1:
      triggerDrumVoice(route, "kick", when, 0.95, isBc);
      break;
    case 2:
      triggerDrumVoice(route, "snare", when, 0.95, isBc);
      break;
    case 3:
      triggerDrumVoice(route, "clap", when, 0.9, isBc);
      break;
    case 4:
      triggerDrumVoice(route, "rim", when, 0.95, isBc);
      break;
    case 5:
      triggerDrumVoice(route, "hat_c", when, 0.85, isBc);
      break;
    case 6:
      triggerDrumVoice(route, "hat_o", when, 0.85, isBc);
      break;
    case 7:
      triggerDrumVoice(route, "tom", when, 0.9, isBc);
      break;
    case 8:
      // 8: Двойной Amen-чоп (рабочий + призрачный римшот)
      triggerDrumVoice(route, "snare", when, 0.88, true);
      triggerDrumVoice(route, "rim", when + 0.055, 0.72, true);
      triggerDrumVoice(route, "hat_c", when + 0.11, 0.65, true);
      break;
    case 9:
    default:
      // 9: Брейккор-перебивка (дробь 4 ударов + крэш в конце)
      triggerDrumVoice(route, "snare", when, 0.55, true);
      triggerDrumVoice(route, "snare", when + 0.045, 0.68, true);
      triggerDrumVoice(route, "snare", when + 0.09, 0.84, true);
      triggerDrumVoice(route, "kick", when + 0.135, 0.95, true);
      triggerDrumVoice(route, "crash", when + 0.135, 0.82, true);
      break;
  }
}

export function usePiSynth() {
  const ctxRef = useRef<AudioContext | null>(null);
  const masterGainRef = useRef<GainNode | null>(null);
  const dryBusRef = useRef<GainNode | null>(null);
  const wetSendRef = useRef<GainNode | null>(null);
  const drumBusRef = useRef<GainNode | null>(null);
  const drumDriveRef = useRef<WaveShaperNode | null>(null);
  const noiseBufferRef = useRef<AudioBuffer | null>(null);
  const analyserRef = useRef<AnalyserNode | null>(null);
  const noteCountRef = useRef<number>(0);

  const [playMode, setPlayMode] = useState<SynthPlayMode>("solo");
  const [scale, setScale] = useState<SynthScale>("pentatonic");
  const [timbre, setTimbre] = useState<SynthTimbre>("felt");
  const [chordMode, setChordMode] = useState<boolean>(false);
  const [sustain, setSustain] = useState<boolean>(true);
  const [harmonyPad, setHarmonyPad] = useState<boolean>(true);
  const [phrasing, setPhrasing] = useState<boolean>(true);
  const [octaveShift, setOctaveShift] = useState<-1 | 0 | 1>(0);
  const [bpm, setBpm] = useState<number>(126);
  const [volume, setVolume] = useState<number>(0.48);
  const [isPlaying, setIsPlaying] = useState<boolean>(false);
  const [stepIndex, setStepIndex] = useState<number>(0);
  const [activeDigit, setActiveDigit] = useState<number | null>(null);
  const [isTriggerPulse, setIsTriggerPulse] = useState<boolean>(false);
  const [trackActivity, setTrackActivity] = useState({
    lead: false,
    guitar: false,
    bass: false,
    drums: false,
  });

  const ensureRoute = useCallback((): VoiceRoute | null => {
    if (!ctxRef.current) {
      const AudioCtx =
        window.AudioContext ||
        (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
      const ctx = new AudioCtx();

      const master = ctx.createGain();
      master.gain.value = volume;

      const compressor = ctx.createDynamicsCompressor();
      compressor.threshold.setValueAtTime(-14, ctx.currentTime);
      compressor.knee.setValueAtTime(12, ctx.currentTime);
      compressor.ratio.setValueAtTime(6, ctx.currentTime);
      compressor.attack.setValueAtTime(0.003, ctx.currentTime);
      compressor.release.setValueAtTime(0.18, ctx.currentTime);

      const dryBus = ctx.createGain();
      dryBus.gain.value = 0.85;

      const wetSend = ctx.createGain();
      wetSend.gain.value = 0.34;
      const convolver = ctx.createConvolver();
      convolver.buffer = createWarmHallImpulse(ctx, 2.0, 3.0);

      const drumBus = ctx.createGain();
      drumBus.gain.value = 0.72;
      const drumDrive = ctx.createWaveShaper();
      drumDrive.curve = createDriveCurve(0);
      drumDrive.oversample = "2x";

      const analyser = ctx.createAnalyser();
      analyser.fftSize = 256;

      dryBus.connect(compressor);
      wetSend.connect(convolver);
      convolver.connect(compressor);
      drumBus.connect(drumDrive);
      drumDrive.connect(compressor);
      compressor.connect(master);
      master.connect(analyser);
      analyser.connect(ctx.destination);

      ctxRef.current = ctx;
      masterGainRef.current = master;
      dryBusRef.current = dryBus;
      wetSendRef.current = wetSend;
      drumBusRef.current = drumBus;
      drumDriveRef.current = drumDrive;
      noiseBufferRef.current = createNoiseBuffer(ctx, 1.0);
      analyserRef.current = analyser;
    }

    if (ctxRef.current.state === "suspended") {
      void ctxRef.current.resume();
    }

    if (
      !ctxRef.current ||
      !dryBusRef.current ||
      !wetSendRef.current ||
      !drumBusRef.current ||
      !noiseBufferRef.current
    ) {
      return null;
    }

    return {
      ctx: ctxRef.current,
      dryBus: dryBusRef.current,
      wetSend: wetSendRef.current,
      drumBus: drumBusRef.current,
      noiseBuffer: noiseBufferRef.current,
    };
  }, [volume]);

  useEffect(() => {
    if (masterGainRef.current && ctxRef.current) {
      masterGainRef.current.gain.setTargetAtTime(volume, ctxRef.current.currentTime, 0.03);
    }
  }, [volume]);

  useEffect(() => {
    if (wetSendRef.current && ctxRef.current) {
      const targetWet = playMode === "breakcore" ? 0.18 : sustain ? 0.36 : 0.14;
      wetSendRef.current.gain.setTargetAtTime(targetWet, ctxRef.current.currentTime, 0.05);
    }
    if (drumDriveRef.current) {
      drumDriveRef.current.curve = createDriveCurve(playMode === "breakcore" ? 26 : 3);
    }
  }, [playMode, sustain]);

  const playNote = useCallback(
    (
      digit: number,
      isBackdoorTrigger = false,
      opts?: { gainScale?: number; tailScale?: number; restOnly?: boolean },
    ) => {
      const safeDigit = Math.abs(digit) % 10;
      if (opts?.restOnly) {
        setActiveDigit(safeDigit);
        setIsTriggerPulse(false);
        return;
      }
      const route = ensureRoute();
      if (!route) return;

      const now = route.ctx.currentTime;
      if (timbre === "drums") {
        triggerStandaloneDrumPad(route, safeDigit, now, playMode === "breakcore");
        if (isBackdoorTrigger) {
          triggerDrumVoice(route, "crash", now + 0.02, 0.85, true);
        }
        setActiveDigit(safeDigit);
        setIsTriggerPulse(isBackdoorTrigger);
        setTrackActivity({ lead: false, guitar: false, bass: false, drums: true });
        return;
      }

      const freqs = SCALE_FREQS[scale];
      const octMult = Math.pow(2, octaveShift);
      const baseFreq = (freqs[safeDigit] ?? 440) * octMult;
      const speedScale = bpm > 190 ? 0.72 : 1.0;
      const dynGain = opts?.gainScale ?? 1.0;
      const dynTail = opts?.tailScale ?? 1.0;
      const tailSec = (sustain ? 1.55 : 0.55) * speedScale * dynTail;

      if (chordMode && timbre !== "bass") {
        // Консонантное трёзвучие (ступени d, d+2, d+4) с живым арпеджио 14 мс
        const steps = [safeDigit, (safeDigit + 2) % 10, (safeDigit + 4) % 10];
        steps.forEach((st, idx) => {
          const f = (freqs[st] ?? baseFreq / octMult) * octMult;
          triggerMelodicVoice(
            route,
            idx > 0 && f <= baseFreq ? f * 2 : f,
            st,
            timbre,
            now + idx * 0.014,
            tailSec * (idx === 0 ? 1.05 : 0.92),
            (idx === 0 ? 0.85 : 0.62) * dynGain,
            false,
          );
        });
      } else {
        triggerMelodicVoice(route, baseFreq, safeDigit, timbre, now, tailSec, dynGain, false);
      }

      noteCountRef.current += 1;
      if (harmonyPad && timbre !== "bass" && noteCountRef.current % 4 === 1) {
        triggerMelodicVoice(route, baseFreq, safeDigit, "bass", now, 1.9, 0.55 * dynGain, false);
      }

      if (isBackdoorTrigger) {
        triggerMelodicVoice(route, baseFreq * 1.5, safeDigit, "celesta", now, 1.05, 0.75, false);
        triggerDrumVoice(route, "rim", now, 0.7, false);
      }

      setActiveDigit(safeDigit);
      setIsTriggerPulse(isBackdoorTrigger);
      setTrackActivity({
        lead: timbre !== "guitar" && timbre !== "bass",
        guitar: timbre === "guitar",
        bass: timbre === "bass",
        drums: isBackdoorTrigger,
      });
    },
    [bpm, chordMode, ensureRoute, harmonyPad, octaveShift, playMode, scale, sustain, timbre],
  );

  const playEnsembleTick = useCallback(
    (payload: EnsembleStepPayload) => {
      const route = ensureRoute();
      if (!route) return;

      const { ctx } = route;
      const now = ctx.currentTime;
      const isBc = playMode === "breakcore";
      const subStep = payload.step % 16;
      const sixteenthSec = Math.max(0.06, 60 / Math.max(70, bpm) / (isBc ? 2 : 1));
      const freqs = SCALE_FREQS[scale];
      const octMult = Math.pow(2, octaveShift);

      let hitLead = false;
      let hitGuitar = false;
      let hitBass = false;
      let hitDrums = false;
      let anyTrigger = false;

      if (payload.lead && !payload.lead.muted) {
        const d = Math.abs(payload.lead.digit) % 10;
        const f = (freqs[d] ?? 440) * octMult;
        const leadVoice: Exclude<SynthTimbre, "drums"> =
          timbre === "guitar" || timbre === "bass" || timbre === "drums" ? "felt" : timbre;
        const leadPlays = !isBc || subStep % 2 === 0 || payload.lead.trigger;
        if (leadPlays) {
          if (chordMode && !isBc) {
            const steps = [d, (d + 2) % 10, (d + 4) % 10];
            steps.forEach((st, idx) => {
              const cf = (freqs[st] ?? f / octMult) * octMult;
              triggerMelodicVoice(
                route,
                idx > 0 && cf <= f ? cf * 2 : cf,
                st,
                leadVoice,
                now + idx * 0.015,
                sustain ? 1.45 : 0.55,
                idx === 0 ? 0.78 : 0.52,
                false,
              );
            });
          } else {
            triggerMelodicVoice(
              route,
              f,
              d,
              leadVoice,
              now,
              isBc ? 0.52 : sustain ? 1.45 : 0.55,
              isBc ? 0.65 : 0.88,
              false,
            );
          }
          hitLead = true;
        }
        if (payload.lead.trigger) {
          anyTrigger = true;
          triggerMelodicVoice(route, f * 1.5, d, "celesta", now, 0.9, 0.7, false);
        }
        setActiveDigit(d);
      }

      if (payload.guitar && !payload.guitar.muted) {
        const rawD = Math.abs(payload.guitar.digit);
        const d = rawD % 10;
        const isSep = rawD === 10;
        const baseF = (freqs[d] ?? 392) * octMult;
        const gFreq = isSep ? baseF * 2 : baseF;
        if (!isBc || subStep % 2 === 1 || isSep) {
          triggerMelodicVoice(
            route,
            gFreq,
            d,
            "guitar",
            now,
            isBc ? 0.45 : 1.25,
            isSep ? 0.9 : 0.74,
            false,
          );
          hitGuitar = true;
        }
      }

      if (payload.bass && !payload.bass.muted) {
        const d = Math.abs(payload.bass.digit) % 10;
        const bFreq = freqs[d] ?? 261.63;
        const bassPlays = isBc
          ? subStep % 4 === 0 || subStep % 4 === 2 || d >= 7
          : subStep % 2 === 0;
        if (bassPlays) {
          triggerMelodicVoice(
            route,
            bFreq,
            d,
            "bass",
            now,
            isBc ? sixteenthSec * 2.4 : 1.5,
            isBc ? 0.92 : 0.78,
            isBc && (d >= 7 || Boolean(payload.bass.trigger)),
          );
          hitBass = true;
        }
      }

      if (payload.drums && !payload.drums.muted) {
        const d = Math.abs(payload.drums.digit) % 10;
        const carry = Boolean(payload.drums.carry);
        const trig = Boolean(payload.drums.trigger);
        if (carry || trig) anyTrigger = true;

        if (isBc) {
          const amenKick =
            subStep === 0 || subStep === 2 || subStep === 10 || (d === 8 && subStep % 4 === 1);
          const amenSnare =
            subStep === 4 || subStep === 12 || subStep === 7 || subStep === 9 || subStep === 15;

          if (amenKick) {
            triggerDrumVoice(route, "kick", now, 0.95, true);
            if (d >= 7) {
              triggerDrumVoice(route, "kick", now + sixteenthSec * 0.5, 0.7, true);
            }
            hitDrums = true;
          }

          if (carry || trig || d === 9) {
            const bursts = carry || trig ? 4 : 3;
            const stepDt = Math.max(0.028, sixteenthSec / bursts);
            for (let b = 0; b < bursts; b++) {
              triggerDrumVoice(route, "snare", now + b * stepDt, 0.55 + b * 0.13, true);
            }
            triggerDrumVoice(route, carry || trig ? "crash" : "hat_o", now, 0.85, true);
            hitDrums = true;
          } else if (amenSnare) {
            const ghost = subStep === 7 || subStep === 9 || subStep === 15;
            triggerDrumVoice(route, "snare", now, ghost ? 0.45 : 0.92, true);
            hitDrums = true;
          } else {
            triggerDrumVoice(route, d >= 6 ? "hat_o" : "hat_c", now, 0.68, true);
            hitDrums = true;
          }
        } else {
          if (subStep % 4 === 0 || (subStep === 10 && d >= 5)) {
            triggerDrumVoice(route, "kick", now, 0.72, false);
            hitDrums = true;
          }
          if (subStep === 4 || subStep === 12) {
            triggerDrumVoice(route, "snare", now, 0.65, false);
            hitDrums = true;
          }
          if (carry || trig || d === 9) {
            triggerStandaloneDrumPad(route, d === 0 ? 0 : 9, now, false);
            hitDrums = true;
          } else {
            triggerDrumVoice(route, d === 0 ? "hat_o" : "hat_c", now, 0.5, false);
            hitDrums = true;
          }
        }
      }

      setIsTriggerPulse(anyTrigger);
      setTrackActivity({
        lead: hitLead,
        guitar: hitGuitar,
        bass: hitBass,
        drums: hitDrums,
      });
    },
    [bpm, chordMode, ensureRoute, octaveShift, playMode, scale, sustain, timbre],
  );

  useEffect(() => {
    return () => {
      if (ctxRef.current) {
        void ctxRef.current.close().catch(() => {});
        ctxRef.current = null;
      }
    };
  }, []);

  return {
    playMode,
    setPlayMode,
    scale,
    setScale,
    timbre,
    setTimbre,
    chordMode,
    setChordMode,
    sustain,
    setSustain,
    harmonyPad,
    setHarmonyPad,
    phrasing,
    setPhrasing,
    octaveShift,
    setOctaveShift,
    bpm,
    setBpm,
    volume,
    setVolume,
    isPlaying,
    setIsPlaying,
    stepIndex,
    setStepIndex,
    activeDigit,
    setActiveDigit,
    isTriggerPulse,
    trackActivity,
    playNote,
    playEnsembleTick,
    analyserRef,
  };
}
