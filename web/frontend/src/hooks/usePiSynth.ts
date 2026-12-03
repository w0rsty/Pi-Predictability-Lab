import { useCallback, useEffect, useRef, useState } from "react";

export type SynthScale = "pentatonic" | "minor" | "lydian" | "chromatic";
export type SynthTimbre = "felt" | "rhodes" | "celesta";

// Подобраны консонантные интервалы, чтобы любые переходы цифр звучали слитно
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

// Генерация мягкого стерео-импульса концертного зала без внешних аудиофайлов
function createWarmHallImpulse(ctx: AudioContext, seconds = 2.1, decay = 2.8): AudioBuffer {
  const rate = ctx.sampleRate;
  const length = Math.floor(rate * seconds);
  const impulse = ctx.createBuffer(2, length, rate);
  for (let ch = 0; ch < 2; ch++) {
    const data = impulse.getChannelData(ch);
    let lp = 0;
    for (let i = 0; i < length; i++) {
      const env = Math.pow(1 - i / length, decay);
      const white = Math.random() * 2 - 1;
      // Сглаживание верхних частот убирает резкий металлический призвук
      lp = lp * 0.72 + white * 0.28;
      data[i] = lp * env;
    }
  }
  return impulse;
}

export function usePiSynth() {
  const ctxRef = useRef<AudioContext | null>(null);
  const masterGainRef = useRef<GainNode | null>(null);
  const dryBusRef = useRef<GainNode | null>(null);
  const wetSendRef = useRef<GainNode | null>(null);
  const analyserRef = useRef<AnalyserNode | null>(null);
  const noteCountRef = useRef<number>(0);

  const [scale, setScale] = useState<SynthScale>("pentatonic");
  const [timbre, setTimbre] = useState<SynthTimbre>("felt");
  const [sustain, setSustain] = useState<boolean>(true);
  const [harmonyPad, setHarmonyPad] = useState<boolean>(true);
  const [bpm, setBpm] = useState<number>(126);
  const [volume, setVolume] = useState<number>(0.48);
  const [isPlaying, setIsPlaying] = useState<boolean>(false);
  const [stepIndex, setStepIndex] = useState<number>(0);
  const [activeDigit, setActiveDigit] = useState<number | null>(null);
  const [isTriggerPulse, setIsTriggerPulse] = useState<boolean>(false);

  const ensureContext = useCallback(() => {
    if (!ctxRef.current) {
      const AudioCtx =
        window.AudioContext ||
        (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
      const ctx = new AudioCtx();

      const master = ctx.createGain();
      master.gain.value = volume;

      // Мягкий компрессор склеивает аккорды и защищает от перегруза
      const compressor = ctx.createDynamicsCompressor();
      compressor.threshold.setValueAtTime(-16, ctx.currentTime);
      compressor.knee.setValueAtTime(18, ctx.currentTime);
      compressor.ratio.setValueAtTime(3.5, ctx.currentTime);
      compressor.attack.setValueAtTime(0.008, ctx.currentTime);
      compressor.release.setValueAtTime(0.24, ctx.currentTime);

      const dryBus = ctx.createGain();
      dryBus.gain.value = 0.85;

      const wetSend = ctx.createGain();
      wetSend.gain.value = 0.34;
      const convolver = ctx.createConvolver();
      convolver.buffer = createWarmHallImpulse(ctx, 2.0, 3.0);

      const analyser = ctx.createAnalyser();
      analyser.fftSize = 256;

      dryBus.connect(compressor);
      wetSend.connect(convolver);
      convolver.connect(compressor);
      compressor.connect(master);
      master.connect(analyser);
      analyser.connect(ctx.destination);

      ctxRef.current = ctx;
      masterGainRef.current = master;
      dryBusRef.current = dryBus;
      wetSendRef.current = wetSend;
      analyserRef.current = analyser;
    }
    if (ctxRef.current.state === "suspended") {
      void ctxRef.current.resume();
    }
    return ctxRef.current;
  }, [volume]);

  useEffect(() => {
    if (masterGainRef.current && ctxRef.current) {
      masterGainRef.current.gain.setTargetAtTime(volume, ctxRef.current.currentTime, 0.03);
    }
  }, [volume]);

  useEffect(() => {
    if (wetSendRef.current && ctxRef.current) {
      wetSendRef.current.gain.setTargetAtTime(sustain ? 0.36 : 0.14, ctxRef.current.currentTime, 0.05);
    }
  }, [sustain]);

  const playNote = useCallback(
    (digit: number, isBackdoorTrigger = false) => {
      const safeDigit = Math.abs(digit) % 10;
      const ctx = ensureContext();
      const dryBus = dryBusRef.current;
      const wetSend = wetSendRef.current;
      if (!dryBus || !wetSend) return;

      const now = ctx.currentTime;
      const freqs = SCALE_FREQS[scale];
      const baseFreq = freqs[safeDigit] ?? 440;

      // Панорамируем ноты слева направо, как клавиши рояля
      const panVal = (safeDigit - 4.5) * 0.065;
      const panner = ctx.createStereoPanner ? ctx.createStereoPanner() : null;
      if (panner) panner.pan.setValueAtTime(panVal, now);

      const speedScale = bpm > 190 ? 0.72 : 1.0;
      const tailSec = (sustain ? 1.55 : 0.55) * speedScale;

      const filter = ctx.createBiquadFilter();
      filter.type = "lowpass";
      filter.Q.setValueAtTime(0.7, now);
      const startCut = timbre === "celesta" ? baseFreq * 6.0 : timbre === "rhodes" ? baseFreq * 4.5 : baseFreq * 3.6;
      const endCut = Math.max(420, baseFreq * 1.35);
      filter.frequency.setValueAtTime(Math.min(5200, startCut), now);
      filter.frequency.exponentialRampToValueAtTime(endCut, now + Math.min(0.65, tailSec * 0.6));

      const env = ctx.createGain();
      const peakGain = timbre === "felt" ? 0.24 : timbre === "rhodes" ? 0.22 : 0.18;
      env.gain.setValueAtTime(0.0001, now);
      env.gain.linearRampToValueAtTime(peakGain, now + 0.018);
      env.gain.exponentialRampToValueAtTime(0.0006, now + tailSec);

      // Основной голос + мягкий детюн-унисон для живого тела ноты
      const oscMain = ctx.createOscillator();
      oscMain.type = timbre === "felt" ? "triangle" : "sine";
      oscMain.frequency.setValueAtTime(baseFreq, now);
      oscMain.detune.setValueAtTime(-3.5, now);

      const oscBody = ctx.createOscillator();
      oscBody.type = "sine";
      oscBody.frequency.setValueAtTime(baseFreq, now);
      oscBody.detune.setValueAtTime(3.5, now);
      const bodyGain = ctx.createGain();
      bodyGain.gain.value = 0.55;

      // Вторая / четвёртая гармоника в зависимости от выбранного тембра
      const oscOvertone = ctx.createOscillator();
      oscOvertone.type = "sine";
      oscOvertone.frequency.setValueAtTime(timbre === "celesta" ? baseFreq * 3 : baseFreq * 2, now);
      const overtoneEnv = ctx.createGain();
      overtoneEnv.gain.setValueAtTime(0.0001, now);
      overtoneEnv.gain.linearRampToValueAtTime(timbre === "rhodes" ? 0.09 : 0.075, now + 0.01);
      overtoneEnv.gain.exponentialRampToValueAtTime(0.0004, now + (timbre === "rhodes" ? 0.22 : tailSec * 0.45));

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

      oscMain.start(now);
      oscBody.start(now);
      oscOvertone.start(now);
      oscMain.stop(now + tailSec + 0.05);
      oscBody.stop(now + tailSec + 0.05);
      oscOvertone.stop(now + tailSec + 0.05);

      // Тёплая басовая опора каждые 4 шага собирает разрозненные цифры в единую гармонию
      noteCountRef.current += 1;
      if (harmonyPad && noteCountRef.current % 4 === 1) {
        const bassOsc = ctx.createOscillator();
        const bassFilter = ctx.createBiquadFilter();
        const bassEnv = ctx.createGain();
        bassOsc.type = "sine";
        bassOsc.frequency.setValueAtTime(baseFreq * 0.5, now);
        bassFilter.type = "lowpass";
        bassFilter.frequency.setValueAtTime(420, now);

        bassEnv.gain.setValueAtTime(0.0001, now);
        bassEnv.gain.linearRampToValueAtTime(0.14, now + 0.08);
        bassEnv.gain.exponentialRampToValueAtTime(0.0005, now + 2.1);

        bassOsc.connect(bassFilter);
        bassFilter.connect(bassEnv);
        bassEnv.connect(dryBus);
        bassEnv.connect(wetSend);
        bassOsc.start(now);
        bassOsc.stop(now + 2.15);
      }

      // Благородная квинта при срабатывании крипто-закладки вместо резкого писка
      if (isBackdoorTrigger) {
        const chimeOsc = ctx.createOscillator();
        const chimeEnv = ctx.createGain();
        chimeOsc.type = "sine";
        chimeOsc.frequency.setValueAtTime(baseFreq * 1.5, now);
        chimeEnv.gain.setValueAtTime(0.0001, now);
        chimeEnv.gain.linearRampToValueAtTime(0.16, now + 0.015);
        chimeEnv.gain.exponentialRampToValueAtTime(0.0005, now + 1.1);
        chimeOsc.connect(chimeEnv);
        chimeEnv.connect(dryBus);
        chimeEnv.connect(wetSend);
        chimeOsc.start(now);
        chimeOsc.stop(now + 1.15);
      }

      setActiveDigit(safeDigit);
      setIsTriggerPulse(isBackdoorTrigger);
    },
    [bpm, ensureContext, harmonyPad, scale, sustain, timbre]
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
    scale,
    setScale,
    timbre,
    setTimbre,
    sustain,
    setSustain,
    harmonyPad,
    setHarmonyPad,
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
    playNote,
    analyserRef,
  };
}
