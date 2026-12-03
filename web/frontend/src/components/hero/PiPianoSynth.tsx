import { useEffect, useMemo, useRef, useState } from "react";
import { Pause, Play, RotateCcw, Volume2, X } from "lucide-react";
import {
  DRUM_PAD_NAMES,
  SCALE_NOTE_NAMES,
  type SynthPlayMode,
  type SynthScale,
  type SynthTimbre,
  usePiSynth,
} from "../../hooks/usePiSynth";
import type { LabData, ThemeMode } from "../../types/lab";
import { animateKeyPress, animateSpinOnce } from "../../utils/animeMotion";

export type PianoStreamKey =
  | "true_pi"
  | "rational_1_97"
  | "e_cf"
  | "champernowne"
  | "csprng_backdoor"
  | "custom";

type TrackChannel = "lead" | "guitar" | "bass" | "drums";

interface TrackConfig {
  stream: PianoStreamKey;
  muted: boolean;
}

const DEFAULT_ENSEMBLE_TRACKS: Record<TrackChannel, TrackConfig> = {
  lead: { stream: "true_pi", muted: false },
  guitar: { stream: "e_cf", muted: false },
  bass: { stream: "rational_1_97", muted: false },
  drums: { stream: "champernowne", muted: false },
};

const TRACK_META: Array<{ id: TrackChannel; label: string; hint: string }> = [
  { id: "lead", label: "Клавиши", hint: "Пианино / лид" },
  { id: "guitar", label: "Гитара", hint: "Щипковый перебор" },
  { id: "bass", label: "Бас", hint: "Бас-линия" },
  { id: "drums", label: "Барабаны", hint: "Ударные + champ_carry" },
];

// Детекция переноса разряда (9 -> 0/1) в последовательности
function isCarryTransition(digits: number[], idx: number): boolean {
  if (digits.length < 2) return false;
  const prevIdx = (idx - 1 + digits.length) % digits.length;
  const prevD = digits[prevIdx];
  const curD = digits[idx];
  return prevD === 9 && (curD === 0 || curD === 1);
}

interface PiPianoSynthProps {
  samples: LabData["samples"];
  theme: ThemeMode;
  externalStream?: {
    label: string;
    digits: number[];
    mask?: number[] | null;
  } | null;
  onClearExternalStream?: () => void;
  activeStreamOverride?: PianoStreamKey;
}

const STREAM_OPTIONS: Array<{ key: Exclude<PianoStreamKey, "custom">; label: string }> = [
  { key: "true_pi", label: "π (H₀)" },
  { key: "rational_1_97", label: "1/97 (P=96)" },
  { key: "e_cf", label: "e_cf" },
  { key: "champernowne", label: "Champernowne" },
  { key: "csprng_backdoor", label: "Backdoor (t-24, t-7)" },
];

const TAPE_OFFSETS = Array.from({ length: 41 }, (_, i) => i - 20);

export function PiPianoSynth({
  samples,
  externalStream = null,
  onClearExternalStream,
  activeStreamOverride,
}: PiPianoSynthProps) {
  const synth = usePiSynth();
  const [streamKey, setStreamKey] = useState<PianoStreamKey>("true_pi");
  const [tracks, setTracks] = useState<Record<TrackChannel, TrackConfig>>(DEFAULT_ENSEMBLE_TRACKS);
  const [heldKeys, setHeldKeys] = useState<Set<number>>(() => new Set());
  const scopeRef = useRef<HTMLCanvasElement | null>(null);
  const keysGridRef = useRef<HTMLDivElement | null>(null);
  const resetIconRef = useRef<SVGSVGElement | null>(null);

  useEffect(() => {
    if (synth.activeDigit === null || !keysGridRef.current) return;
    const keyBtn = keysGridRef.current.querySelector<HTMLElement>(
      `[data-piano-key='${synth.activeDigit}']`,
    );
    return animateKeyPress(keyBtn);
  }, [synth.activeDigit, synth.stepIndex]);

  useEffect(() => {
    if (activeStreamOverride) {
      setStreamKey(activeStreamOverride);
      setTracks((prev) => ({
        ...prev,
        lead: { ...prev.lead, stream: activeStreamOverride },
      }));
      synth.setStepIndex(0);
    }
  }, [activeStreamOverride]);

  const resolveStream = useMemo(
    () => (keyArg: PianoStreamKey) => {
      if (keyArg === "custom" && externalStream) {
        return externalStream;
      }
      const key = keyArg === "custom" ? "true_pi" : keyArg;
      const s = samples[key];
      return {
        label: STREAM_OPTIONS.find((o) => o.key === key)?.label ?? key,
        digits: s.digits,
        mask: "mask" in s ? s.mask : null,
      };
    },
    [externalStream, samples],
  );

  const currentStream = useMemo(
    () => resolveStream(synth.playMode === "solo" ? streamKey : tracks.lead.stream),
    [resolveStream, streamKey, synth.playMode, tracks.lead.stream],
  );

  useEffect(() => {
    if (!synth.isPlaying) return;
    const isBc = synth.playMode === "breakcore";
    const intervalMs = isBc
      ? Math.max(70, Math.round(30_000 / synth.bpm))
      : Math.max(90, Math.round(60_000 / synth.bpm));

    const timer = window.setInterval(() => {
      synth.setStepIndex((prev) => {
        if (synth.playMode === "solo") {
          const idx = prev % currentStream.digits.length;
          const d = currentStream.digits[idx];
          const trig = currentStream.mask ? currentStream.mask[idx] === 1 : false;
          synth.playNote(d, trig);
          return (idx + 1) % currentStream.digits.length;
        }

        const leadSrc = resolveStream(tracks.lead.stream);
        const guitarSrc = resolveStream(tracks.guitar.stream);
        const bassSrc = resolveStream(tracks.bass.stream);
        const drumsSrc = resolveStream(tracks.drums.stream);

        const lIdx = prev % leadSrc.digits.length;
        const gIdx = prev % guitarSrc.digits.length;
        const bIdx = prev % bassSrc.digits.length;
        const dIdx = prev % drumsSrc.digits.length;

        const dCarry = isCarryTransition(drumsSrc.digits, dIdx);
        const dTrig = drumsSrc.mask ? drumsSrc.mask[dIdx] === 1 : false;

        synth.playEnsembleTick({
          step: prev,
          lead: {
            digit: leadSrc.digits[lIdx] ?? 0,
            trigger: leadSrc.mask ? leadSrc.mask[lIdx] === 1 : false,
            muted: tracks.lead.muted,
          },
          guitar: {
            digit: guitarSrc.digits[gIdx] ?? 0,
            trigger: guitarSrc.mask ? guitarSrc.mask[gIdx] === 1 : false,
            muted: tracks.guitar.muted,
          },
          bass: {
            digit: bassSrc.digits[bIdx] ?? 0,
            trigger: bassSrc.mask ? bassSrc.mask[bIdx] === 1 : false,
            muted: tracks.bass.muted,
          },
          drums: {
            digit: drumsSrc.digits[dIdx] ?? 0,
            carry: dCarry,
            trigger: dTrig,
            muted: tracks.drums.muted,
          },
        });
        return prev + 1;
      });
    }, intervalMs);
    return () => window.clearInterval(timer);
  }, [
    currentStream,
    resolveStream,
    synth.bpm,
    synth.isPlaying,
    synth.playEnsembleTick,
    synth.playMode,
    synth.playNote,
    synth.setStepIndex,
    tracks,
  ]);

  const handleModeSwitch = (nextMode: SynthPlayMode) => {
    synth.setPlayMode(nextMode);
    if (nextMode === "breakcore") {
      if (synth.bpm < 160) synth.setBpm(174);
    } else if (nextMode === "ensemble" && synth.bpm > 155) {
      synth.setBpm(122);
    }
  };

  useEffect(() => {
    const isIgnored = (target: EventTarget | null) => {
      const el = target as HTMLElement | null;
      return Boolean(
        el && (el.tagName === "INPUT" || el.tagName === "TEXTAREA" || el.tagName === "SELECT"),
      );
    };

    const onKeyDown = (e: KeyboardEvent) => {
      if (isIgnored(e.target) || e.repeat) return;
      if (e.key >= "0" && e.key <= "9") {
        const d = Number(e.key);
        setHeldKeys((prev) => {
          const next = new Set(prev);
          next.add(d);
          return next;
        });
        const keyBtn = keysGridRef.current?.querySelector<HTMLElement>(`[data-piano-key='${d}']`);
        animateKeyPress(keyBtn);
        synth.playNote(d, false);
      }
    };

    const onKeyUp = (e: KeyboardEvent) => {
      if (e.key >= "0" && e.key <= "9") {
        const d = Number(e.key);
        setHeldKeys((prev) => {
          if (!prev.has(d)) return prev;
          const next = new Set(prev);
          next.delete(d);
          return next;
        });
      }
    };

    const onBlur = () => setHeldKeys(new Set());

    window.addEventListener("keydown", onKeyDown);
    window.addEventListener("keyup", onKeyUp);
    window.addEventListener("blur", onBlur);
    return () => {
      window.removeEventListener("keydown", onKeyDown);
      window.removeEventListener("keyup", onKeyUp);
      window.removeEventListener("blur", onBlur);
    };
  }, [synth.playNote]);

  // Живой OLED мини-осциллограф внутри тёмного корпуса синтезатора
  useEffect(() => {
    let raf = 0;
    const buf = new Uint8Array(128);
    const renderScope = () => {
      const canvas = scopeRef.current;
      if (canvas) {
        const ctx = canvas.getContext("2d");
        if (ctx) {
          const w = canvas.width;
          const h = canvas.height;
          ctx.clearRect(0, 0, w, h);
          ctx.strokeStyle = "rgba(239, 233, 222, 0.12)";
          ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.moveTo(0, h / 2);
          ctx.lineTo(w, h / 2);
          ctx.stroke();

          const analyser = synth.analyserRef.current;
          ctx.strokeStyle = synth.isTriggerPulse ? "#DF6244" : "#EFE9DE";
          ctx.lineWidth = 1.4;
          ctx.beginPath();
          if (analyser) {
            analyser.getByteTimeDomainData(buf);
            for (let i = 0; i < buf.length; i++) {
              const x = (i / (buf.length - 1)) * w;
              const y = ((buf[i] - 128) / 128) * (h * 0.42) + h / 2;
              if (i === 0) ctx.moveTo(x, y);
              else ctx.lineTo(x, y);
            }
          } else {
            ctx.moveTo(0, h / 2);
            ctx.lineTo(w, h / 2);
          }
          ctx.stroke();
        }
      }
      raf = requestAnimationFrame(renderScope);
    };
    raf = requestAnimationFrame(renderScope);
    return () => cancelAnimationFrame(raf);
  }, [synth.analyserRef, synth.isTriggerPulse]);

  const noteNames = SCALE_NOTE_NAMES[synth.scale];
  const len = Math.max(1, currentStream.digits.length);
  const centerIdx = synth.stepIndex === 0 ? 0 : (synth.stepIndex - 1 + len) % len;

  return (
    <section className="hardware-device overflow-hidden">
      {/* Передняя панель синтезатора */}
      <div className="flex flex-wrap items-center justify-between gap-4 border-b border-[var(--device-rule)] px-5 py-4">
        <div>
          <div className="font-sans text-xs text-[var(--device-ink-2)]">
            Сонификация последовательностей · Web Audio API
          </div>
          <h2 className="mt-0.5 font-serif text-xl font-medium text-[var(--device-ink)]">
            Пианино π: звук шума против алгоритма
          </h2>
        </div>

        {/* Утопленный OLED мини-осциллограф */}
        <div className="hardware-well hidden items-center gap-3 rounded-[4px] px-3 py-1 sm:flex">
          <canvas ref={scopeRef} width={140} height={30} className="block h-[30px] w-[140px]" />
          <div className="flex items-center gap-1.5 font-sans text-[11px] text-[var(--device-ink-2)]">
            <span
              className="h-1.5 w-1.5 rounded-full transition-shadow"
              style={{
                backgroundColor: synth.isTriggerPulse ? "var(--dev-signal)" : "var(--device-ink-muted)",
                boxShadow: synth.isTriggerPulse ? "0 0 6px var(--dev-signal)" : "none",
              }}
            />
            Колокольчик закладки
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {/* Режим звучания: Соло / Ансамбль / Брейккор */}
          <div className="flex rounded-[4px] border border-[var(--device-rule-strong)] bg-[var(--device-well)] p-0.5 font-mono text-[11px]">
            {(
              [
                { id: "solo", label: "Соло" },
                { id: "ensemble", label: "Ансамбль" },
                { id: "breakcore", label: "Брейккор" },
              ] as const
            ).map((m) => (
              <button
                key={m.id}
                type="button"
                data-testid={`piano-mode-${m.id}`}
                onClick={() => handleModeSwitch(m.id)}
                className={`rounded-[3px] px-2.5 py-1 transition-colors ${
                  synth.playMode === m.id
                    ? m.id === "breakcore"
                      ? "bg-[var(--dev-signal)] font-medium text-white"
                      : "bg-[var(--device-ink)] font-medium text-[var(--device-bg)]"
                    : "text-[var(--device-ink-2)] hover:text-[var(--device-ink)]"
                }`}
              >
                {m.label}
              </button>
            ))}
          </div>

          <select
            aria-label="Тембр инструмента"
            value={synth.timbre}
            onChange={(e) => synth.setTimbre(e.target.value as SynthTimbre)}
            className="device-select"
          >
            <option value="felt">Felt Piano</option>
            <option value="rhodes">Rhodes</option>
            <option value="guitar">Акуст. гитара</option>
            <option value="bass">Бас-гитара</option>
            <option value="celesta">Челеста</option>
            <option value="drums">Барабаны (Пэды 0–9)</option>
          </select>

          <select
            aria-label="Музыкальный строй"
            value={synth.scale}
            onChange={(e) => synth.setScale(e.target.value as SynthScale)}
            className="device-select"
          >
            <option value="pentatonic">Пентатоника</option>
            <option value="minor">Неоклассика Минор</option>
            <option value="lydian">Лидийский</option>
            <option value="chromatic">Хроматика</option>
          </select>

          <button
            type="button"
            onClick={() => synth.setIsPlaying((v) => !v)}
            data-testid="piano-play-btn"
            className={`flex items-center gap-1.5 rounded-[4px] px-3.5 py-1.5 font-sans text-xs font-medium transition-colors ${
              synth.isPlaying
                ? "bg-[var(--dev-signal)] text-white"
                : "bg-[var(--device-ink)] text-[var(--device-bg)]"
            }`}
          >
            {synth.isPlaying ? <Pause className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />}
            {synth.isPlaying ? "Стоп" : "Слушать поток"}
          </button>

          <button
            type="button"
            onClick={() => {
              animateSpinOnce(resetIconRef.current, -360, 480);
              synth.setIsPlaying(false);
              synth.setStepIndex(0);
              synth.setActiveDigit(null);
            }}
            aria-label="Сброс позиции синтезатора"
            className="rounded-[4px] border border-[var(--device-rule)] bg-[var(--device-well)] p-1.5 text-[var(--device-ink-2)] hover:text-[var(--device-ink)]"
          >
            <RotateCcw ref={resetIconRef} className="h-3.5 w-3.5" />
          </button>
        </div>
      </div>

      {/* Селектор ряда и ручки BPM / громкости */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--device-rule)] bg-[var(--device-elevated)]/45 px-5 py-2.5">
        {synth.playMode === "solo" ? (
          <div className="flex flex-wrap items-center gap-1.5">
            {STREAM_OPTIONS.map((opt) => (
              <button
                key={opt.key}
                type="button"
                onClick={() => {
                  setStreamKey(opt.key);
                  synth.setStepIndex(0);
                }}
                className={`rounded-[3px] border px-2.5 py-1 font-mono text-[11px] transition-colors ${
                  streamKey === opt.key
                    ? "border-[var(--dev-signal)] bg-[var(--device-well)] font-medium text-[var(--device-ink)]"
                    : "border-transparent text-[var(--device-ink-2)] hover:text-[var(--device-ink)]"
                }`}
              >
                {opt.label}
              </button>
            ))}
            {externalStream && (
              <span className="inline-flex items-center overflow-hidden rounded-[3px] border border-[var(--dev-signal)]">
                <button
                  type="button"
                  onClick={() => {
                    setStreamKey("custom");
                    synth.setStepIndex(0);
                  }}
                  className={`px-2.5 py-1 font-mono text-[11px] ${
                    streamKey === "custom"
                      ? "bg-[var(--dev-signal)] text-white"
                      : "text-[var(--dev-signal)]"
                  }`}
                >
                  Из песочницы: {externalStream.label}
                </button>
                {onClearExternalStream && (
                  <button
                    type="button"
                    aria-label="Убрать пользовательский поток"
                    onClick={() => {
                      onClearExternalStream();
                      setStreamKey("true_pi");
                      synth.setStepIndex(0);
                    }}
                    className="bg-[var(--device-well)] px-1.5 py-1 text-[var(--device-ink-muted)] hover:text-[var(--device-ink)]"
                  >
                    <X className="h-3 w-3" />
                  </button>
                )}
              </span>
            )}
          </div>
        ) : (
          <div className="font-mono text-[11px] text-[var(--device-ink-2)]">
            {synth.playMode === "breakcore"
              ? "Брейккор: 16-е доли · Amen-дроби и Reese-бас по champ_carry (9→0/1) и закладкам"
              : "Ансамбль: 4 независимых математических потока звучат одновременно"}
          </div>
        )}

        <div className="flex flex-wrap items-center gap-3 font-sans text-xs text-[var(--device-ink-2)]">
          <button
            type="button"
            onClick={() => synth.setChordMode((v) => !v)}
            title="Играть аккордами (трезвучия 1–3–5 при нажатии одной клавиши)"
            className={`rounded-[3px] border px-2 py-0.5 font-mono text-[11px] transition-colors ${
              synth.chordMode
                ? "border-[var(--dev-signal)]/70 bg-[var(--device-well)] text-[var(--device-ink)]"
                : "border-[var(--device-rule)] text-[var(--device-ink-muted)] hover:text-[var(--device-ink)]"
            }`}
          >
            Аккорды
          </button>
          <button
            type="button"
            onClick={() => synth.setSustain((v) => !v)}
            title="Педаль сустейна и мягкий концертный зал"
            className={`rounded-[3px] border px-2 py-0.5 font-mono text-[11px] transition-colors ${
              synth.sustain
                ? "border-[var(--dev-signal)]/70 bg-[var(--device-well)] text-[var(--device-ink)]"
                : "border-[var(--device-rule)] text-[var(--device-ink-muted)] hover:text-[var(--device-ink)]"
            }`}
          >
            Педаль
          </button>
          <button
            type="button"
            onClick={() => synth.setHarmonyPad((v) => !v)}
            title="Тёплая басовая опора каждые 4 шага"
            className={`rounded-[3px] border px-2 py-0.5 font-mono text-[11px] transition-colors ${
              synth.harmonyPad
                ? "border-[var(--dev-signal)]/70 bg-[var(--device-well)] text-[var(--device-ink)]"
                : "border-[var(--device-rule)] text-[var(--device-ink-muted)] hover:text-[var(--device-ink)]"
            }`}
          >
            Бас-опора
          </button>
          <label className="flex items-center gap-2.5">
            <span className="font-mono text-[11px] tabular-nums">BPM {synth.bpm}</span>
            <input
              type="range"
              min={70}
              max={280}
              step={6}
              value={synth.bpm}
              onChange={(e) => synth.setBpm(Number(e.target.value))}
              className="instrument-slider w-20"
            />
          </label>
          <label className="flex items-center gap-2">
            <Volume2 className="h-3.5 w-3.5 text-[var(--device-ink-muted)]" />
            <input
              type="range"
              min={0}
              max={0.8}
              step={0.05}
              value={synth.volume}
              onChange={(e) => synth.setVolume(Number(e.target.value))}
              className="instrument-slider w-16"
            />
          </label>
        </div>
      </div>

      {/* 4-канальный микшер в режимах Ансамбль и Брейккор */}
      {synth.playMode !== "solo" && (
        <div className="mx-5 mt-4 grid grid-cols-1 gap-2 sm:grid-cols-2 lg:grid-cols-4">
          {TRACK_META.map((ch) => {
            const cfg = tracks[ch.id];
            const active = synth.trackActivity[ch.id] && !cfg.muted;
            return (
              <div
                key={ch.id}
                className="hardware-well flex flex-col gap-2 rounded-[4px] border border-[var(--device-rule)] px-3 py-2.5"
              >
                <div className="flex items-center justify-between gap-2">
                  <div className="flex items-center gap-2">
                    <span
                      className="h-2 w-2 rounded-full transition-all"
                      style={{
                        backgroundColor: cfg.muted
                          ? "var(--dev-led-off)"
                          : active
                            ? "var(--dev-signal)"
                            : "var(--dev-led-on)",
                        boxShadow: active ? "0 0 8px var(--dev-signal)" : "none",
                      }}
                    />
                    <span className="font-sans text-xs font-medium text-[var(--device-ink)]">
                      {ch.label}
                    </span>
                  </div>
                  <button
                    type="button"
                    onClick={() =>
                      setTracks((prev) => ({
                        ...prev,
                        [ch.id]: { ...prev[ch.id], muted: !prev[ch.id].muted },
                      }))
                    }
                    className={`rounded-[2px] border px-1.5 py-0.5 font-mono text-[10px] ${
                      cfg.muted
                        ? "border-[var(--device-rule)] text-[var(--device-ink-muted)]"
                        : "border-[var(--dev-signal)]/60 text-[var(--device-ink)]"
                    }`}
                  >
                    {cfg.muted ? "MUTE" : "ON"}
                  </button>
                </div>

                <div className="flex items-center justify-between gap-2">
                  <span className="text-[10px] text-[var(--device-ink-muted)]">{ch.hint}</span>
                  <select
                    aria-label={`Поток для ${ch.label}`}
                    value={cfg.stream}
                    onChange={(e) =>
                      setTracks((prev) => ({
                        ...prev,
                        [ch.id]: { ...prev[ch.id], stream: e.target.value as PianoStreamKey },
                      }))
                    }
                    className="device-select py-0.5 text-[11px]"
                  >
                    {STREAM_OPTIONS.map((opt) => (
                      <option key={opt.key} value={opt.key}>
                        {opt.label}
                      </option>
                    ))}
                    {externalStream && <option value="custom">Свой поток</option>}
                  </select>
                </div>
              </div>
            );
          })}
        </div>
      )}

      {/* Утопленный OLED-экран ленты цифр во всю ширину */}
      <div className="hardware-well tape-edge-fade mx-5 mt-4 overflow-hidden rounded-[4px] py-2">
        <div className="flex items-center justify-center gap-1 font-mono text-xs tabular-nums">
          {TAPE_OFFSETS.map((offset) => {
            const idx = (centerIdx + offset + len) % len;
            const d = currentStream.digits[idx] ?? 0;
            const isCurrent = offset === 0;
            const isTrig = currentStream.mask ? currentStream.mask[idx] === 1 : false;
            return (
              <span
                key={offset}
                className={`inline-flex h-6 w-[26px] shrink-0 items-center justify-center rounded-[2px] transition-colors ${
                  isCurrent
                    ? "border border-[var(--dev-signal)] bg-[#DF6244]/15 font-semibold text-[var(--device-ink)]"
                    : isTrig
                      ? "font-semibold text-[var(--dev-signal)]"
                      : Math.abs(offset) <= 4
                        ? "text-[var(--device-ink-2)]"
                        : "text-[var(--device-ink-muted)]"
                }`}
              >
                {d === 10 ? ";" : d}
              </span>
            );
          })}
        </div>
      </div>

      {/* Клавиши слоновой кости с объёмной фаской внутри тёмного лотка */}
      <div className="p-5 pt-4">
        <div ref={keysGridRef} className="hardware-well grid grid-cols-5 gap-2 rounded-[6px] p-2.5 sm:grid-cols-10">
          {Array.from({ length: 10 }, (_, digit) => {
            const isChordGhost =
              synth.chordMode &&
              synth.timbre !== "drums" &&
              synth.timbre !== "bass" &&
              synth.activeDigit !== null &&
              ((synth.activeDigit + 2) % 10 === digit || (synth.activeDigit + 4) % 10 === digit);
            const active = synth.activeDigit === digit || heldKeys.has(digit) || isChordGhost;
            const isDrumFillKey = synth.timbre === "drums" && (digit === 0 || digit === 9);
            const padLabel = synth.timbre === "drums" ? DRUM_PAD_NAMES[digit] : noteNames[digit];
            return (
              <button
                key={digit}
                type="button"
                data-piano-key={digit}
                data-testid={`piano-key-${digit}`}
                onClick={(e) => {
                  animateKeyPress(e.currentTarget);
                  synth.playNote(digit, false);
                }}
                style={{
                  background: active
                    ? "linear-gradient(180deg, #E2DDD2 0%, #D5CFC2 100%)"
                    : "linear-gradient(180deg, #F6F3EC 0%, #EAE5DA 100%)",
                  boxShadow: active
                    ? "inset 0 2px 5px rgba(24, 22, 20, 0.28)"
                    : "inset 0 1px 0 rgba(255, 255, 255, 0.9), 0 1px 2px rgba(0, 0, 0, 0.45)",
                }}
                className={`flex h-[132px] flex-col items-center justify-between rounded-[4px] border border-[#ABA395] py-3 transition-transform duration-75 select-none ${
                  active
                    ? "translate-y-[3px] border-b-[2px] border-b-[#9E9688]"
                    : "border-b-[5px] border-b-[#B8B1A3] hover:brightness-[1.02]"
                }`}
              >
                {/* Круглое отверстие LED-индикатора */}
                <span
                  className="h-[6px] w-[6px] rounded-full border border-[#181614]/20 transition-all"
                  style={{
                    backgroundColor: active ? "#DF6244" : "#8E877C",
                    boxShadow: active ? "0 0 6px rgba(223, 98, 68, 0.85)" : "inset 0 1px 1px rgba(0,0,0,0.4)",
                  }}
                />

                <div className="flex flex-col items-center gap-0.5">
                  <span
                    className={`font-mono text-[10px] ${
                      isDrumFillKey ? "font-semibold text-[#BF4328]" : "text-[#6E665C]"
                    }`}
                  >
                    {padLabel}
                  </span>
                  <span
                    className={`font-mono text-lg font-semibold tabular-nums ${
                      active ? "text-[#BF4328]" : "text-[#181614]"
                    }`}
                  >
                    {digit}
                  </span>
                </div>
              </button>
            );
          })}
        </div>
      </div>
    </section>
  );
}
