import { useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { Pause, Play, RotateCcw } from "lucide-react";
import type { LabData, ThemeMode } from "../../types/lab";
import { MathTex } from "../ui/MathTex";

export type WalkPresetKey =
  | "true_pi"
  | "rational_1_97"
  | "champernowne"
  | "e_cf"
  | "csprng_backdoor";

interface RandomWalkCanvasProps {
  samples?: LabData["samples"];
  customSequence?: {
    label: string;
    digits: number[];
    mask?: number[] | null;
    radix: number;
  };
  theme: ThemeMode;
  height?: number;
  /** Правая встроенная приборная панель (для широкоформатной сцены на Главной). */
  sidePanel?: (activeMeta: {
    preset: WalkPresetKey;
    label: string;
    hint: string;
    presetButtons: ReactNode;
  }) => ReactNode;
}

const PRESETS: Array<{ key: WalkPresetKey; label: string; hint: string }> = [
  { key: "true_pi", label: "π (H₀)", hint: "Броуновское блуждание" },
  { key: "rational_1_97", label: "1/97 (P=96)", hint: "Замкнутый симметричный цикл" },
  { key: "champernowne", label: "Champernowne", hint: "Направленные дуги счётчика" },
  { key: "e_cf", label: "e_cf", hint: "Регулярная лестница [1; 2k, 1]" },
  { key: "csprng_backdoor", label: "Backdoor", hint: "Импульсы триггеров (t-24, t-7)" },
];

export function RandomWalkCanvas({
  samples,
  customSequence,
  theme,
  height = 360,
  sidePanel,
}: RandomWalkCanvasProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const containerRef = useRef<HTMLDivElement | null>(null);
  const [preset, setPreset] = useState<WalkPresetKey>("true_pi");
  const [speed, setSpeed] = useState<number>(18);
  const [zoom, setZoom] = useState<number>(1.0);
  const [showPiGhost, setShowPiGhost] = useState<boolean>(true);
  const [showSqrtN, setShowSqrtN] = useState<boolean>(true);
  const [isPlaying, setIsPlaying] = useState<boolean>(() => {
    if (typeof window !== "undefined") {
      return !window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    }
    return true;
  });
  const [cursor, setCursor] = useState<number>(220);
  const [resetNonce, setResetNonce] = useState<number>(0);
  const lastUiSyncRef = useRef<number>(0);
  const zoomRef = useRef<number>(1.0);
  const panRef = useRef<{ x: number; y: number }>({ x: 0, y: 0 });
  const dragRef = useRef<{ active: boolean; startX: number; startY: number; origX: number; origY: number }>({
    active: false,
    startX: 0,
    startY: 0,
    origX: 0,
    origY: 0,
  });

  const activeSeq = useMemo(() => {
    if (customSequence) return customSequence;
    if (!samples) {
      return { label: "π", digits: [1, 4, 1, 5, 9, 2, 6, 5, 3, 5], mask: null, radix: 10 };
    }
    const s = samples[preset];
    return {
      label: PRESETS.find((p) => p.key === preset)?.label ?? preset,
      digits: s.digits,
      mask: "mask" in s ? s.mask : null,
      radix: s.radix,
    };
  }, [customSequence, preset, samples]);

  const points = useMemo(() => {
    const digits = activeSeq.digits;
    const n = Math.min(digits.length, 2200);
    const pts = new Float32Array((n + 1) * 2);
    let x = 0;
    let y = 0;
    pts[0] = 0;
    pts[1] = 0;
    const stepAngle = (2 * Math.PI) / Math.max(activeSeq.radix, 2);
    for (let i = 0; i < n; i++) {
      const ang = digits[i] * stepAngle - Math.PI / 2;
      x += Math.cos(ang);
      y += Math.sin(ang);
      pts[(i + 1) * 2] = x;
      pts[(i + 1) * 2 + 1] = y;
    }
    return { pts, count: n };
  }, [activeSeq]);

  const piPoints = useMemo(() => {
    const piDigits = samples?.true_pi?.digits;
    if (!piDigits || (!customSequence && preset === "true_pi")) return null;
    const n = Math.min(piDigits.length, points.count);
    const pts = new Float32Array((n + 1) * 2);
    let x = 0;
    let y = 0;
    pts[0] = 0;
    pts[1] = 0;
    const stepAngle = (2 * Math.PI) / 10;
    for (let i = 0; i < n; i++) {
      const ang = piDigits[i] * stepAngle - Math.PI / 2;
      x += Math.cos(ang);
      y += Math.sin(ang);
      pts[(i + 1) * 2] = x;
      pts[(i + 1) * 2 + 1] = y;
    }
    return { pts, count: n };
  }, [customSequence, points.count, preset, samples?.true_pi?.digits]);

  useEffect(() => {
    const nextCursor = Math.min(180, points.count);
    cursorRef.current = nextCursor;
    setCursor(nextCursor);
  }, [points.count, preset, customSequence]);

  const cursorRef = useRef<number>(cursor);
  const camRef = useRef({ minX: -6, maxX: 6, minY: -6, maxY: 6 });

  useEffect(() => {
    camRef.current = { minX: -5, maxX: 5, minY: -5, maxY: 5 };
    panRef.current = { x: 0, y: 0 };
    zoomRef.current = 1.0;
    setZoom(1.0);
  }, [preset, customSequence]);

  useEffect(() => {
    let rafId = 0;
    let resizeRaf = 0;
    let lastTime = performance.now();

    const draw = (now: number) => {
      const dt = Math.min(0.05, (now - lastTime) / 1000);
      lastTime = now;

      if (isPlaying) {
        const next = cursorRef.current + speed * dt * 3.5;
        cursorRef.current = next >= points.count ? 12 : next;
        if (now - lastUiSyncRef.current >= 100) {
          lastUiSyncRef.current = now;
          setCursor(Math.floor(cursorRef.current));
        }
      }

      const canvas = canvasRef.current;
      const box = containerRef.current;
      if (canvas && box) {
        const dpr = Math.min(window.devicePixelRatio || 1, 2);
        const w = Math.max(1, box.clientWidth);
        const h = height;
        if (canvas.width !== Math.floor(w * dpr) || canvas.height !== Math.floor(h * dpr)) {
          canvas.width = Math.floor(w * dpr);
          canvas.height = Math.floor(h * dpr);
        }
        const ctx = canvas.getContext("2d");
        if (ctx) {
          ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
          ctx.clearRect(0, 0, w, h);

          const drawN = Math.max(2, Math.min(points.count, Math.floor(cursorRef.current)));
          const pts = points.pts;
          let minX = pts[0];
          let maxX = pts[0];
          let minY = pts[1];
          let maxY = pts[1];
          for (let i = 1; i <= drawN; i++) {
            const px = pts[i * 2];
            const py = pts[i * 2 + 1];
            if (px < minX) minX = px;
            if (px > maxX) maxX = px;
            if (py < minY) minY = py;
            if (py > maxY) maxY = py;
          }
          const pad = Math.max(2.5, Math.max(maxX - minX, maxY - minY) * 0.14);
          const cam = camRef.current;
          const lerp = isPlaying ? 0.12 : 1;
          cam.minX += (minX - pad - cam.minX) * lerp;
          cam.maxX += (maxX + pad - cam.maxX) * lerp;
          cam.minY += (minY - pad - cam.minY) * lerp;
          cam.maxY += (maxY + pad - cam.maxY) * lerp;

          const spanX = Math.max(4, cam.maxX - cam.minX);
          const spanY = Math.max(4, cam.maxY - cam.minY);
          const scale = (Math.min((w - 32) / spanX, (h - 32) / spanY)) * zoomRef.current;
          const cx = w / 2 - ((cam.minX + cam.maxX) / 2) * scale + panRef.current.x;
          const cy = h / 2 - ((cam.minY + cam.maxY) / 2) * scale + panRef.current.y;

          // Прибор всегда в тёмном утопленном экране (#121110 / #080707)
          ctx.strokeStyle = "rgba(239, 233, 222, 0.08)";
          ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.moveTo(cx, 0);
          ctx.lineTo(cx, h);
          ctx.moveTo(0, cy);
          ctx.lineTo(w, cy);
          ctx.stroke();

          // Теоретический радиус Рэлея √N для случайного блуждания
          if (showSqrtN && drawN >= 4) {
            const rayleighRadius = Math.sqrt(drawN) * scale;
            if (rayleighRadius >= 6 && rayleighRadius <= Math.max(w, h) * 2) {
              ctx.save();
              ctx.strokeStyle = "rgba(239, 233, 222, 0.20)";
              ctx.lineWidth = 1;
              ctx.setLineDash([4, 4]);
              ctx.beginPath();
              ctx.arc(cx, cy, rayleighRadius, 0, Math.PI * 2);
              ctx.stroke();
              ctx.setLineDash([]);
              ctx.restore();
            }
          }

          // Полупрозрачная фоновая траектория эталона π для наглядного сравнения
          if (showPiGhost && piPoints) {
            const ghostN = Math.min(drawN, piPoints.count);
            if (ghostN >= 2) {
              ctx.strokeStyle = "rgba(94, 158, 168, 0.30)";
              ctx.lineWidth = 1.15;
              ctx.beginPath();
              ctx.moveTo(cx + piPoints.pts[0] * scale, cy + piPoints.pts[1] * scale);
              for (let i = 1; i <= ghostN; i++) {
                ctx.lineTo(cx + piPoints.pts[i * 2] * scale, cy + piPoints.pts[i * 2 + 1] * scale);
              }
              ctx.stroke();

              const gx = cx + piPoints.pts[ghostN * 2] * scale;
              const gy = cy + piPoints.pts[ghostN * 2 + 1] * scale;
              ctx.fillStyle = "rgba(126, 178, 187, 0.72)";
              ctx.beginPath();
              ctx.arc(gx, gy, 2.2, 0, Math.PI * 2);
              ctx.fill();
              ctx.font = "10px 'JetBrains Mono', monospace";
              ctx.fillText("π", gx + 5, gy - 4);
            }
          }

          ctx.strokeStyle = "rgba(239, 233, 222, 0.16)";
          ctx.beginPath();
          for (let tx = 24; tx < w; tx += 24) {
            const tickLen = tx % 96 === 0 ? 5 : 2.5;
            ctx.moveTo(tx, 0);
            ctx.lineTo(tx, tickLen);
            ctx.moveTo(tx, h);
            ctx.lineTo(tx, h - tickLen);
          }
          for (let ty = 24; ty < h; ty += 24) {
            const tickLen = ty % 96 === 0 ? 5 : 2.5;
            ctx.moveTo(0, ty);
            ctx.lineTo(tickLen, ty);
            ctx.moveTo(w, ty);
            ctx.lineTo(w - tickLen, ty);
          }
          ctx.stroke();

          const isH1 =
            !customSequence &&
            (preset === "rational_1_97" || preset === "champernowne" || preset === "e_cf");
          const isCrypto = !customSequence && preset === "csprng_backdoor";
          // Научно-картографическая палитра внутри тёмного экрана плоттера:
          // H0 -> прусский сине-зелёный (94,158,168), H1 -> терракота (223,98,68), Crypto -> охра (212,161,72)
          const strokeRgb = isH1
            ? "223, 98, 68"
            : isCrypto
              ? "212, 161, 72"
              : "126, 178, 187";
          const signalColor = isCrypto ? "#D4A148" : "#DF6244";

          const glowWindow = 40;
          const oldEnd = Math.max(0, drawN - glowWindow);
          ctx.lineCap = "round";
          ctx.lineJoin = "round";

          if (oldEnd > 1) {
            const oldBuckets = 6;
            const step = Math.max(1, Math.ceil(oldEnd / oldBuckets));
            for (let b = 0; b < oldBuckets; b++) {
              const sIdx = b * step;
              const eIdx = Math.min(oldEnd, (b + 1) * step);
              if (sIdx >= eIdx) break;
              const alpha = 0.16 + (b / oldBuckets) * 0.30;
              ctx.strokeStyle = `rgba(${strokeRgb}, ${alpha.toFixed(2)})`;
              ctx.lineWidth = 1.05;
              ctx.beginPath();
              ctx.moveTo(cx + pts[sIdx * 2] * scale, cy + pts[sIdx * 2 + 1] * scale);
              for (let i = sIdx + 1; i <= eIdx; i++) {
                ctx.lineTo(cx + pts[i * 2] * scale, cy + pts[i * 2 + 1] * scale);
              }
              ctx.stroke();
            }
          }

          const freshStart = Math.max(0, drawN - glowWindow);
          for (let i = freshStart; i < drawN; i++) {
            const t = (i - freshStart) / Math.max(1, drawN - freshStart);
            const alpha = 0.48 + t * 0.48;
            ctx.strokeStyle = `rgba(${strokeRgb}, ${alpha.toFixed(2)})`;
            ctx.lineWidth = 1.3 + t * 0.7;
            ctx.beginPath();
            ctx.moveTo(cx + pts[i * 2] * scale, cy + pts[i * 2 + 1] * scale);
            ctx.lineTo(cx + pts[(i + 1) * 2] * scale, cy + pts[(i + 1) * 2 + 1] * scale);
            ctx.stroke();
          }

          if (activeSeq.mask) {
            for (let i = 0; i < drawN; i++) {
              if (activeSeq.mask[i] === 1) {
                const tx = cx + pts[(i + 1) * 2] * scale;
                const ty = cy + pts[(i + 1) * 2 + 1] * scale;
                ctx.fillStyle = "#DF6244";
                ctx.beginPath();
                ctx.arc(tx, ty, 3.1, 0, Math.PI * 2);
                ctx.fill();
              }
            }
          }

          ctx.fillStyle = "rgba(239, 233, 222, 0.45)";
          ctx.beginPath();
          ctx.arc(cx, cy, 2.2, 0, Math.PI * 2);
          ctx.fill();

          const hx = cx + pts[drawN * 2] * scale;
          const hy = cy + pts[drawN * 2 + 1] * scale;
          ctx.strokeStyle = "rgba(223, 98, 68, 0.55)";
          ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.moveTo(hx - 9, hy);
          ctx.lineTo(hx - 3.5, hy);
          ctx.moveTo(hx + 3.5, hy);
          ctx.lineTo(hx + 9, hy);
          ctx.moveTo(hx, hy - 9);
          ctx.lineTo(hx, hy - 3.5);
          ctx.moveTo(hx, hy + 3.5);
          ctx.lineTo(hx, hy + 9);
          ctx.stroke();

          ctx.fillStyle = signalColor;
          ctx.beginPath();
          ctx.arc(hx, hy, 3.6, 0, Math.PI * 2);
          ctx.fill();
        }
      }

      if (isPlaying) {
        rafId = requestAnimationFrame(draw);
      }
    };

    rafId = requestAnimationFrame(draw);
    let ro: ResizeObserver | null = null;
    if (typeof ResizeObserver !== "undefined" && containerRef.current) {
      ro = new ResizeObserver(() => {
        if (!isPlaying && !resizeRaf) {
          resizeRaf = requestAnimationFrame((ts) => {
            resizeRaf = 0;
            draw(ts);
          });
        }
      });
      ro.observe(containerRef.current);
    }
    return () => {
      cancelAnimationFrame(rafId);
      if (resizeRaf) cancelAnimationFrame(resizeRaf);
      ro?.disconnect();
    };
  }, [
    activeSeq.mask,
    customSequence,
    height,
    isPlaying,
    piPoints,
    points,
    preset,
    resetNonce,
    showPiGhost,
    showSqrtN,
    speed,
    theme,
    zoom,
  ]);

  const activePresetMeta = PRESETS.find((p) => p.key === preset);
  const clampedCur = Math.min(cursor, points.count);
  const curXVal = points.pts[clampedCur * 2] ?? 0;
  const curYVal = points.pts[clampedCur * 2 + 1] ?? 0;
  const curR = Math.hypot(curXVal, curYVal).toFixed(1);
  const sqrtN = Math.sqrt(Math.max(1, clampedCur)).toFixed(1);

  const presetButtons = !customSequence ? (
    <div className="flex flex-wrap gap-1.5">
      {PRESETS.map((p) => {
        const active = preset === p.key;
        return (
          <button
            key={p.key}
            type="button"
            onClick={() => setPreset(p.key)}
            className={`rounded-[3px] border px-2.5 py-1 font-mono text-[11px] transition-colors ${
              active
                ? "border-[var(--dev-signal)] bg-[var(--device-well)] font-medium text-[var(--device-ink)]"
                : "border-[var(--device-rule)] text-[var(--device-ink-2)] hover:border-[var(--device-rule-strong)] hover:text-[var(--device-ink)]"
            }`}
          >
            {p.label}
          </button>
        );
      })}
    </div>
  ) : null;

  return (
    <div className="hardware-device overflow-hidden">
      <div className={sidePanel ? "grid lg:grid-cols-[1.85fr_1fr]" : "flex flex-col"}>
        {/* Основной блок плоттера */}
        <div
          className={`flex flex-col ${
            sidePanel ? "border-b border-[var(--device-rule)] lg:border-r lg:border-b-0" : ""
          }`}
        >
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--device-rule)] px-4 py-3">
            <div className="flex items-center gap-2 text-xs">
              <span className="font-sans font-medium text-[var(--device-ink)]">
                Плоттер траектории
              </span>
              <span className="text-[var(--device-ink-muted)]">·</span>
              <MathTex
                tex={
                  activeSeq.radix === 10
                    ? "\\theta_d = 36^\\circ \\cdot d"
                    : `\\theta_d = \\frac{360^\\circ}{${activeSeq.radix}} \\cdot d`
                }
                className="text-xs text-[var(--device-ink-2)]"
              />
            </div>
            <div className="font-mono text-[11px] tabular-nums text-[var(--device-ink-2)]">
              R = {curR} · √N = {sqrtN} · {cursor}/{points.count}
            </div>
          </div>

          {!sidePanel && !customSequence && (
            <div className="border-b border-[var(--device-rule)] bg-[var(--device-elevated)]/50 px-4 py-2">
              {presetButtons}
            </div>
          )}

          <div
            ref={containerRef}
            onPointerDown={(e) => {
              dragRef.current = {
                active: true,
                startX: e.clientX,
                startY: e.clientY,
                origX: panRef.current.x,
                origY: panRef.current.y,
              };
              e.currentTarget.setPointerCapture(e.pointerId);
            }}
            onPointerMove={(e) => {
              if (!dragRef.current.active) return;
              panRef.current = {
                x: dragRef.current.origX + (e.clientX - dragRef.current.startX),
                y: dragRef.current.origY + (e.clientY - dragRef.current.startY),
              };
              if (!isPlaying) setResetNonce((n) => n + 1);
            }}
            onPointerUp={(e) => {
              dragRef.current.active = false;
              if (e.currentTarget.hasPointerCapture(e.pointerId)) {
                e.currentTarget.releasePointerCapture(e.pointerId);
              }
            }}
            onPointerCancel={() => {
              dragRef.current.active = false;
            }}
            onWheel={(e) => {
              if (!e.ctrlKey && !e.metaKey) return;
              e.preventDefault();
              const factor = e.deltaY < 0 ? 1.15 : 0.87;
              const nextZ = Math.max(0.4, Math.min(6.0, Number((zoomRef.current * factor).toFixed(2))));
              zoomRef.current = nextZ;
              setZoom(nextZ);
            }}
            title="Перетащите для сдвига; Ctrl/⌘ + колесо для масштаба"
            className="hardware-well relative w-full cursor-grab border-x-0 border-y-0 select-none active:cursor-grabbing"
            style={{ height }}
          >
            <canvas ref={canvasRef} className="block h-full w-full" />
            <div className="pointer-events-none absolute bottom-3 left-4 font-sans text-xs text-[var(--device-ink-2)]">
              {customSequence ? customSequence.label : activePresetMeta?.hint}
            </div>
          </div>

          <div className="flex flex-wrap items-center justify-between gap-3 border-t border-[var(--device-rule)] px-4 py-2.5">
            <div className="flex flex-wrap items-center gap-2">
              <button
                type="button"
                onClick={() => setIsPlaying((v) => !v)}
                className="flex items-center gap-1.5 rounded-[4px] border border-[var(--device-rule-strong)] bg-[var(--device-well)] px-3 py-1 font-sans text-xs text-[var(--device-ink)] transition-colors hover:border-[var(--device-ink)]"
              >
                {isPlaying ? <Pause className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />}
                {isPlaying ? "Пауза" : "Пуск"}
              </button>
              <button
                type="button"
                onClick={() => {
                  cursorRef.current = 12;
                  panRef.current = { x: 0, y: 0 };
                  zoomRef.current = 1.0;
                  setZoom(1.0);
                  setCursor(12);
                  setResetNonce((n) => n + 1);
                }}
                aria-label="Сбросить траекторию"
                className="flex items-center gap-1 rounded-[4px] border border-[var(--device-rule)] px-2.5 py-1 font-sans text-xs text-[var(--device-ink-2)] transition-colors hover:text-[var(--device-ink)]"
              >
                <RotateCcw className="h-3.5 w-3.5" />
                Сброс
              </button>
              <div className="inline-flex items-center overflow-hidden rounded-[3px] border border-[var(--device-rule)] bg-[var(--device-well)] font-mono text-[11px]">
                <button
                  type="button"
                  aria-label="Уменьшить масштаб плоттера"
                  onClick={() => {
                    const nextZ = Math.max(0.4, Number((zoomRef.current / 1.25).toFixed(2)));
                    zoomRef.current = nextZ;
                    setZoom(nextZ);
                  }}
                  className="px-2 py-0.5 text-[var(--device-ink-2)] hover:text-[var(--device-ink)]"
                >
                  −
                </button>
                <button
                  type="button"
                  aria-label="Сбросить масштаб 1:1"
                  onClick={() => {
                    panRef.current = { x: 0, y: 0 };
                    zoomRef.current = 1.0;
                    setZoom(1.0);
                    setResetNonce((n) => n + 1);
                  }}
                  className="border-x border-[var(--device-rule)] px-2 py-0.5 text-[var(--device-ink)] hover:text-[var(--dev-signal)]"
                >
                  {zoom === 1 ? "1:1" : `${zoom.toFixed(1)}×`}
                </button>
                <button
                  type="button"
                  aria-label="Увеличить масштаб плоттера"
                  onClick={() => {
                    const nextZ = Math.min(6.0, Number((zoomRef.current * 1.25).toFixed(2)));
                    zoomRef.current = nextZ;
                    setZoom(nextZ);
                  }}
                  className="px-2 py-0.5 text-[var(--device-ink-2)] hover:text-[var(--device-ink)]"
                >
                  +
                </button>
              </div>
            </div>

            <div className="flex flex-wrap items-center gap-3">
              {samples?.true_pi && (customSequence || preset !== "true_pi") && (
                <button
                  type="button"
                  onClick={() => setShowPiGhost((v) => !v)}
                  className={`rounded-[3px] border px-2 py-0.5 font-mono text-[11px] transition-all active:translate-y-[1px] ${
                    showPiGhost
                      ? "border-[var(--dev-h0)]/70 bg-[var(--device-well)] text-[var(--dev-h0)]"
                      : "border-[var(--device-rule)] text-[var(--device-ink-muted)] hover:text-[var(--device-ink)]"
                  }`}
                >
                  Эталон π
                </button>
              )}
              <button
                type="button"
                onClick={() => setShowSqrtN((v) => !v)}
                className={`rounded-[3px] border px-2 py-0.5 font-mono text-[11px] transition-all active:translate-y-[1px] ${
                  showSqrtN
                    ? "border-[var(--device-rule-strong)] bg-[var(--device-well)] text-[var(--device-ink)]"
                    : "border-[var(--device-rule)] text-[var(--device-ink-muted)] hover:text-[var(--device-ink)]"
                }`}
              >
                Кольцо √N
              </button>
              <label className="flex items-center gap-2 font-sans text-xs text-[var(--device-ink-2)]">
                <span>Скорость</span>
                <input
                  type="range"
                  min={4}
                  max={45}
                  value={speed}
                  onChange={(e) => setSpeed(Number(e.target.value))}
                  className="instrument-slider w-20"
                />
              </label>
            </div>
          </div>
        </div>

        {/* Боковая приборная стойка (только в режиме сцены на Главной) */}
        {sidePanel && (
          <div className="flex flex-col justify-between p-5">
            {sidePanel({
              preset,
              label: activePresetMeta?.label ?? activeSeq.label,
              hint: activePresetMeta?.hint ?? "",
              presetButtons,
            })}
          </div>
        )}
      </div>
    </div>
  );
}
