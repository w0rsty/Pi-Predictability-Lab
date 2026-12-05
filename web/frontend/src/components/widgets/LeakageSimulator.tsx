import { useEffect, useMemo, useRef, useState } from "react";
import { RefreshCw, ChevronLeft, ChevronRight } from "lucide-react";
import { animateStaggerReveal } from "../../utils/animeMotion";
import { runWindowLeakageAudit } from "../../utils/leakageAudit";

interface LeakageSimulatorProps {
  digits: number[];
  variant?: "workbench" | "desk";
}

const WINDOW_CHOICES = [8, 16, 32, 64] as const;

export function LeakageSimulator({ digits, variant = "workbench" }: LeakageSimulatorProps) {
  const [mode, setMode] = useState<"shuffle" | "chronological">("shuffle");
  const [windowSize, setWindowSize] = useState<number>(64);
  const [seed, setSeed] = useState<number>(42);
  const [exampleIdx, setExampleIdx] = useState<number>(0);
  const alignStripRef = useRef<HTMLDivElement>(null);

  const audit = useMemo(
    () => runWindowLeakageAudit(digits, windowSize, mode, seed),
    [digits, windowSize, mode, seed],
  );

  useEffect(() => {
    setExampleIdx(0);
  }, [mode, windowSize, seed]);

  const activeExample = audit.examples[exampleIdx] ?? null;

  useEffect(() => {
    const el = alignStripRef.current;
    if (!el) return;
    const cells = el.querySelectorAll("[data-align-cell]");
    if (cells.length === 0) return;
    return animateStaggerReveal(cells, {
      delayStep: 14,
      duration: 240,
      offsetY: 6,
      scaleFrom: 0.94,
      ease: "outQuart",
    });
  }, [mode, windowSize, seed, exampleIdx]);

  const isDev = variant === "workbench";
  const tailLen = Math.min(14, windowSize);
  const testTail = activeExample ? activeExample.testContext.slice(-tailLen) : [];
  const trainTail = activeExample?.trainContext ? activeExample.trainContext.slice(-tailLen) : null;
  const shift = activeExample?.shift ?? 1;
  const matchPrefixStartInTail = shift > 0 ? Math.max(0, tailLen - shift) : tailLen;

  return (
    <div
      className={
        isDev
          ? "hardware-device overflow-hidden"
          : "space-y-5 border-t border-[var(--rule)] pt-5"
      }
    >
      {/* Шапка и элементы управления */}
      <div
        className={`flex flex-wrap items-center justify-between gap-4 ${
          isDev
            ? "border-b border-[var(--device-rule)] px-5 py-4"
            : "border-b border-[var(--rule)] pb-4"
        }`}
      >
        <div className="max-w-2xl space-y-1">
          <div
            className={`font-mono text-[11px] tracking-[0.06em] uppercase ${
              isDev ? "text-[var(--device-ink-2)]" : "text-[var(--ink-muted)]"
            }`}
          >
            LEAKAGE AUDIT · REAL π SLICE ({digits.length.toLocaleString("ru-RU")} ЦИФР)
          </div>
          <h2
            className={`font-sans text-lg font-semibold tracking-tight ${
              isDev ? "text-[var(--device-ink)]" : "text-[var(--ink)]"
            }`}
          >
            Откуда берутся «96% точности» на π при случайном разбиении окон
          </h2>
          <p
            className={`text-xs leading-relaxed ${
              isDev ? "text-[var(--device-ink-2)]" : "text-[var(--ink-2)]"
            }`}
          >
            Нарезка скользящим окном длины <code className="font-mono">L={windowSize}</code> с
            перемешиванием <code className="font-mono">shuffle=True</code> отправляет соседние окна{" "}
            <code className="font-mono">[i .. i+{windowSize - 1}]</code> и{" "}
            <code className="font-mono">[i+1 .. i+{windowSize}]</code> в разные выборки: совпадение{" "}
            {windowSize - 1} цифр выдаёт ответ прямо из Train.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <div
            className={`inline-flex rounded-[4px] p-0.5 font-mono text-[11px] ${
              isDev
                ? "border border-[var(--device-rule-strong)] bg-[var(--device-well)]"
                : "border border-[var(--rule-strong)] bg-[var(--bg-alt)]"
            }`}
          >
            <button
              type="button"
              data-testid="leakage-shuffle-btn"
              onClick={() => setMode("shuffle")}
              className={`rounded-[3px] px-3 py-1.5 font-sans text-xs font-medium transition-all active:translate-y-[1px] ${
                mode === "shuffle"
                  ? "bg-[var(--dev-signal)] text-white"
                  : isDev
                    ? "text-[var(--device-ink-2)] hover:text-[var(--device-ink)]"
                    : "text-[var(--ink-2)] hover:text-[var(--ink)]"
              }`}
            >
              С утечкой (shuffle=True)
            </button>
            <button
              type="button"
              data-testid="leakage-chrono-btn"
              onClick={() => setMode("chronological")}
              className={`rounded-[3px] px-3 py-1.5 font-sans text-xs font-medium transition-all active:translate-y-[1px] ${
                mode === "chronological"
                  ? isDev
                    ? "bg-[var(--device-ink)] text-[var(--device-bg)]"
                    : "bg-[var(--ink)] text-[var(--bg)]"
                  : isDev
                    ? "text-[var(--device-ink-2)] hover:text-[var(--device-ink)]"
                    : "text-[var(--ink-2)] hover:text-[var(--ink)]"
              }`}
            >
              Честный срез 80/10/10
            </button>
          </div>

          <div className="flex items-center gap-1">
            {WINDOW_CHOICES.map((w) => (
              <button
                key={w}
                type="button"
                onClick={() => setWindowSize(w)}
                className={`rounded-[3px] border px-2 py-1 font-mono text-[11px] transition-all active:translate-y-[1px] ${
                  windowSize === w
                    ? isDev
                      ? "border-[var(--dev-signal)] bg-[var(--device-well)] text-[var(--device-ink)]"
                      : "border-[var(--sig-h1)] bg-[var(--bg-alt)] font-medium text-[var(--ink)]"
                    : isDev
                      ? "border-[var(--device-rule)] text-[var(--device-ink-muted)] hover:text-[var(--device-ink)]"
                      : "border-[var(--rule)] text-[var(--ink-muted)] hover:text-[var(--ink)]"
                }`}
              >
                L={w}
              </button>
            ))}
          </div>

          {mode === "shuffle" && (
            <button
              type="button"
              onClick={() => setSeed((s) => (s * 1664525 + 1013904223) % 100000)}
              title="Пересчитать с другим random seed"
              className={`inline-flex items-center gap-1.5 rounded-[4px] border px-2.5 py-1 font-mono text-[11px] transition-all active:translate-y-[1px] ${
                isDev
                  ? "border-[var(--device-rule)] bg-[var(--device-well)] text-[var(--device-ink-2)] hover:text-[var(--device-ink)]"
                  : "border-[var(--rule-strong)] bg-[var(--bg)] text-[var(--ink-2)] hover:text-[var(--ink)]"
              }`}
            >
              <RefreshCw className="h-3 w-3" />
              seed={seed}
            </button>
          )}
        </div>
      </div>

      {/* 3 измеренные метрики в реальном времени */}
      <div className={isDev ? "p-5 space-y-5" : "space-y-5"}>
        <div
          className={`grid grid-cols-1 divide-y rounded-[4px] sm:grid-cols-3 sm:divide-x sm:divide-y-0 ${
            isDev
              ? "divide-[var(--device-rule)] border border-[var(--device-rule)] bg-[var(--device-well)]"
              : "divide-[var(--rule)] border border-[var(--rule-strong)] bg-[var(--bg-alt)]/55"
          }`}
        >
          <div className="p-4">
            <div className={`font-sans text-xs ${isDev ? "text-[var(--device-ink-muted)]" : "text-[var(--ink-muted)]"}`}>
              Точность на Test ({audit.testCount} окон)
            </div>
            <div
              className={`mt-1 font-mono text-2xl font-medium tabular-nums ${
                mode === "shuffle"
                  ? isDev
                    ? "text-[var(--dev-signal)]"
                    : "text-[var(--sig-h1)]"
                  : isDev
                    ? "text-[var(--dev-h0)]"
                    : "text-[var(--sig-h0)]"
              }`}
            >
              {(audit.accuracy * 100).toFixed(2)}%
            </div>
          </div>

          <div className="p-4">
            <div className={`font-sans text-xs ${isDev ? "text-[var(--device-ink-muted)]" : "text-[var(--ink-muted)]"}`}>
              Окна с пересечением из Train
            </div>
            <div
              className={`mt-1 font-mono text-2xl font-medium tabular-nums ${
                isDev ? "text-[var(--device-ink)]" : "text-[var(--ink)]"
              }`}
            >
              {(audit.leakRate * 100).toFixed(1)}%
            </div>
            <div className={`mt-0.5 font-mono text-[11px] ${isDev ? "text-[var(--device-ink-muted)]" : "text-[var(--ink-muted)]"}`}>
              {audit.leakedCount} / {audit.testCount} окон · {audit.overlapDigits} из {windowSize} цифр
            </div>
          </div>

          <div className="p-4">
            <div className={`font-sans text-xs ${isDev ? "text-[var(--device-ink-muted)]" : "text-[var(--ink-muted)]"}`}>
              Что видит модель
            </div>
            <div className={`mt-1 text-xs leading-relaxed ${isDev ? "text-[var(--device-ink-2)]" : "text-[var(--ink-2)]"}`}>
              {mode === "shuffle"
                ? `Для ${(audit.leakRate * 100).toFixed(1)}% тестовых примеров в Train уже лежит окно со сдвигом на 1–2 позиции и готовым ответом.`
                : `Между Train и Test поставлен буфер в L=${windowSize} цифр. Пересечений 0, модель угадывает вслепую на уровне ~10%.`}
            </div>
          </div>
        </div>

        {/* Инспектор конкретного совпавшего окна */}
        {activeExample && (
          <div
            className={`space-y-3 rounded-[4px] border p-4 ${
              isDev
                ? "border-[var(--device-rule)] bg-[var(--device-elevated)]/65"
                : "border-[var(--rule-strong)] bg-[var(--bg)]"
            }`}
          >
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="font-mono text-[11px] text-[var(--ink-2)]">
                <span className={isDev ? "text-[var(--device-ink)]" : "text-[var(--ink)]"}>
                  Test окно #{activeExample.testIdx}
                </span>
                {activeExample.isLeaked && activeExample.matchedTrainIdx !== null ? (
                  <span className={`ml-2 ${isDev ? "text-[var(--dev-signal)]" : "text-[var(--sig-h1)]"}`}>
                    ← совпало с Train #{activeExample.matchedTrainIdx} (сдвиг +{activeExample.shift})
                  </span>
                ) : (
                  <span className={`ml-2 ${isDev ? "text-[var(--dev-h0)]" : "text-[var(--sig-h0)]"}`}>
                    · совпадений в Train не найдено
                  </span>
                )}
              </div>

              <div className="flex items-center gap-1.5 font-mono text-[11px]">
                <button
                  type="button"
                  onClick={() => setExampleIdx((i) => (i - 1 + audit.examples.length) % audit.examples.length)}
                  className={`rounded-[3px] border p-1 ${
                    isDev
                      ? "border-[var(--device-rule)] text-[var(--device-ink-2)] hover:text-[var(--device-ink)]"
                      : "border-[var(--rule)] text-[var(--ink-2)] hover:text-[var(--ink)]"
                  }`}
                  aria-label="Предыдущий пример окна"
                >
                  <ChevronLeft className="h-3.5 w-3.5" />
                </button>
                <span className={isDev ? "text-[var(--device-ink-2)]" : "text-[var(--ink-2)]"}>
                  {exampleIdx + 1}/{audit.examples.length}
                </span>
                <button
                  type="button"
                  onClick={() => setExampleIdx((i) => (i + 1) % audit.examples.length)}
                  className={`rounded-[3px] border p-1 ${
                    isDev
                      ? "border-[var(--device-rule)] text-[var(--device-ink-2)] hover:text-[var(--device-ink)]"
                      : "border-[var(--rule)] text-[var(--ink-2)] hover:text-[var(--ink)]"
                  }`}
                  aria-label="Следующий пример окна"
                >
                  <ChevronRight className="h-3.5 w-3.5" />
                </button>
              </div>
            </div>

            <div ref={alignStripRef} className="space-y-2 overflow-x-auto pb-1 font-mono text-xs">
              {/* Строка Test */}
              <div className="flex items-center gap-1.5 whitespace-nowrap">
                <span
                  className={`w-16 shrink-0 text-[10px] ${
                    isDev ? "text-[var(--device-ink-muted)]" : "text-[var(--ink-muted)]"
                  }`}
                >
                  TEST …
                </span>
                {testTail.map((d, idx) => {
                  const shared = activeExample.isLeaked && idx >= shift;
                  return (
                    <span
                      key={idx}
                      data-align-cell
                      className={`inline-flex h-7 w-7 shrink-0 items-center justify-center rounded-[3px] border tabular-nums ${
                        shared
                          ? isDev
                            ? "border-[var(--dev-h0)]/60 bg-[#5E9EA8]/15 text-[var(--device-ink)]"
                            : "border-[var(--sig-h0)]/50 bg-[#235A63]/10 text-[var(--ink)]"
                          : isDev
                            ? "border-[var(--device-rule)] bg-[var(--device-well)] text-[var(--device-ink-2)]"
                            : "border-[var(--rule)] bg-[var(--bg-alt)] text-[var(--ink-2)]"
                      }`}
                    >
                      {d}
                    </span>
                  );
                })}
                <span className={isDev ? "text-[var(--device-ink-muted)]" : "text-[var(--ink-muted)]"}>
                  →
                </span>
                <span
                  data-align-cell
                  className={`inline-flex h-7 min-w-7 shrink-0 items-center justify-center rounded-[3px] border px-2 font-semibold tabular-nums ${
                    activeExample.isHit
                      ? "border-[var(--dev-signal)] bg-[#DF6244]/20 text-[var(--dev-signal)]"
                      : isDev
                        ? "border-[var(--device-rule-strong)] bg-[var(--device-well)] text-[var(--device-ink)]"
                        : "border-[var(--rule-strong)] bg-[var(--bg-alt)] text-[var(--ink)]"
                  }`}
                  title={`Истина: ${activeExample.target}, прогноз: ${activeExample.predicted}`}
                >
                  ?={activeExample.target}
                </span>
              </div>

              {/* Строка Train (сдвинутый сосед, выровненный строго по столбцам Test) */}
              {trainTail && (
                <div className="flex items-center gap-1.5 whitespace-nowrap">
                  <span
                    className={`w-16 shrink-0 text-[10px] ${
                      isDev ? "text-[var(--dev-signal)]" : "text-[var(--sig-h1)]"
                    }`}
                  >
                    TRAIN …
                  </span>
                  {shift > 0 &&
                    Array.from({ length: shift }, (_, sp) => (
                      <span
                        key={`sp-${sp}`}
                        className={`inline-flex h-7 w-7 shrink-0 items-center justify-center rounded-[3px] border border-dashed text-[10px] ${
                          isDev
                            ? "border-[var(--device-rule)] text-[var(--device-ink-muted)]"
                            : "border-[var(--rule)] text-[var(--ink-muted)]"
                        }`}
                      >
                        {sp === 0 ? `+${shift}` : ""}
                      </span>
                    ))}
                  {trainTail.slice(0, matchPrefixStartInTail).map((d, idx) => (
                    <span
                      key={idx}
                      data-align-cell
                      className={`inline-flex h-7 w-7 shrink-0 items-center justify-center rounded-[3px] border tabular-nums ${
                        isDev
                          ? "border-[var(--dev-h0)]/60 bg-[#5E9EA8]/15 text-[var(--device-ink)]"
                          : "border-[var(--sig-h0)]/50 bg-[#235A63]/10 text-[var(--ink)]"
                      }`}
                    >
                      {d}
                    </span>
                  ))}
                  <span className={isDev ? "text-[var(--device-ink-muted)]" : "text-[var(--ink-muted)]"}>
                    ·
                  </span>
                  {shift > 0 ? (
                    trainTail.slice(matchPrefixStartInTail).map((d, idx) => (
                      <span
                        key={`leak-${idx}`}
                        data-align-cell
                        className={`inline-flex h-7 min-w-7 shrink-0 items-center justify-center rounded-[3px] border px-2 font-semibold tabular-nums ${
                          idx === 0
                            ? "border-[var(--dev-signal)] bg-[#DF6244]/25 text-[var(--dev-signal)]"
                            : isDev
                              ? "border-[var(--device-rule)] bg-[var(--device-well)] text-[var(--device-ink-2)]"
                              : "border-[var(--rule)] bg-[var(--bg-alt)] text-[var(--ink-2)]"
                        }`}
                        title={idx === 0 ? "Искомая следующая цифра уже лежит внутри Train-окна" : undefined}
                      >
                        {d}
                      </span>
                    ))
                  ) : (
                    <span
                      data-align-cell
                      className="inline-flex h-7 min-w-7 shrink-0 items-center justify-center rounded-[3px] border border-[var(--dev-signal)] bg-[#DF6244]/25 px-2 font-semibold tabular-nums text-[var(--dev-signal)]"
                    >
                      {activeExample.predicted}
                    </span>
                  )}
                </div>
              )}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
