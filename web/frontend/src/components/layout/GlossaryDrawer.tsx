import { useEffect, useMemo, useRef, useState } from "react";
import { ArrowUpRight, BookOpen, Calculator, Search, X } from "lucide-react";
import { animatePanelReveal, animateStaggerReveal } from "../../utils/animeMotion";
import {
  GLOSSARY_CATEGORIES,
  GLOSSARY_ENTRIES,
  type GlossaryCalculatorKind,
  type GlossaryCategory,
  type GlossaryLevel,
} from "../../data/glossaryData";
import type { TabId } from "../../types/lab";

interface GlossaryDrawerProps {
  open: boolean;
  onClose: () => void;
  onJumpToLab: (tab: TabId, scrollY?: number) => void;
}

const LEVEL_OPTIONS: Array<{ id: GlossaryLevel; label: string; hint: string }> = [
  { id: "simple", label: "Простыми словами", hint: "Интуиция без лишних формул" },
  { id: "school", label: "Школа / ЕГЭ+", hint: "Через вероятности и логарифмы" },
  { id: "research", label: "Исследование / ML", hint: "Строго + точные цифры опытов" },
];

function EntropyMiniCalc() {
  const [radix, setRadix] = useState<number>(10);
  const maxBits = Math.log2(radix);
  const [bits, setBits] = useState<number>(3.32);

  const clampedBits = Math.min(bits, maxBits + 0.5);
  const ceNats = clampedBits * Math.LN2;
  const ppl = Math.pow(2, clampedBits);
  const effCompression = Math.max(0, (1 - clampedBits / maxBits) * 100);

  return (
    <div className="mt-3 space-y-2 rounded-[4px] border border-[var(--rule-strong)] bg-[var(--bg)] p-3 text-xs">
      <div className="flex items-center justify-between gap-2">
        <span className="inline-flex items-center gap-1.5 font-sans font-medium text-[var(--ink)]">
          <Calculator className="h-3.5 w-3.5 text-[var(--sig-h1)]" />
          Живой расчёт битрейта и перплексии
        </span>
        <div className="flex gap-1 font-mono text-[10px]">
          {[2, 10, 11, 16].map((r) => (
            <button
              key={r}
              type="button"
              onClick={() => {
                setRadix(r);
                setBits(Number(Math.log2(r).toFixed(2)));
              }}
              className={`rounded-[2px] border px-1.5 py-0.5 ${
                radix === r
                  ? "border-[var(--sig-h1)] text-[var(--sig-h1)]"
                  : "border-[var(--rule)] text-[var(--ink-2)]"
              }`}
            >
              base-{r}
            </button>
          ))}
        </div>
      </div>

      <div>
        <div className="flex justify-between font-mono text-[11px] text-[var(--ink-2)]">
          <span>Битрейт модели: {clampedBits.toFixed(2)} бит/токен</span>
          <span>Предел H₀: {maxBits.toFixed(4)} бит</span>
        </div>
        <input
          type="range"
          min={0.05}
          max={Number((maxBits + 0.3).toFixed(2))}
          step={0.05}
          value={clampedBits}
          onChange={(e) => setBits(Number(e.target.value))}
          className="mt-1 w-full accent-[var(--sig-h1)]"
        />
      </div>

      <div className="grid grid-cols-3 gap-2 border-t border-[var(--rule)] pt-2 font-mono text-[11px] tabular-nums">
        <div>
          <div className="font-sans text-[10px] text-[var(--ink-muted)]">CE (наты)</div>
          <div className="text-[var(--ink)]">{ceNats.toFixed(3)}</div>
        </div>
        <div>
          <div className="font-sans text-[10px] text-[var(--ink-muted)]">Perplexity</div>
          <div className="text-[var(--sig-h1)]">{ppl.toFixed(2)}</div>
        </div>
        <div>
          <div className="font-sans text-[10px] text-[var(--ink-muted)]">Сжатие к H₀</div>
          <div className="text-[var(--ink)]">{effCompression.toFixed(1)}%</div>
        </div>
      </div>
    </div>
  );
}

function ZScoreMiniCalc() {
  const [nSamples, setNSamples] = useState<number>(100_000);
  const [accPct, setAccPct] = useState<number>(10.3);

  const p0 = 0.1;
  const pHat = accPct / 100;
  const se = Math.sqrt((p0 * (1 - p0)) / Math.max(10, nSamples));
  const z = (pHat - p0) / se;
  const mdePct = 2.8 * se * 100;

  return (
    <div className="mt-3 space-y-2 rounded-[4px] border border-[var(--rule-strong)] bg-[var(--bg)] p-3 text-xs">
      <div className="flex items-center justify-between gap-2">
        <span className="inline-flex items-center gap-1.5 font-sans font-medium text-[var(--ink)]">
          <Calculator className="h-3.5 w-3.5 text-[var(--sig-h1)]" />
          Калькулятор Z-оценки и порога MDE (base-10)
        </span>
      </div>

      <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
        <div>
          <div className="flex justify-between font-mono text-[11px] text-[var(--ink-2)]">
            <span>Тест N:</span>
            <span>{nSamples.toLocaleString("ru-RU")}</span>
          </div>
          <input
            type="range"
            min={100}
            max={100_000}
            step={100}
            value={nSamples}
            onChange={(e) => setNSamples(Number(e.target.value))}
            className="mt-1 w-full accent-[var(--sig-h1)]"
          />
        </div>
        <div>
          <div className="flex justify-between font-mono text-[11px] text-[var(--ink-2)]">
            <span>Точность:</span>
            <span>{accPct.toFixed(1)}%</span>
          </div>
          <input
            type="range"
            min={7.0}
            max={16.0}
            step={0.1}
            value={accPct}
            onChange={(e) => setAccPct(Number(e.target.value))}
            className="mt-1 w-full accent-[var(--sig-h1)]"
          />
        </div>
      </div>

      <div className="flex flex-wrap items-center justify-between gap-2 border-t border-[var(--rule)] pt-2 font-mono text-[11px]">
        <span>
          Z ={" "}
          <strong className={Math.abs(z) >= 3 ? "text-[var(--sig-h1)]" : "text-[var(--ink)]"}>
            {z >= 0 ? "+" : ""}
            {z.toFixed(2)}σ
          </strong>
        </span>
        <span className="text-[var(--ink-2)]">MDE ≈ {mdePct.toFixed(2)} п.п.</span>
        <span className={Math.abs(z) >= 3 ? "font-medium text-[var(--sig-h1)]" : "text-[var(--ink-muted)]"}>
          {Math.abs(z) >= 3 ? "Заметно (p < 0.003)" : "Внутри шума H₀"}
        </span>
      </div>
    </div>
  );
}

function HolmMiniCalc() {
  const [mTests, setMTests] = useState<number>(120);
  const [rawP, setRawP] = useState<number>(0.0089);

  const bonfThresh = 0.05 / Math.max(1, mTests);
  const adjP = Math.min(1.0, rawP * mTests);
  const passes = adjP < 0.05;

  return (
    <div className="mt-3 space-y-2 rounded-[4px] border border-[var(--rule-strong)] bg-[var(--bg)] p-3 text-xs">
      <div className="flex items-center gap-1.5 font-sans font-medium text-[var(--ink)]">
        <Calculator className="h-3.5 w-3.5 text-[var(--sig-h1)]" />
        Калькулятор поправки множественных тестов
      </div>
      <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
        <div>
          <div className="flex justify-between font-mono text-[11px] text-[var(--ink-2)]">
            <span>Число тестов m:</span>
            <span>{mTests}</span>
          </div>
          <input
            type="range"
            min={1}
            max={200}
            step={1}
            value={mTests}
            onChange={(e) => setMTests(Number(e.target.value))}
            className="mt-1 w-full accent-[var(--sig-h1)]"
          />
        </div>
        <div>
          <div className="flex justify-between font-mono text-[11px] text-[var(--ink-2)]">
            <span>Сырое p-value:</span>
            <span>{rawP.toFixed(4)}</span>
          </div>
          <input
            type="range"
            min={0.0001}
            max={0.05}
            step={0.0005}
            value={rawP}
            onChange={(e) => setRawP(Number(e.target.value))}
            className="mt-1 w-full accent-[var(--sig-h1)]"
          />
        </div>
      </div>
      <div className="flex flex-wrap items-center justify-between gap-2 border-t border-[var(--rule)] pt-2 font-mono text-[11px]">
        <span>Порог α/m = {bonfThresh.toExponential(2)}</span>
        <span>p_adj ≈ {adjP.toFixed(4)}</span>
        <span className={passes ? "font-medium text-[var(--sig-h1)]" : "text-[var(--ink-muted)]"}>
          {passes ? "Значимо" : "Отсеяно (шум)"}
        </span>
      </div>
    </div>
  );
}

function renderCalculator(kind: GlossaryCalculatorKind) {
  if (kind === "entropy") return <EntropyMiniCalc />;
  if (kind === "zscore") return <ZScoreMiniCalc />;
  return <HolmMiniCalc />;
}

export function GlossaryDrawer({ open, onClose, onJumpToLab }: GlossaryDrawerProps) {
  const [query, setQuery] = useState("");
  const [category, setCategory] = useState<GlossaryCategory>("all");
  const [level, setLevel] = useState<GlossaryLevel>("school");
  const [expandedCalc, setExpandedCalc] = useState<Record<string, boolean>>({
    "shannon-entropy": true,
    "z-score": true,
    "holm-bonferroni": true,
  });
  const drawerPanelRef = useRef<HTMLDivElement>(null);
  const entriesListRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!open) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKeyDown);
    const animCleanup = animatePanelReveal(drawerPanelRef.current, 64);
    return () => {
      window.removeEventListener("keydown", onKeyDown);
      animCleanup();
    };
  }, [open, onClose]);

  useEffect(() => {
    if (!open || !entriesListRef.current) return;
    const cards = Array.from(entriesListRef.current.querySelectorAll("article")).slice(0, 12);
    return animateStaggerReveal(cards, {
      delayStep: 35,
      duration: 380,
      offsetY: 14,
      scaleFrom: 0.97,
    });
  }, [open, category, level]);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    return GLOSSARY_ENTRIES.filter((entry) => {
      if (category !== "all" && entry.category !== category) return false;
      if (!q) return true;
      const hay = [
        entry.term,
        entry.symbol ?? "",
        entry.levels.simple,
        entry.levels.school,
        entry.levels.research,
        entry.projectEvidence,
      ]
        .join(" ")
        .toLowerCase();
      return hay.includes(q);
    });
  }, [query, category]);

  const categoryCounts = useMemo(() => {
    const counts: Record<string, number> = { all: GLOSSARY_ENTRIES.length };
    for (const item of GLOSSARY_ENTRIES) {
      counts[item.category] = (counts[item.category] ?? 0) + 1;
    }
    return counts;
  }, []);

  if (!open) return null;

  return (
    <div
      className="fixed inset-0 z-50 flex justify-end bg-black/45 backdrop-blur-[2px]"
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div
        ref={drawerPanelRef}
        role="dialog"
        aria-modal="true"
        aria-label="Словарь терминов и формул"
        className="flex h-full w-full max-w-[740px] flex-col border-l border-[var(--rule-strong)] bg-[var(--bg)] shadow-2xl"
      >
        {/* Шапка */}
        <div className="border-b border-[var(--rule)] p-5 pb-4">
          <div className="flex items-start justify-between gap-3">
            <div>
              <div className="flex items-center gap-2 font-mono text-[11px] uppercase tracking-wider text-[var(--sig-h1)]">
                <BookOpen className="h-3.5 w-3.5" />
                <span>Лабораторный индекс · {GLOSSARY_ENTRIES.length} понятий</span>
              </div>
              <h2 className="mt-1 font-sans text-xl font-semibold tracking-tight text-[var(--ink)]">
                Словарь терминов, формул и методик
              </h2>
            </div>
            <button
              type="button"
              onClick={onClose}
              aria-label="Закрыть словарь"
              className="rounded-[4px] border border-[var(--rule-strong)] p-1.5 text-[var(--ink-2)] hover:text-[var(--ink)]"
            >
              <X className="h-4 w-4" />
            </button>
          </div>

          {/* Выбор уровня глубины объяснений */}
          <div className="mt-4 space-y-1.5">
            <div className="font-sans text-[11px] text-[var(--ink-muted)]">
              Глубина объяснения:
            </div>
            <div className="grid grid-cols-3 gap-1.5">
              {LEVEL_OPTIONS.map((opt) => (
                <button
                  key={opt.id}
                  type="button"
                  onClick={() => setLevel(opt.id)}
                  title={opt.hint}
                  className={`rounded-[4px] border px-2 py-1.5 text-center font-sans text-xs transition-colors ${
                    level === opt.id
                      ? "border-[var(--sig-h1)] bg-[var(--sig-h1)]/10 font-medium text-[var(--ink)]"
                      : "border-[var(--rule)] text-[var(--ink-2)] hover:border-[var(--rule-strong)] hover:text-[var(--ink)]"
                  }`}
                >
                  {opt.label}
                </button>
              ))}
            </div>
          </div>

          {/* Поиск и категории */}
          <div className="mt-3 flex items-center gap-2 rounded-[4px] border border-[var(--rule-strong)] bg-[var(--bg-alt)]/50 px-3 py-1.5">
            <Search className="h-3.5 w-3.5 shrink-0 text-[var(--ink-muted)]" />
            <input
              type="text"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Найти термин: энтропия, RoPE, McNemar, Backdoor..."
              className="w-full bg-transparent font-sans text-xs text-[var(--ink)] placeholder:text-[var(--ink-muted)] focus:outline-none"
            />
            {query && (
              <button
                type="button"
                onClick={() => setQuery("")}
                className="text-[11px] text-[var(--ink-muted)] hover:text-[var(--ink)]"
              >
                Сброс
              </button>
            )}
          </div>

          <div className="mt-3 flex flex-wrap gap-1.5">
            {GLOSSARY_CATEGORIES.map((cat) => (
              <button
                key={cat.id}
                type="button"
                onClick={() => setCategory(cat.id)}
                className={`rounded-[3px] border px-2 py-1 font-sans text-[11px] transition-colors ${
                  category === cat.id
                    ? "border-[var(--ink)] bg-[var(--ink)] text-[var(--bg)]"
                    : "border-[var(--rule)] text-[var(--ink-2)] hover:text-[var(--ink)]"
                }`}
              >
                {cat.label} ({categoryCounts[cat.id] ?? 0})
              </button>
            ))}
          </div>
        </div>

        {/* Список терминов */}
        <div ref={entriesListRef} className="flex-1 space-y-4 overflow-y-auto p-5">
          {filtered.length === 0 ? (
            <div className="rounded-[4px] border border-[var(--rule)] p-6 text-center font-sans text-xs text-[var(--ink-muted)]">
              По запросу «{query}» ничего не найдено.
            </div>
          ) : (
            filtered.map((entry) => (
              <article
                key={entry.id}
                className="rounded-[5px] border border-[var(--rule-strong)] bg-[var(--bg-alt)]/30 p-4"
              >
                <div className="flex flex-wrap items-baseline justify-between gap-2">
                  <h3 className="font-sans text-[17px] font-semibold tracking-tight text-[var(--ink)]">
                    {entry.term}
                  </h3>
                  {entry.symbol && (
                    <code className="rounded-[3px] border border-[var(--rule)] px-1.5 py-0.5 font-mono text-[11px] text-[var(--sig-h1)]">
                      {entry.symbol}
                    </code>
                  )}
                </div>

                <p className="mt-2 font-sans text-xs leading-relaxed text-[var(--ink)]">
                  {entry.levels[level]}
                </p>

                {entry.formula && (
                  <div className="mt-2.5 rounded-[3px] border border-[var(--rule)] bg-[var(--bg-alt)] px-3 py-1.5 font-mono text-[11px] text-[var(--ink)]">
                    {entry.formula}
                  </div>
                )}

                <div className="mt-2.5 border-l-2 border-[var(--sig-h1)] pl-2.5 font-sans text-[11px] text-[var(--ink-2)]">
                  <strong className="font-medium text-[var(--ink)]">В нашем проекте:</strong>{" "}
                  {entry.projectEvidence}
                </div>

                {entry.calculator && expandedCalc[entry.id] && renderCalculator(entry.calculator)}

                <div className="mt-3 flex flex-wrap items-center justify-between gap-2 border-t border-[var(--rule)] pt-2.5">
                  {entry.calculator ? (
                    <button
                      type="button"
                      onClick={() =>
                        setExpandedCalc((prev) => ({ ...prev, [entry.id]: !prev[entry.id] }))
                      }
                      className="inline-flex items-center gap-1 font-sans text-[11px] text-[var(--ink-2)] hover:text-[var(--ink)]"
                    >
                      <Calculator className="h-3 w-3 text-[var(--sig-h1)]" />
                      {expandedCalc[entry.id] ? "Скрыть калькулятор" : "Открыть мини-калькулятор"}
                    </button>
                  ) : (
                    <span />
                  )}

                  <button
                    type="button"
                    onClick={() => {
                      onJumpToLab(entry.targetTab, entry.scrollY);
                      onClose();
                    }}
                    className="inline-flex items-center gap-1 font-sans text-[11px] font-medium text-[var(--sig-h1)] hover:underline"
                  >
                    <span>{entry.targetLabel}</span>
                    <ArrowUpRight className="h-3.5 w-3.5" />
                  </button>
                </div>
              </article>
            ))
          )}
        </div>
      </div>
    </div>
  );
}
