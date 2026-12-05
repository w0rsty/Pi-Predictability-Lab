import { useEffect, useRef, useState } from "react";
import { animatePanelReveal, animateSpinOnce, animateTabEnter } from "../../utils/animeMotion";
import {
  BookOpen,
  ChevronLeft,
  ChevronRight,
  Compass,
  Maximize2,
  Minimize2,
  Sparkles,
  X,
} from "lucide-react";
import type { TabId } from "../../types/lab";

interface GuidedTourWidgetProps {
  open: boolean;
  onClose: () => void;
  onNavigateTab: (tab: TabId) => void;
  onOpenGlossary?: () => void;
}

interface TourStep {
  id: string;
  tab: TabId;
  scrollY?: number;
  kicker: string;
  title: string;
  claim: string;
  tryNow: string;
  metricBadge: string;
}

const TOUR_STEPS: TourStep[] = [
  {
    id: "problem-setup",
    tab: "overview",
    scrollY: 0,
    kicker: "Шаг 1 из 9 · Постановка задачи",
    title: "Можно ли предсказать следующую цифру числа π?",
    claim:
      "Гипотеза нормальности утверждает, что цифры π ведут себя как идеальный жребий: точность 10.0%, кросс-энтропия ln(10) ≈ 2.3026 нат (3.3219 бит/цифру). Чтобы не было утечки между пересекающимися окнами, данные длиной 1,000,000 знаков делятся строго хронологически: 0–80% Train, 80–90% Val, 90–100% Test.",
    tryNow:
      "Взгляните на 4 ориентира вверху главной страницы и модуль «03 · Утечка shuffle=True», чтобы увидеть, откуда берётся ложная точность ~96%.",
    metricBadge: "H₀: 10.0% | 3.3219 бит | 0–80–90–100% сплит",
  },
  {
    id: "falsifiability-controls",
    tab: "overview",
    scrollY: 360,
    kicker: "Шаг 2 из 9 · Контроль пайплайна и аудиостенд",
    title: "10% на π — не баг обучения: те же сети берут 100% на контролях",
    claim:
      "Для проверки пайплайна мы используем три уровня «сломанного π» (Hacked π) и позитивные BBP-контроли. На одном только 20-битном индексе n нейросети вслепую не угадывают цифры π в Base-16 (6.27% / 6.26% при рандомном сплите индексов), но те же архитектуры берут 100.0% на битовом XOR-правиле coord_ctrl_hex (MLP) и ~20.0% (бит чётности) на coord_ctrl_mod10.",
    tryNow:
      "Откройте вкладку «02 · Аудиостенд» и переключите поток кнопкой «A/B ↔ π» между true_pi и 1/97: на слух слышно, как равномерный шум сменяется периодическим риффом.",
    metricBadge: "true_pi: 9.99% | coord_ctrl_hex MLP: 100.0%",
  },
  {
    id: "atlas-constants",
    tab: "atlas",
    scrollY: 160,
    kicker: "Шаг 3 из 9 · Сравнение 9 последовательностей (Exp 2)",
    title: "Алгоритмические ряды сдаются, иррациональные константы — нет",
    claim:
      "Мы сравнили PPM-C (order=8), LightGBM и 4 нейроархитектуры (MLP, 1D-CNN, GRU, Transformer на ~250K параметров) на 9 рядах. На десятичных π, e, √2, MT19937 и csprng точность остаётся 9.74–10.16%; на цепной дроби π нейросети не бьют Markov_k1 (69.32%). Зато алгоритмические e_cf, Champernowne и 1/999983 ломаются до 99.97–99.998%.",
    tryNow:
      "Посмотрите в Атласе тепловую карту битрейтов по 9 датасетам (вкладка Exp 2): чёткая стена между шумом (3.32 бит) и закономерностями (0.00024 бит).",
    metricBadge: "e_cf TF: 99.996% | 1/999983 GRU: 99.974%",
  },
  {
    id: "atlas-bases-scaling",
    tab: "atlas",
    scrollY: 460,
    kicker: "Шаг 4 из 9 · Базы, масштаб и LayerNorm (Exp 3–4)",
    title: "Рост окна (32→128), 1.54M весов, запоминание и разбор CNN",
    claim:
      "Смена основания (Base-2/10/16) ничего не меняет на π (нормированный битрейт 1.0000). В 200-эпошном тесте запоминания на 10K знаках π модель 1.54M вызубрила Train до 99.27%, но на Test провалилась до 10.68% (27.4 бит/символ). А замена BatchNorm1d на LayerNorm в DigitCNN убрала дрейф статистик на Champernowne и снизила ошибку в 7.3×.",
    tryNow:
      "Переключите вкладку Атласа на «Базы 2 / 10 / 16» и «Скейлинг и запоминание» — сравните кривую переобучения и столбцы BatchNorm1d vs LayerNorm.",
    metricBadge: "Mem 10K: Train 99.3% vs Test 10.7% | CNN LN: 99.85%",
  },
  {
    id: "mech-interp-ablation",
    tab: "mech-interp",
    scrollY: 120,
    kicker: "Шаг 5 из 9 · Каузальная абляция 3×4 и осциллограф",
    title: "Выключаем конкретные головы внимания и видим поломку схемы",
    claim:
      "Простая визуализация внимания недостаточна — мы применяем по-головую нулевую абляцию с поправкой Холма — Бонферрони (120 тестов отсеяли все ложные пики на true_pi). На биективной закладке Backdoor голова L0·H1 собирает 69.4% внимания на t−24 и 30.6% на t−7; её отключение обрушивает Targeted-точность на −13.11 п.п.",
    tryNow:
      "На пульте 3×4 для Backdoor или e_cf поотключайте головы L0·H1 / L0·H2, а на осциллографе пролистайте реальные срабатывания триггеров.",
    metricBadge: "L0·H1 Backdoor: −13.11 п.п. | p_holm = 1.33e−161",
  },
  {
    id: "mech-interp-xray",
    tab: "mech-interp",
    scrollY: 1650,
    kicker: "Шаг 6 из 9 · Послойный X-Ray, матрица Q×K и 3D-орбиты",
    title: "Как ответ формируется от Embed к Layer 3 в пространстве PCA 3D",
    claim:
      "Logit Lens показывает формирование ответа по слоям (на переносе 99→100 в Champernowne энтропия падает с 1.39 до 0.00 бит). Grad Saliency и матрица внимания Q×K чётко подсвечивают лаги t−24, t−7 на закладке и диагональ t−96 на 1/97, а на true_pi честно остаются плоскими. В 3D PCA видны замкнутые орбиты против облака «До обучения».",
    tryNow:
      "Выберите «1/97 (период 96)», включите вид «Матрица Q×K», переключите «Обученная / До обучения» и нажмите «Проиграть орбиту».",
    metricBadge: "PCA 3D Backdoor: 97.2% | 1/97: 70.1%",
  },
  {
    id: "sandbox-audit",
    tab: "sandbox",
    scrollY: 120,
    kicker: "Шаг 7 из 9 · Криптоаудитор и порог сигнал / шум",
    title: "Классический χ² не видит биективную закладку, а Transformer видит",
    claim:
      "Обычные тесты частот (χ² p = 0.96) и автокорреляция слепы к модульной формуле по лагам t−24 и t−7, зато обученный Трансформер вскрывает её даже в автономном режиме Browser ONNX (WASM SIMD). Ползунок вероятности p ∈ [5%, 100%] позволяет проверить порог, при котором закладка становится заметна.",
    tryNow:
      "На вкладке «Шум / Backdoor / Свой срез» подвигайте ползунок «Порог сигнал / шум p» (25%→100%) и запустите «Проверить нейросетью в браузере (ONNX)».",
    metricBadge: "χ² p = 0.96 (слеп) vs TF Targeted: 100%",
  },
  {
    id: "dream-lab",
    tab: "sandbox",
    scrollY: 420,
    kicker: "Шаг 8 из 9 · Автогенерация (Rollout) и 2D-блуждание",
    title: "Свободная автогенерация модели без подсказок учителя",
    claim:
      "В автономной генерации (с температурой τ) на true_pi при жадном выборе сеть коллапсирует в повторяющиеся циклы, а в 2D Random Walk (θ = 36°·d) на 1/97 и e_cf рисует замкнутые геометрические структуры, в отличие от диффузного блуждания √N на случайных рядах.",
    tryNow:
      "Откройте вкладку «Автогенерация (Rollout)» в Песочнице, выберите модель e_cf или true_pi и сравните смещение R для реального ряда и автогенерации.",
    metricBadge: "2D Random Walk: смещение R vs масштаб √N",
  },
  {
    id: "arena-conclusion",
    tab: "arena",
    scrollY: 0,
    kicker: "Шаг 9 из 9 · Сравнение с человеком и главный вывод",
    title: "Человек против Трансформера, GRU и PPM-C + научный итог",
    claim:
      "На Арене можно самому угадывать следующую цифру рядом с тремя моделями. Главный вывод всей работы: глубокое обучение успешно выступает как универсальный криптоанализатор алгоритмических правил и скрытых закладок, но на миллионах цифр π подтверждает нулевую гипотезу нормальности в пределах чувствительности 0.27 п.п.",
    tryNow:
      "Сыграйте пару раундов на true_pi и csprng_backdoor, а при необходимости откройте Словарь терминов (48 понятий с калькуляторами).",
    metricBadge: "Итог: π устойчиво к ML (|Z| ≤ 2.84σ, MDE 0.27 п.п.)",
  },
];

export function GuidedTourWidget({
  open,
  onClose,
  onNavigateTab,
  onOpenGlossary,
}: GuidedTourWidgetProps) {
  const [stepIdx, setStepIdx] = useState(0);
  const [minimized, setMinimized] = useState(false);

  // Удобный крупный размер по умолчанию + ручное растягивание за левый/верхний край
  const [size, setSize] = useState<{ width: number; height: number | null }>({
    width: 560,
    height: null,
  });
  const resizeRef = useRef<{
    startX: number;
    startY: number;
    startW: number;
    startH: number;
    mode: "left" | "top" | "corner";
  } | null>(null);
  const asideRef = useRef<HTMLElement | null>(null);
  const stepBodyRef = useRef<HTMLDivElement | null>(null);
  const tourCompassRef = useRef<SVGSVGElement | null>(null);
  const dragCleanupRef = useRef<(() => void) | null>(null);

  useEffect(() => {
    if (!open || minimized) return;
    return animatePanelReveal(asideRef.current, 40);
  }, [open, minimized]);

  useEffect(() => {
    if (!open || minimized) return;
    const cleanStep = animateTabEnter(stepBodyRef.current);
    const cleanSpin = animateSpinOnce(tourCompassRef.current, 180, 420);
    return () => {
      cleanStep();
      cleanSpin();
    };
  }, [open, minimized, stepIdx]);

  const step = TOUR_STEPS[stepIdx] ?? TOUR_STEPS[0];

  const goToStep = (nextIdx: number) => {
    const clamped = Math.max(0, Math.min(TOUR_STEPS.length - 1, nextIdx));
    const target = TOUR_STEPS[clamped];
    setStepIdx(clamped);
    onNavigateTab(target.tab);
    window.setTimeout(() => {
      window.scrollTo({ top: target.scrollY ?? 0, behavior: "smooth" });
    }, 80);
  };

  useEffect(() => {
    if (!open) return;
    const onKeyDown = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
      if (e.key === "ArrowRight") {
        e.preventDefault();
        goToStep(stepIdx + 1);
      } else if (e.key === "ArrowLeft") {
        e.preventDefault();
        goToStep(stepIdx - 1);
      } else if (e.key === "Escape") {
        onClose();
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [open, stepIdx]);

  useEffect(() => {
    return () => {
      dragCleanupRef.current?.();
      dragCleanupRef.current = null;
    };
  }, []);

  const beginResize = (mode: "left" | "top" | "corner") => (e: React.PointerEvent) => {
    e.preventDefault();
    const rect = asideRef.current?.getBoundingClientRect();
    if (!rect) return;
    dragCleanupRef.current?.();
    resizeRef.current = {
      startX: e.clientX,
      startY: e.clientY,
      startW: rect.width,
      startH: rect.height,
      mode,
    };
    const onPointerMove = (ev: PointerEvent) => {
      const drag = resizeRef.current;
      if (!drag) return;
      const dx = drag.startX - ev.clientX;
      const dy = drag.startY - ev.clientY;
      const maxW = Math.max(380, window.innerWidth - 32);
      const maxH = Math.max(300, window.innerHeight - 32);

      setSize((prev) => ({
        width:
          drag.mode === "left" || drag.mode === "corner"
            ? Math.max(360, Math.min(maxW, drag.startW + dx))
            : prev.width,
        height:
          drag.mode === "top" || drag.mode === "corner"
            ? Math.max(290, Math.min(maxH, drag.startH + dy))
            : prev.height,
      }));
    };
    const stopResize = () => {
      resizeRef.current = null;
      window.removeEventListener("pointermove", onPointerMove);
      window.removeEventListener("pointerup", stopResize);
      window.removeEventListener("pointercancel", stopResize);
      dragCleanupRef.current = null;
    };
    window.addEventListener("pointermove", onPointerMove);
    window.addEventListener("pointerup", stopResize);
    window.addEventListener("pointercancel", stopResize);
    dragCleanupRef.current = stopResize;
  };

  if (!open) return null;

  if (minimized) {
    return (
      <div className="fixed right-4 bottom-4 z-50 flex items-center gap-2 rounded-full border border-[var(--sig-h1)] bg-[var(--bg)]/95 px-4 py-2 shadow-lg backdrop-blur-md">
        <Compass className="h-4 w-4 text-[var(--sig-h1)]" />
        <button
          type="button"
          onClick={() => setMinimized(false)}
          className="font-sans text-xs font-medium text-[var(--ink)] hover:text-[var(--sig-h1)]"
        >
          Экскурсия: шаг {stepIdx + 1}/{TOUR_STEPS.length}
        </button>
        <button
          type="button"
          onClick={onClose}
          title="Закрыть экскурсию"
          aria-label="Закрыть экскурсию"
          className="ml-1 text-[var(--ink-muted)] hover:text-[var(--ink)]"
        >
          <X className="h-3.5 w-3.5" />
        </button>
      </div>
    );
  }

  return (
    <aside
      ref={asideRef}
      aria-label="Экскурсия по лаборатории"
      style={{
        width: `min(${size.width}px, calc(100vw - 2rem))`,
        height: size.height ? `min(${size.height}px, calc(100vh - 2rem))` : undefined,
        maxHeight: "calc(100vh - 2rem)",
      }}
      className="fixed right-4 bottom-4 z-50 flex flex-col rounded-[6px] border border-[var(--rule-strong)] bg-[var(--bg)]/96 p-5 shadow-2xl backdrop-blur-md"
    >
      {/* Невидимые ручки для свободного растягивания окна мышкой/пальцем */}
      <div
        onPointerDown={beginResize("corner")}
        title="Потяните за угол, чтобы изменить размер"
        className="absolute top-0 left-0 h-4 w-4 cursor-nwse-resize"
      >
        <span className="absolute top-1.5 left-1.5 h-2 w-2 border-t-2 border-l-2 border-[var(--sig-h1)]/70" />
      </div>
      <div
        onPointerDown={beginResize("left")}
        title="Потяните, чтобы расширить панель"
        className="absolute top-4 bottom-4 left-0 w-1.5 cursor-ew-resize"
      />
      <div
        onPointerDown={beginResize("top")}
        title="Потяните, чтобы увеличить высоту"
        className="absolute top-0 right-4 left-4 h-1.5 cursor-ns-resize"
      />

      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--rule)] pb-3">
        <div className="flex items-center gap-2">
          <Compass ref={tourCompassRef} className="h-4 w-4 text-[var(--sig-h1)]" />
          <span className="font-mono text-xs uppercase tracking-wider text-[var(--sig-h1)]">
            {step.kicker}
          </span>
        </div>

        <div className="flex items-center gap-1.5">
          <div className="hidden items-center rounded-[3px] border border-[var(--rule)] p-0.5 font-mono text-[10px] sm:flex">
            {[
              { label: "M", w: 460 },
              { label: "L", w: 580 },
              { label: "XL", w: 760 },
            ].map((preset) => (
              <button
                key={preset.label}
                type="button"
                onClick={() => setSize({ width: preset.w, height: null })}
                title={`Размер окна ${preset.w}px`}
                className={`rounded-[2px] px-1.5 py-0.5 ${
                  Math.abs(size.width - preset.w) < 30
                    ? "bg-[var(--ink)] text-[var(--bg)]"
                    : "text-[var(--ink-2)] hover:text-[var(--ink)]"
                }`}
              >
                {preset.label}
              </button>
            ))}
          </div>

          <button
            type="button"
            onClick={() =>
              setSize((prev) =>
                prev.width >= 720
                  ? { width: 560, height: null }
                  : { width: 760, height: 480 }
              )
            }
            title="Развернуть шире / стандартно"
            aria-label="Развернуть шире или стандартно"
            className="rounded-[3px] p-1 text-[var(--ink-muted)] hover:bg-[var(--bg-alt)] hover:text-[var(--ink)]"
          >
            <Maximize2 className="h-3.5 w-3.5" />
          </button>

          {onOpenGlossary && (
            <button
              type="button"
              onClick={onOpenGlossary}
              title="Открыть словарь терминов (48 понятий)"
              className="inline-flex items-center gap-1 rounded-[3px] border border-[var(--rule)] px-2 py-0.5 font-sans text-[11px] text-[var(--ink-2)] hover:border-[var(--sig-h1)] hover:text-[var(--ink)]"
            >
              <BookOpen className="h-3.5 w-3.5 text-[var(--sig-h1)]" />
              <span>Словарь</span>
            </button>
          )}
          <button
            type="button"
            onClick={() => setMinimized(true)}
            title="Свернуть в значок"
            aria-label="Свернуть экскурсию"
            className="rounded-[3px] p-1 text-[var(--ink-muted)] hover:bg-[var(--bg-alt)] hover:text-[var(--ink)]"
          >
            <Minimize2 className="h-3.5 w-3.5" />
          </button>
          <button
            type="button"
            onClick={onClose}
            title="Завершить экскурсию (Esc)"
            aria-label="Закрыть экскурсию"
            className="rounded-[3px] p-1 text-[var(--ink-muted)] hover:bg-[var(--bg-alt)] hover:text-[var(--ink)]"
          >
            <X className="h-3.5 w-3.5" />
          </button>
        </div>
      </div>

      <div key={stepIdx} ref={stepBodyRef} className="mt-3.5 flex-1 space-y-3 overflow-y-auto pr-1">
        <h3 className="font-sans text-[18px] leading-snug font-semibold tracking-tight text-[var(--ink)] sm:text-[20px]">
          {step.title}
        </h3>
        <p className="font-sans text-[13px] leading-relaxed text-[var(--ink-2)] sm:text-[13.5px]">
          {step.claim}
        </p>

        <div className="rounded-[4px] border border-[var(--sig-h1)]/35 bg-[var(--sig-h1)]/5 p-3">
          <div className="flex items-center gap-1.5 font-sans text-xs font-medium text-[var(--sig-h1)]">
            <Sparkles className="h-3.5 w-3.5 shrink-0" />
            <span>Попробовать / показать сейчас:</span>
          </div>
          <p className="mt-1 font-sans text-xs leading-relaxed text-[var(--ink)] sm:text-[12.5px]">
            {step.tryNow}
          </p>
        </div>

        <div className="flex flex-wrap items-center justify-between gap-2 font-mono text-[11px] text-[var(--ink-muted)]">
          <span>{step.metricBadge}</span>
          <span className="hidden sm:inline">тяните угол ↖ · клавиши ← / →</span>
        </div>
      </div>

      <div className="mt-4 flex flex-wrap items-center justify-between gap-2 border-t border-[var(--rule)] pt-3">
        <div className="flex items-center gap-1.5">
          {TOUR_STEPS.map((s, idx) => (
            <button
              key={s.id}
              type="button"
              onClick={() => goToStep(idx)}
              aria-label={`Перейти к шагу ${idx + 1}`}
              className={`h-2 rounded-full transition-all ${
                idx === stepIdx
                  ? "w-5 bg-[var(--sig-h1)]"
                  : "w-2 bg-[var(--rule-strong)] hover:bg-[var(--ink-muted)]"
              }`}
            />
          ))}
        </div>

        <div className="flex items-center gap-2">
          <button
            type="button"
            disabled={stepIdx === 0}
            onClick={() => goToStep(stepIdx - 1)}
            className="inline-flex items-center gap-1 rounded-[3px] border border-[var(--rule-strong)] px-3 py-1.5 font-sans text-xs text-[var(--ink-2)] hover:text-[var(--ink)] disabled:opacity-40"
          >
            <ChevronLeft className="h-3.5 w-3.5" />
            Назад
          </button>
          {stepIdx < TOUR_STEPS.length - 1 ? (
            <button
              type="button"
              onClick={() => goToStep(stepIdx + 1)}
              className="inline-flex items-center gap-1 rounded-[3px] bg-[var(--sig-h1)] px-3.5 py-1.5 font-sans text-xs font-medium text-white hover:opacity-90"
            >
              Далее
              <ChevronRight className="h-3.5 w-3.5" />
            </button>
          ) : (
            <button
              type="button"
              onClick={onClose}
              className="inline-flex items-center gap-1 rounded-[3px] bg-[var(--ink)] px-3.5 py-1.5 font-sans text-xs font-medium text-[var(--bg)] hover:opacity-90"
            >
              Готово
            </button>
          )}
        </div>
      </div>
    </aside>
  );
}
