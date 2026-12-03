import { useEffect, useState } from "react";
import { BookOpen, ChevronLeft, ChevronRight, Compass, Minimize2, Sparkles, X } from "lucide-react";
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
    kicker: "Акт 1/7 · Постановка задачи",
    title: "Можно ли предсказать следующую цифру числа π?",
    claim:
      "Гипотеза нормальности утверждает, что для случайного наблюдателя цифры π ведут себя как равновероятный жребий (точность 10.0%, энтропия 3.3219 бит). Мы проверяем, способна ли нейросеть найти скрытые закономерности поверх 1,000,000 знаков без утечки данных (строгий сплит 0–80–90–100%).",
    tryNow:
      "Осмотрите 4 главных вывода вверху и пролистайте к разделу «Пределы стенда»: мы честно фиксируем MDE ≈ 0.27 п.п.",
    metricBadge: "H₀ предел: 10.0% | 3.3219 бит | 1M знаков",
  },
  {
    id: "sanity-and-synth",
    tab: "overview",
    scrollY: 540,
    kicker: "Акт 2/7 · Фальсифицируемость (H₀ vs H₁)",
    title: "Почему 10% на π — это научный факт, а не баг кода",
    claim:
      "Чтобы доказать исправность пайплайна, мы вшиваем в π синтетические правила (Hacked π) и проверяем позитивные BBP-контроли. Те же самые модели берут 100.0% на битовых правилах coord_ctrl_hex и 99.996% на цепной дроби e_cf.",
    tryNow:
      "Нажмите «True π» и «Backdoor V2» в интерактивном синтезаторе: услышите контраст между шумом и скрытыми аккордами правила.",
    metricBadge: "true_pi: 9.99% | coord_ctrl_hex: 100.0%",
  },
  {
    id: "atlas-battle",
    tab: "atlas",
    scrollY: 160,
    kicker: "Акт 3/7 · Битва констант, систем счисления и масштаба",
    title: "Алгоритмические ряды сдаются, иррациональные константы — нет",
    claim:
      "В Атласе собраны 9 последовательностей (Exp 2), три системы счисления Base-2/10/16 (Exp 3) и масштабирование 50K→1.54M (Exp 4). На 10K знаков π за 200 эпох сеть вызубрила Train (99.3%), но на Test провалилась в 10.7% (27.4 бит/символ).",
    tryNow:
      "Переключите вкладку на «Exp 4 (Масштаб)», посмотрите кривую переобучения и изоляцию LayerNorm для DigitCNN (ошибка упала в 7.3×).",
    metricBadge: "e_cf: 0.00024 бит | CNN LayerNorm heavy: 99.85%",
  },
  {
    id: "mech-interp-ablation",
    tab: "mech-interp",
    scrollY: 120,
    kicker: "Акт 4/7 · Причинная абляция и осциллограф",
    title: "Вскрываем конкретные головы внимания внутри «чёрного ящика»",
    claim:
      "Голова L0·H1 в задаче Backdoor собирает внимание на лагах t−24 и t−7: её отключение роняет Targeted-точность на −13.11 п.п. (p_holm < 10⁻¹⁶⁰). Внутри e_cf эмбеддинги цифр в 2D PCA встают в арифметические часы.",
    tryNow:
      "Кликните по клетке L0·H2 на пульте 3×4 для e_cf или понажимайте «Следующий триггер» на тёмном крипто-осциллографе.",
    metricBadge: "L0·H1 Backdoor: −13.11 п.п. | p < 10⁻¹⁶⁰",
  },
  {
    id: "mech-interp-xray",
    tab: "mech-interp",
    scrollY: 1650,
    kicker: "Акт 5/7 · Послойный X-Ray и 3D-орбиты",
    title: "От Embed к Layer 3: как рождается предсказание",
    claim:
      "Logit Lens показывает, как перенос разряда в Champernowne снимает неопределённость от Layer 1 (1.39 бит) к Layer 3 (0.00 бит). Матрица Q×K рисует диагональ периода t−96 на 1/97, а 3D PCA траектория показывает орбиты против хаоса «До обучения».",
    tryNow:
      "Выберите «1/97 (период 96)», включите «Матрица Q×K», затем переключите «Обученная / До обучения» и нажмите «Проиграть орбиту».",
    metricBadge: "PCA 3D Backdoor: 97.2% | 1/97: 70.1%",
  },
  {
    id: "sandbox-audit",
    tab: "sandbox",
    scrollY: 120,
    kicker: "Акт 6/7 · Порог сигнал / шум и ONNX в браузере",
    title: "Классическая статистика слепа к биективной закладке, нейросеть — нет",
    claim:
      "Биективная закладка на t−24 и t−7 сохраняет идеальное равномерное распределение (χ² p = 0.96) и нулевую автокорреляцию, но вскрывается весами Transformer прямо в браузере через WASM ONNX или на вашем GPU.",
    tryNow:
      "Откройте «Пресеты / Backdoor», подвигайте ползунок «Порог сигнал / шум p» (5%→100%) и запустите Browser ONNX-аудит.",
    metricBadge: "χ² p = 0.96 (молчит) vs TF Targeted: 100%",
  },
  {
    id: "arena-dream-summary",
    tab: "arena",
    scrollY: 0,
    kicker: "Акт 7/7 · Дуэль с человеком и итог исследования",
    title: "Проверьте свою интуицию против Трансформера, GRU и PPM-C",
    claim:
      "На Арене можно угадывать следующую цифру плечом к плечу с тремя алгоритмами, а в Dream Lab (Песочница → Сны) — наблюдать 2D Random Walk: спирали на 1/97 против броуновского блуждания на π. Главный вывод: нейросети — мощный криптоанализатор, но π держит нулевую гипотезу.",
    tryNow:
      "Сыграйте пару раундов на true_pi и csprng_backdoor или откройте Словарь терминов (кнопка выше) с мини-калькуляторами.",
    metricBadge: "Итог: π устойчиво к ML (≤ MDE 0.27 п.п.)",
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

  if (!open) return null;

  if (minimized) {
    return (
      <div className="fixed right-4 bottom-4 z-50 flex items-center gap-2 rounded-full border border-[var(--sig-h1)] bg-[var(--bg)]/95 px-3.5 py-2 shadow-lg backdrop-blur-md">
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
          className="ml-1 text-[var(--ink-muted)] hover:text-[var(--ink)]"
        >
          <X className="h-3.5 w-3.5" />
        </button>
      </div>
    );
  }

  return (
    <aside
      aria-label="Экскурсия по лаборатории"
      className="fixed right-4 bottom-4 z-50 w-[min(420px,calc(100vw-2rem))] rounded-[6px] border border-[var(--rule-strong)] bg-[var(--bg)]/96 p-4 shadow-2xl backdrop-blur-md"
    >
      <div className="flex items-center justify-between gap-2 border-b border-[var(--rule)] pb-2.5">
        <div className="flex items-center gap-2">
          <Compass className="h-4 w-4 text-[var(--sig-h1)]" />
          <span className="font-mono text-[11px] uppercase tracking-wider text-[var(--sig-h1)]">
            {step.kicker}
          </span>
        </div>
        <div className="flex items-center gap-1">
          {onOpenGlossary && (
            <button
              type="button"
              onClick={onOpenGlossary}
              title="Открыть словарь терминов"
              className="inline-flex items-center gap-1 rounded-[3px] border border-[var(--rule)] px-1.5 py-0.5 font-sans text-[10px] text-[var(--ink-2)] hover:border-[var(--sig-h1)] hover:text-[var(--ink)]"
            >
              <BookOpen className="h-3 w-3 text-[var(--sig-h1)]" />
              <span>Словарь</span>
            </button>
          )}
          <button
            type="button"
            onClick={() => setMinimized(true)}
            title="Свернуть панель"
            className="rounded-[3px] p-1 text-[var(--ink-muted)] hover:bg-[var(--bg-alt)] hover:text-[var(--ink)]"
          >
            <Minimize2 className="h-3.5 w-3.5" />
          </button>
          <button
            type="button"
            onClick={onClose}
            title="Завершить экскурсию (Esc)"
            className="rounded-[3px] p-1 text-[var(--ink-muted)] hover:bg-[var(--bg-alt)] hover:text-[var(--ink)]"
          >
            <X className="h-3.5 w-3.5" />
          </button>
        </div>
      </div>

      <div className="mt-3 space-y-2.5">
        <h3 className="font-serif text-[16px] leading-snug font-medium text-[var(--ink)]">
          {step.title}
        </h3>
        <p className="font-sans text-xs leading-relaxed text-[var(--ink-2)]">{step.claim}</p>

        <div className="rounded-[4px] border border-[var(--sig-h1)]/35 bg-[var(--sig-h1)]/5 p-2.5 text-xs">
          <div className="flex items-center gap-1.5 font-sans font-medium text-[var(--sig-h1)]">
            <Sparkles className="h-3.5 w-3.5 shrink-0" />
            <span>Попробовать прямо сейчас:</span>
          </div>
          <p className="mt-1 font-sans text-[11px] leading-relaxed text-[var(--ink)]">
            {step.tryNow}
          </p>
        </div>

        <div className="flex items-center justify-between font-mono text-[10px] text-[var(--ink-muted)]">
          <span>{step.metricBadge}</span>
          <span className="hidden sm:inline">клавиши ← / →</span>
        </div>
      </div>

      <div className="mt-4 flex items-center justify-between gap-2 border-t border-[var(--rule)] pt-3">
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

        <div className="flex items-center gap-1.5">
          <button
            type="button"
            disabled={stepIdx === 0}
            onClick={() => goToStep(stepIdx - 1)}
            className="inline-flex items-center gap-1 rounded-[3px] border border-[var(--rule-strong)] px-2.5 py-1 font-sans text-xs text-[var(--ink-2)] hover:text-[var(--ink)] disabled:opacity-40"
          >
            <ChevronLeft className="h-3.5 w-3.5" />
            Назад
          </button>
          {stepIdx < TOUR_STEPS.length - 1 ? (
            <button
              type="button"
              onClick={() => goToStep(stepIdx + 1)}
              className="inline-flex items-center gap-1 rounded-[3px] bg-[var(--sig-h1)] px-3 py-1 font-sans text-xs font-medium text-white hover:opacity-90"
            >
              Далее
              <ChevronRight className="h-3.5 w-3.5" />
            </button>
          ) : (
            <button
              type="button"
              onClick={onClose}
              className="inline-flex items-center gap-1 rounded-[3px] bg-[var(--ink)] px-3 py-1 font-sans text-xs font-medium text-[var(--bg)] hover:opacity-90"
            >
              Готово
            </button>
          )}
        </div>
      </div>
    </aside>
  );
}
