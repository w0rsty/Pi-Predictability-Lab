import { useEffect, useMemo, useRef, useState } from "react";
import type { LabData, TabId, ThemeMode } from "../../types/lab";
import {
  animateCounter,
  animateHeroEntrance,
  animateStaggerReveal,
  animateWorkbenchSwitch,
} from "../../utils/animeMotion";
import { PiPianoSynth, type PianoStreamKey } from "../hero/PiPianoSynth";
import { RandomWalkCanvas } from "../hero/RandomWalkCanvas";
import { MathTex } from "../ui/MathTex";
import { LeakageSimulator } from "../widgets/LeakageSimulator";

export type WorkbenchTab = "walk" | "piano" | "leakage";

interface OverviewViewProps {
  data: LabData;
  theme: ThemeMode;
  onNavigate: (tab: TabId, subHint?: string) => void;
  externalPianoStream: { label: string; digits: number[]; mask?: number[] | null } | null;
  onClearExternalPianoStream?: () => void;
  pianoOverride?: { key: PianoStreamKey; nonce: number };
  requestedWorkbench?: { module: WorkbenchTab; nonce: number };
  onWorkbenchChange?: (module: WorkbenchTab) => void;
}

interface ClaimRow {
  group: "H0" | "H1";
  claim: string;
  proof: string;
  limit: string;
  tex?: string;
  targetTab: TabId;
  targetHint?: string;
  targetLabel: string;
}

const CLAIMS: ClaimRow[] = [
  {
    group: "H0",
    claim: "Константы π, e, √2 и ГПСЧ (MT19937, CSPRNG) неразличимы моделями от равномерного кода",
    proof: "9.74–10.16% в Base-10 (3.3219–3.3248 бит при пределе 3.3219), McNemar p ∈ [0.17, 0.97] против Markov_k3",
    limit: "При N=99,936 окон MDE = 0.27 п.п. (power 80%, seed=42); корреляции слабее 0.27 п.п. не детектируются",
    tex: "\\log_2 10 \\approx 3.3219",
    targetTab: "atlas",
    targetHint: "exp2",
    targetLabel: "Открыть в Атласе (9 рядов)",
  },
  {
    group: "H0",
    claim: "Base-16 (мотивация BBP) и 20-битный индекс n → dₙ не дают авторегрессионного выигрыша",
    proof: "Base-16: 6.22–6.32%; n → dₙ (рандом-индексы): 6.26–6.27% (Base-16), 10.08–10.14% (Base-10) vs контроль coord_ctrl_hex: MLP 100.00% (Z=+1224.7σ)",
    limit: "Цифры π вычислены через mpmath, а не формулу BBP; на n mod 10 (coord_ctrl_mod10) сети берут только чётность (19.98–20.03%)",
    tex: "n \\to d_n",
    targetTab: "atlas",
    targetHint: "exp3",
    targetLabel: "Открыть в Атласе (Базы 2/10/16)",
  },
  {
    group: "H1",
    claim: "На алгоритмических рядах (e_cf, champernowne) нейросети уверенно обходят суффиксную модель PPM_o8",
    proof: "e_cf: DigitTransformer 99.996% (0.00024 бит) vs PPM_o8 57.71%; champernowne: DigitMLP 99.998% vs PPM_o8 19.99%",
    limit: "После позиции 488,889 в champernowne идут только 6-значные числа 100000..185184 — сети выучили шаг разряда 6",
    tex: "e = [2; 1, 2, 1, 1, 4, 1, \\dots]",
    targetTab: "atlas",
    targetHint: "exp2",
    targetLabel: "Открыть в Атласе (e_cf и Champernowne)",
  },
  {
    group: "H0",
    claim: "Рост окна (L=32..128) и весов (50K..1.5M) не помогает на π; без регуляризации сеть просто зубрит",
    proof: "true_pi: 9.73–10.14%, |Z| ≤ 2.84σ; на 10K знаков за 200 эпох 1.54M модель даёт 99.03% Train (99.27% пик) и 27.402 бит Test",
    limit: "В серии с разными окнами L на H₀ стоял patience=1; дробь 1/97 решается уже при L=32 из-за уникальности 2-грамм (10² > 97)",
    tex: "10^2 > 97",
    targetTab: "atlas",
    targetHint: "exp4",
    targetLabel: "Открыть в Атласе (Скейлинг)",
  },
  {
    group: "H1",
    claim: "Нейросети и LightGBM находят двухлаговую закладку в os.urandom, скрытую от χ², KS, ACF и PPM_o8",
    proof: "CNN 13.88% (Z=+40.9σ), TF 13.83% (CI [13.61%, 14.03%]), MLP 13.70%, LightGBM 13.57% (100.00% на mask==1); χ² p=0.957, PPM_o8 9.93%",
    limit: "Плотность триггеров 4.066%; тесты BigCrush/PractRand и полный перебор всех пар лагов не запускались",
    tex: "(4a + b + 5) \\bmod 10",
    targetTab: "mech-interp",
    targetHint: "#mech-backdoor",
    targetLabel: "Открыть в Мехинтерпе (осциллограф)",
  },
  {
    group: "H1",
    claim: "Абляция голов внимания (zero + mean) и линейные зонды находят рабочие модули без ложных тревог на π",
    proof: "Поправка Холма (120 тестов): 33/120 значимы, true_pi 0/12; L0-H2 e_cf -1.93 п.п., L0-H1 backdoor -13.11 п.п.",
    limit: "Фазы e_cf и 1/97 разделимы уже на RawOneHot (100%); размерности скрытых состояний GRU (160) и Transformer (96) разные",
    tex: "p_{\\text{holm}} < 0.05",
    targetTab: "mech-interp",
    targetHint: "#mech-ablation",
    targetLabel: "Открыть в Мехинтерпе (пульт 3×4)",
  },
];

const STAGES = [
  {
    code: "01",
    title: "Проверка пайплайна: π против 3-Tier Hacked π",
    metric: "100.0% на триггерах",
    summary: "Четыре архитектуры (~250K параметров): уровень случайного угадывания на π и решение синтетических правил Tier 1–3.",
    target: "atlas" as TabId,
    hint: "exp1",
  },
  {
    code: "02",
    title: "Сравнение 9 последовательностей (L = 64)",
    metric: "99.998% vs 9.99%",
    summary: "Иррациональные константы и ГПСЧ остаются у порога Шеннона; e_cf и Champernowne обходят суффиксную память PPM_o8.",
    target: "atlas" as TabId,
    hint: "exp2",
  },
  {
    code: "03",
    title: "Системы счисления Base-2 / Base-10 / Base-16",
    metric: "4.000–4.002 бит",
    summary: "Сверка 250K знаков Base-16 с 1M бит Base-2: локальные авторегрессионные модели не извлекают BBP-структуру из соседних знаков.",
    target: "atlas" as TabId,
    hint: "exp3",
  },
  {
    code: "04",
    title: "Масштабирование окна и тест запоминания 10K",
    metric: "27.402 бит Test",
    summary: "Увеличение окна (32..128) и ёмкости (50K..1.54M) не улучшает прогноз на π; снятие регуляризации ведёт к зубрёжке 99.27% Train.",
    target: "atlas" as TabId,
    hint: "exp4",
  },
  {
    code: "05",
    title: "Мехинтерп, PCA-геометрия и аудит закладки",
    metric: "Z = +192.5σ",
    summary: "Абляция 12 голов с поправкой Холма (0/12 ложных на π), кольца PCA и локализация двухлаговой закладки (t−24, t−7).",
    target: "mech-interp" as TabId,
    hint: "#mech-ablation",
  },
];

function formatTestsCountRu(n: number): string {
  const mod100 = Math.abs(n) % 100;
  const mod10 = mod100 % 10;
  if (mod100 >= 11 && mod100 <= 19) return `${n} автотестов`;
  if (mod10 === 1) return `${n} автотест`;
  if (mod10 >= 2 && mod10 <= 4) return `${n} автотеста`;
  return `${n} автотестов`;
}

export function OverviewView({
  data,
  theme,
  onNavigate,
  externalPianoStream,
  onClearExternalPianoStream,
  pianoOverride,
  requestedWorkbench,
  onWorkbenchChange,
}: OverviewViewProps) {
  const [claimFilter, setClaimFilter] = useState<"ALL" | "H0" | "H1">("ALL");
  const [workbenchTab, setWorkbenchTab] = useState<WorkbenchTab>(
    requestedWorkbench?.module ?? "walk",
  );
  const [showAllModules, setShowAllModules] = useState<boolean>(false);

  const rootRef = useRef<HTMLDivElement>(null);
  const h1Ref = useRef<HTMLHeadingElement>(null);
  const heroSideRef = useRef<HTMLDivElement>(null);
  const heroWalkRef = useRef<HTMLDivElement>(null);
  const workbenchStageRef = useRef<HTMLDivElement>(null);
  const claimsTableRef = useRef<HTMLTableSectionElement>(null);

  useEffect(() => {
    if (pianoOverride) {
      setWorkbenchTab("piano");
      onWorkbenchChange?.("piano");
    }
  }, [pianoOverride?.nonce]);

  useEffect(() => {
    if (requestedWorkbench?.module) {
      setShowAllModules(false);
      setWorkbenchTab(requestedWorkbench.module);
    }
  }, [requestedWorkbench?.nonce, requestedWorkbench?.module]);

  useEffect(() => {
    const root = rootRef.current;
    if (!root) return;
    const kpiItems = Array.from(root.querySelectorAll("[data-hero-kpi]"));
    const stageItems = Array.from(root.querySelectorAll("[data-stage-row]"));
    const cleanHero = animateHeroEntrance(
      h1Ref.current,
      heroSideRef.current,
      heroWalkRef.current,
      kpiItems,
      stageItems,
    );
    const cleanCounters = [
      animateCounter(
        root.querySelector<HTMLElement>("[data-kpi-val='bits']"),
        0,
        3.3219,
        (v) => `${v.toFixed(4)} бит`,
        950,
      ),
      animateCounter(
        root.querySelector<HTMLElement>("[data-kpi-val='h1']"),
        0,
        99.998,
        (v) => `${v.toFixed(3)}%`,
        1050,
      ),
      animateCounter(
        root.querySelector<HTMLElement>("[data-kpi-val='bd']"),
        0,
        100.0,
        (v) => `${v.toFixed(2)}%`,
        1100,
      ),
      animateCounter(
        root.querySelector<HTMLElement>("[data-kpi-val='fp']"),
        12,
        0,
        (v) => `${Math.round(v)} / 12`,
        900,
      ),
    ];
    return () => {
      cleanHero();
      cleanCounters.forEach((fn) => fn());
    };
  }, []);

  useEffect(() => {
    return animateWorkbenchSwitch(workbenchStageRef.current);
  }, [workbenchTab, showAllModules]);

  useEffect(() => {
    const tbody = claimsTableRef.current;
    if (!tbody) return;
    const rows = Array.from(tbody.querySelectorAll("[data-claim-row]"));
    return animateStaggerReveal(rows, {
      delayStep: 50,
      duration: 380,
      offsetY: 14,
      offsetX: -10,
      scaleFrom: 0.985,
    });
  }, [claimFilter]);

  const filteredClaims = useMemo(
    () => (claimFilter === "ALL" ? CLAIMS : CLAIMS.filter((c) => c.group === claimFilter)),
    [claimFilter],
  );

  const openWorkbenchModule = (tab: WorkbenchTab) => {
    setShowAllModules(false);
    setWorkbenchTab(tab);
    onWorkbenchChange?.(tab);
    window.setTimeout(() => {
      document.getElementById("lab-workbench")?.scrollIntoView({ behavior: "smooth", block: "start" });
    }, 40);
  };

  return (
    <div ref={rootRef} className="space-y-12 pb-20">
      {/* ЧИСТАЯ ИНЖЕНЕРНАЯ ШАПКА НА ЛИСТЕ */}
      <section className="space-y-8 pt-2">
        <div className="grid gap-8 lg:grid-cols-[1.35fr_0.65fr] lg:items-end">
          <div className="space-y-3">
            <div className="font-mono text-[11px] tracking-[0.06em] text-[var(--ink-muted)] uppercase">
              PI-PREDICTABILITY LAB · 10⁶ ЦИФР · 80/10/10 СРЕЗ
            </div>
            <h1
              ref={h1Ref}
              aria-label="Можно ли предсказать следующую цифру числа π?"
              className="font-sans text-[34px] leading-[1.08] font-semibold tracking-[-0.028em] text-[var(--ink)] sm:text-[46px] lg:text-[52px]"
              style={{ textWrap: "balance" }}
            >
              Можно ли предсказать следующую цифру числа π?
            </h1>
          </div>

          <div
            ref={heroSideRef}
            className="space-y-4 border-t border-[var(--rule)] pt-4 lg:border-t-0 lg:border-l lg:pt-0 lg:pl-6"
          >
            <p className="text-sm leading-relaxed text-[var(--ink-2)]">
              Тестируем MLP, 1D-CNN, GRU, Transformer и алгоритм сжатия{" "}
              <code className="font-mono text-[var(--ink)]">PPM-C</code> на миллионе знаков{" "}
              <MathTex tex="\pi, e, \sqrt{2}" /> и ГПСЧ: почему честный сплит даёт ровно 10%, откуда
              берутся статьи про «96% точности» и как те же сети находят скрытые закладки в шуме.
            </p>
            <div className="flex flex-wrap gap-2">
              <button
                type="button"
                onClick={() => openWorkbenchModule("leakage")}
                className="btn-tactile rounded-[4px] border border-[var(--sig-h1)] bg-[var(--sig-h1)] px-3 py-1.5 font-sans text-xs font-medium text-white hover:opacity-95"
              >
                Разобрать утечку 96%
              </button>
              <button
                type="button"
                onClick={() => openWorkbenchModule("piano")}
                className="btn-tactile rounded-[4px] border border-[var(--rule-strong)] bg-[var(--bg-alt)] px-3 py-1.5 font-sans text-xs font-medium text-[var(--ink)] hover:border-[var(--ink)]"
              >
                Аудиостенд
              </button>
              <button
                type="button"
                onClick={() => onNavigate("sandbox")}
                className="btn-tactile rounded-[4px] border border-[var(--rule-strong)] bg-transparent px-3 py-1.5 font-sans text-xs font-medium text-[var(--ink-2)] hover:border-[var(--ink)] hover:text-[var(--ink)]"
              >
                Песочница →
              </button>
            </div>
          </div>
        </div>

        {/* ЧЕТЫРЕ ГЛАВНЫХ ОРИЕНТИРА БЕЗ ДЕКОРАТИВНЫХ РАМОК */}
        <div className="grid grid-cols-2 divide-y divide-[var(--rule)] border-y border-[var(--rule-strong)] lg:grid-cols-4 lg:divide-x lg:divide-y-0">
          <div data-hero-kpi className="py-4 pr-4">
            <div className="font-sans text-xs text-[var(--ink-muted)]">
              Предел Шеннона <span className="font-mono">(log₂ 10)</span>
            </div>
            <div
              data-kpi-val="bits"
              className="mt-1 font-mono text-2xl font-medium tabular-nums text-[var(--sig-h0)]"
            >
              3.3219 бит
            </div>
            <div className="mt-0.5 font-mono text-[11px] text-[var(--ink-muted)]">
              π на тесте: 9.99% · MDE 0.27 п.п.
            </div>
          </div>

          <div data-hero-kpi className="py-4 pl-4 lg:px-5">
            <div className="font-sans text-xs text-[var(--ink-muted)]">
              Алгоритмические ряды (H₁)
            </div>
            <div
              data-kpi-val="h1"
              className="mt-1 font-mono text-2xl font-medium tabular-nums text-[var(--ink)]"
            >
              99.998%
            </div>
            <div className="mt-0.5 font-mono text-[11px] text-[var(--ink-muted)]">
              Champernowne и e_cf против PPM-C
            </div>
          </div>

          <div data-hero-kpi className="py-4 pr-4 lg:px-5">
            <div className="font-sans text-xs text-[var(--ink-muted)]">
              Точность на триггерах (t−24, t−7)
            </div>
            <div
              data-kpi-val="bd"
              className="mt-1 font-mono text-2xl font-medium tabular-nums text-[var(--sig-h1)]"
            >
              100.00%
            </div>
            <div className="mt-0.5 font-mono text-[11px] text-[var(--ink-muted)]">
              χ² p = 0.957 · Z = +192.5σ
            </div>
          </div>

          <div data-hero-kpi className="py-4 pl-4 lg:pl-5">
            <div className="font-sans text-xs text-[var(--ink-muted)]">
              Ложные головы на π (Холм)
            </div>
            <div
              data-kpi-val="fp"
              className="mt-1 font-mono text-2xl font-medium tabular-nums text-[var(--ink)]"
            >
              0 / 12
            </div>
            <div className="mt-0.5 font-mono text-[11px] text-[var(--ink-muted)]">
              {formatTestsCountRu(data.meta.cpu_tests_count)} · окно L = 64
            </div>
          </div>
        </div>
      </section>

      {/* ЕДИНЫЙ НАСТОЛЬНЫЙ СТЕНД ПРИБОРОВ: ПЕРЕКЛЮЧАТЕЛЬ МОДУЛЕЙ + ОПЦИЯ СОВМЕСТНОГО ПРОСМОТРА */}
      <section id="lab-workbench" ref={heroWalkRef} className="space-y-3 scroll-mt-20">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="inline-flex flex-wrap gap-1.5 rounded-[5px] border border-[var(--rule-strong)] bg-[var(--bg-alt)] p-1">
            {(
              [
                { id: "walk", code: "01", label: "Плоттер блуждания" },
                { id: "piano", code: "02", label: "Аудиостенд" },
                { id: "leakage", code: "03", label: "Утечка shuffle=True" },
              ] as const
            ).map((mod) => {
              const active = !showAllModules && workbenchTab === mod.id;
              return (
                <button
                  key={mod.id}
                  type="button"
                  data-testid={`workbench-tab-${mod.id}`}
                  onClick={() => {
                    setShowAllModules(false);
                    setWorkbenchTab(mod.id);
                    onWorkbenchChange?.(mod.id);
                  }}
                  className={`btn-tactile inline-flex items-center gap-2 rounded-[4px] px-3 py-1.5 font-sans text-xs font-medium ${
                    active
                      ? "bg-[var(--ink)] text-[var(--bg)]"
                      : "bg-transparent text-[var(--ink-2)] shadow-none hover:text-[var(--ink)]"
                  }`}
                >
                  <span
                    className={`font-mono text-[10px] ${
                      active ? "text-[var(--dev-signal)]" : "text-[var(--ink-muted)]"
                    }`}
                  >
                    {mod.code}
                  </span>
                  <span>{mod.label}</span>
                </button>
              );
            })}
          </div>

          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => setShowAllModules((v) => !v)}
              className={`btn-tactile rounded-[4px] border px-3 py-1.5 font-mono text-[11px] ${
                showAllModules
                  ? "border-[var(--sig-h1)] bg-[var(--bg-alt)] text-[var(--ink)]"
                  : "border-[var(--rule-strong)] bg-[var(--bg)] text-[var(--ink-2)] hover:text-[var(--ink)]"
              }`}
            >
              {showAllModules ? "Свернуть в 1 слот" : "Показать плоттер + аудио"}
            </button>
            <button
              type="button"
              onClick={() => onNavigate("mech-interp")}
              className="btn-tactile rounded-[4px] border border-[var(--rule-strong)] bg-[var(--bg)] px-3 py-1.5 font-sans text-xs font-medium text-[var(--ink)] hover:border-[var(--sig-h1)]"
            >
              Мехинтерп →
            </button>
          </div>
        </div>

        <div ref={workbenchStageRef} className="space-y-6">
          {(showAllModules || workbenchTab === "walk") && (
            <RandomWalkCanvas
              samples={data.samples}
              theme={theme}
              height={370}
              sidePanel={({ label, hint, presetButtons }) => (
                <div className="flex h-full flex-col justify-between space-y-5">
                  <div className="space-y-4">
                    <div>
                      <div className="font-mono text-[10px] tracking-[0.08em] text-[var(--device-ink-muted)] uppercase">
                        STREAM · 2D WALK
                      </div>
                      <div className="mt-2">{presetButtons}</div>
                      <p className="mt-2.5 font-sans text-xs leading-relaxed text-[var(--device-ink-2)]">
                        <span className="font-medium text-[var(--device-ink)]">{label}</span> — {hint}
                      </p>
                    </div>

                    <div className="space-y-2 border-t border-[var(--device-rule)] pt-4 font-mono text-[11px] text-[var(--device-ink-2)]">
                      <div className="flex items-center justify-between">
                        <span>Угол шага d</span>
                        <span className="text-[var(--device-ink)]">36° · d</span>
                      </div>
                      <div className="flex items-center justify-between">
                        <span>Диффузия шума</span>
                        <span className="text-[var(--dev-h0)]">R ≈ √N</span>
                      </div>
                      <div className="flex items-center justify-between">
                        <span>Бирюзовый контур</span>
                        <span className="text-[var(--dev-h0)]">эталон π</span>
                      </div>
                    </div>
                  </div>

                  <div className="flex flex-wrap gap-2 border-t border-[var(--device-rule)] pt-4">
                    <button
                      type="button"
                      onClick={() => openWorkbenchModule("piano")}
                      className="btn-device flex-1 rounded-[4px] bg-[var(--device-ink)] px-3 py-2 font-sans text-xs font-medium text-[var(--device-bg)]"
                    >
                      Слушать в аудиостенде
                    </button>
                    <button
                      type="button"
                      onClick={() => openWorkbenchModule("leakage")}
                      className="btn-device rounded-[4px] border border-[var(--device-rule-strong)] bg-[var(--device-well)] px-3 py-2 font-sans text-xs text-[var(--device-ink)] hover:border-[var(--dev-signal)]"
                    >
                      Аудит утечки
                    </button>
                  </div>
                </div>
              )}
            />
          )}

          {(showAllModules || workbenchTab === "piano") && (
            <PiPianoSynth
              samples={data.samples}
              externalStream={externalPianoStream}
              onClearExternalStream={onClearExternalPianoStream}
              activeStreamOverride={pianoOverride}
            />
          )}

          {!showAllModules && workbenchTab === "leakage" && (
            <LeakageSimulator digits={data.samples.true_pi.digits} variant="workbench" />
          )}
        </div>
      </section>

      {/* ПЯТЬ ЭТАПОВ ИССЛЕДОВАНИЯ (БЕЗ ДЕКОРАТИВНЫХ УГОЛКОВ) */}
      <section className="space-y-4">
        <div className="flex flex-wrap items-baseline justify-between gap-2">
          <h2 className="font-sans text-xl font-semibold tracking-tight text-[var(--ink)]">
            Пять серий экспериментов
          </h2>
          <span className="font-sans text-xs text-[var(--ink-muted)]">
            Нажмите на строку, чтобы открыть графики и таблицы
          </span>
        </div>

        <div className="divide-y divide-[var(--rule)] border-y border-[var(--rule-strong)]">
          {STAGES.map((stage) => (
            <button
              key={stage.code}
              data-stage-row
              type="button"
              onClick={() => onNavigate(stage.target, stage.hint)}
              className="group flex w-full flex-col gap-3 px-2 py-4 text-left transition-colors hover:bg-[var(--bg-hover)] sm:flex-row sm:items-center sm:gap-6"
            >
              <span className="w-[44px] shrink-0 font-mono text-sm font-medium tabular-nums text-[var(--ink-muted)] transition-colors group-hover:text-[var(--sig-h1)]">
                {stage.code}
              </span>

              <div className="min-w-0 flex-1">
                <div className="font-sans text-[15px] font-medium text-[var(--ink)]">
                  {stage.title}
                </div>
                <div className="mt-0.5 text-xs leading-relaxed text-[var(--ink-2)]">
                  {stage.summary}
                </div>
              </div>

              <div className="flex shrink-0 items-center justify-between gap-4 sm:w-[220px] sm:justify-end">
                <span className="font-mono text-xs font-medium tabular-nums text-[var(--sig-h1)]">
                  {stage.metric}
                </span>
                <span className="font-mono text-sm text-[var(--ink-muted)] transition-transform duration-150 group-hover:translate-x-1 group-hover:text-[var(--ink)]">
                  →
                </span>
              </div>
            </button>
          ))}
        </div>
      </section>

      {/* СВОДКА РЕЗУЛЬТАТОВ И ГРАНИЦЫ МЕТОДА */}
      <section className="-mx-5 bg-[var(--bg-alt)] px-5 py-10 sm:-mx-6 sm:px-6 lg:-mx-12 lg:px-12">
        <div className="space-y-5">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <h2 className="font-sans text-xl font-semibold tracking-tight text-[var(--ink)]">
              Итоги экспериментов и границы метода
            </h2>

            <div className="flex items-center gap-5 border-b border-[var(--rule)] font-sans text-xs font-medium">
              {(["ALL", "H0", "H1"] as const).map((f) => (
                <button
                  key={f}
                  type="button"
                  onClick={() => setClaimFilter(f)}
                  className={`-mb-px border-b-2 pb-1.5 transition-colors ${
                    claimFilter === f
                      ? "border-[var(--sig-h1)] text-[var(--ink)]"
                      : "border-transparent text-[var(--ink-muted)] hover:text-[var(--ink-2)]"
                  }`}
                >
                  {f === "ALL" ? "Все (6)" : f}
                </button>
              ))}
            </div>
          </div>

          <div
            tabIndex={0}
            role="region"
            aria-label="Сводка экспериментальных тезисов, результатов и ограничений"
            className="lab-table-wrapper"
          >
            <table className="booktabs-table min-w-[680px] text-left text-xs">
              <thead>
                <tr className="font-sans text-xs font-medium text-[var(--ink-2)]">
                  <th className="py-3 pr-4">Гипотеза</th>
                  <th className="py-3 pr-5">Проверяемый тезис</th>
                  <th className="py-3 pr-5">Результат на тесте (results/)</th>
                  <th className="py-3">Ограничения</th>
                </tr>
              </thead>
              <tbody ref={claimsTableRef}>
                {filteredClaims.map((row, idx) => (
                  <tr
                    key={`${claimFilter}-${idx}`}
                    data-claim-row
                    onClick={() => onNavigate(row.targetTab, row.targetHint)}
                    role="button"
                    tabIndex={0}
                    onKeyDown={(e) => {
                      if (e.key === "Enter" || e.key === " ") {
                        e.preventDefault();
                        onNavigate(row.targetTab, row.targetHint);
                      }
                    }}
                    title={`Нажмите, чтобы перейти: ${row.targetLabel}`}
                    className="group cursor-pointer align-top transition-colors hover:bg-[var(--bg-hover)] focus-visible:bg-[var(--bg-hover)] focus-visible:outline-none"
                  >
                    <td className="py-4 pr-4">
                      <span
                        className={`inline-block rounded-[3px] border px-1.5 py-0.5 font-mono text-[10px] font-medium ${
                          row.group === "H1"
                            ? "border-[var(--sig-h1)]/50 text-[var(--sig-h1)]"
                            : "border-[var(--sig-h0)]/45 text-[var(--sig-h0)]"
                        }`}
                      >
                        {row.group}
                      </span>
                    </td>
                    <td className="py-4 pr-5 font-medium text-[var(--ink)]">
                      <div>{row.claim}</div>
                      {row.tex && (
                        <div className="mt-1 text-[11px] text-[var(--ink-muted)]">
                          <MathTex tex={row.tex} />
                        </div>
                      )}
                    </td>
                    <td className="py-4 pr-5 font-mono text-[11px] leading-relaxed text-[var(--ink-2)]">
                      <div>{row.proof}</div>
                      <div className="mt-1.5 inline-flex items-center gap-1 font-sans text-[11px] font-medium text-[var(--sig-h1)] opacity-85 transition-opacity group-hover:opacity-100">
                        <span>{row.targetLabel} →</span>
                      </div>
                    </td>
                    <td className="py-4 text-xs leading-relaxed text-[var(--ink-muted)]">
                      {row.limit}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </section>
    </div>
  );
}
