import { useEffect, useMemo, useRef, useState } from "react";
import { Volume2, VolumeX } from "lucide-react";
import type {
  AblationResponse,
  HeadAblationRow,
  LabData,
  MechInterpXRayEntry,
  ThemeMode,
} from "../../types/lab";
import { animateSvgOscilloscope } from "../../utils/animeMotion";
import { getPlotlyColors } from "../../utils/plotlyTheme";
import { playToggleClick } from "../../utils/tactileAudio";
import { CornerReticles } from "../ui/CornerReticles";
import { PlotlyChart } from "../ui/PlotlyChart";
import { TransformerXRayPanel } from "./TransformerXRayPanel";

interface MechInterpViewProps {
  data: LabData;
  theme: ThemeMode;
  isGpuConnected: boolean;
  onOpenGpuModal: () => void;
  onAblateGpu: (payload: {
    dataset: string;
    ablate_heads: [number, number][];
    max_windows?: number;
  }) => Promise<AblationResponse>;
  onInspectXrayGpu?: (payload: {
    dataset:
      | "true_pi"
      | "e_cf"
      | "champernowne"
      | "rational_1_97"
      | "rational_1_999983"
      | "csprng_backdoor";
    sample_idx?: number | null;
    find_next_trigger?: boolean;
    traj_steps?: number;
    focus_layer?: number | null;
    focus_head?: number | null;
  }) => Promise<MechInterpXRayEntry>;
}

const ABLATION_DATASETS: Array<{
  id: string;
  label: string;
  subsets: Array<{ id: string; label: string }>;
  defaultHead: { layer: number; head: number };
}> = [
  {
    id: "e_cf",
    label: "e_cf",
    subsets: [
      { id: "all", label: "all" },
      { id: "even_2k", label: "even_2k" },
      { id: "const_1_sep", label: "const_1_sep" },
    ],
    defaultHead: { layer: 0, head: 2 },
  },
  {
    id: "csprng_backdoor",
    label: "Backdoor",
    subsets: [
      { id: "targeted", label: "targeted (mask=1)" },
      { id: "all", label: "all" },
    ],
    defaultHead: { layer: 0, head: 1 },
  },
  {
    id: "champernowne",
    label: "Champernowne",
    subsets: [
      { id: "all", label: "all" },
      { id: "carry_over", label: "carry_over" },
      { id: "non_carry", label: "non_carry" },
      { id: "carry_digit", label: "carry_digit" },
      { id: "inc_digit", label: "inc_digit" },
    ],
    defaultHead: { layer: 0, head: 0 },
  },
  {
    id: "rational_1_97",
    label: "1/97",
    subsets: [{ id: "all", label: "all" }],
    defaultHead: { layer: 0, head: 0 },
  },
  {
    id: "true_pi",
    label: "true_pi (H₀)",
    subsets: [{ id: "all", label: "all" }],
    defaultHead: { layer: 0, head: 2 },
  },
];

const EMB_OPTIONS: Array<{ key: string; label: string }> = [
  { key: "e_cf", label: "e_cf (структура)" },
  { key: "rational_1_999983", label: "1/999983 (сильные часы)" },
  { key: "champernowne", label: "Champernowne" },
  { key: "rational_1_97", label: "1/97" },
  { key: "true_pi", label: "true_pi (контроль)" },
  { key: "memorization_10k_heavy", label: "10K Mem" },
];

function formatPVal(raw: number | string): string {
  if (typeof raw === "string") return raw;
  if (raw < 1e-4) return raw.toExponential(2);
  return raw.toFixed(4);
}

function formatHeadRoleRu(role?: string, isSig?: boolean): string {
  const map: Record<string, string> = {
    redundant: "Дублирующая (отключение не влияет)",
    significant_circuit: "Ключевая схема вычисления",
    even_2k_attention: "Внимание на чётные звенья 2k",
    carry_boundary: "Отслеживание переноса разряда",
    backdoor_lag_circuit: "Привязка к лагам закладки t−24 / t−7",
  };
  if (role && map[role]) return map[role];
  if (role) return role;
  return isSig ? "Значимая схема (Holm)" : "Дублирующая (не влияет)";
}

export function MechInterpView({
  data,
  theme,
  isGpuConnected,
  onOpenGpuModal,
  onAblateGpu,
  onInspectXrayGpu,
}: MechInterpViewProps) {
  const c = useMemo(() => getPlotlyColors(theme), [theme]);

  // 1. Состояние пульта абляции 3×4
  const [ablationDataset, setAblationDataset] = useState<string>("e_cf");
  const [ablationSubset, setAblationSubset] = useState<string>("all");
  const [disabledHeads, setDisabledHeads] = useState<Set<string>>(new Set());
  const [focusedHead, setFocusedHead] = useState<{ layer: number; head: number }>({
    layer: 0,
    head: 2,
  });
  const [toggleSound, setToggleSound] = useState<boolean>(true);
  const [gpuResult, setGpuResult] = useState<AblationResponse | null>(null);
  const [gpuError, setGpuError] = useState<string | null>(null);
  const [isRunningGpu, setIsRunningGpu] = useState(false);
  const ablationReqIdRef = useRef(0);

  const activeDsConfig =
    ABLATION_DATASETS.find((d) => d.id === ablationDataset) ?? ABLATION_DATASETS[0];

  const ablationRows = useMemo<HeadAblationRow[]>(() => {
    const src =
      ablationDataset === "csprng_backdoor"
        ? data.exp5_mech_interp.head_ablation_backdoor
        : data.exp5_mech_interp.head_ablation.filter((r) => r.dataset === ablationDataset);

    const bySubset = src.filter((r) => r.subset === ablationSubset);
    if (bySubset.length > 0) return bySubset;
    return src.filter((r) => !r.subset || r.subset === "all");
  }, [ablationDataset, ablationSubset, data.exp5_mech_interp]);

  const headMap = useMemo(() => {
    const map = new Map<string, HeadAblationRow>();
    for (const row of ablationRows) {
      map.set(`${row.layer}-${row.head}`, row);
    }
    return map;
  }, [ablationRows]);

  const runLiveAblation = async (nextDisabled: Set<string>, dataset: string) => {
    if (!isGpuConnected) return;
    const reqId = ++ablationReqIdRef.current;
    setIsRunningGpu(true);
    setGpuError(null);
    try {
      const pairs: [number, number][] = Array.from(nextDisabled).map((k) => {
        const [l, h] = k.split("-").map(Number);
        return [l, h];
      });
      const res = await onAblateGpu({
        dataset,
        ablate_heads: pairs,
        max_windows: 2048,
      });
      if (reqId !== ablationReqIdRef.current) return;
      setGpuResult(res);
    } catch (err) {
      if (reqId !== ablationReqIdRef.current) return;
      setGpuError(err instanceof Error ? err.message : "Ошибка GPU-абляции");
    } finally {
      if (reqId === ablationReqIdRef.current) {
        setIsRunningGpu(false);
      }
    }
  };

  const toggleHead = (layer: number, head: number) => {
    const key = `${layer}-${head}`;
    setFocusedHead({ layer, head });
    const next = new Set(disabledHeads);
    const willTurnOff = !next.has(key);
    if (willTurnOff) next.add(key);
    else next.delete(key);

    if (toggleSound) {
      playToggleClick(!willTurnOff);
    }

    setDisabledHeads(next);
    if (isGpuConnected) {
      void runLiveAblation(next, ablationDataset);
    } else {
      setGpuResult(null);
    }
  };

  const handleDatasetChange = (dsId: string) => {
    ablationReqIdRef.current += 1;
    const cfg = ABLATION_DATASETS.find((d) => d.id === dsId) ?? ABLATION_DATASETS[0];
    setAblationDataset(dsId);
    setAblationSubset(cfg.subsets[0].id);
    setDisabledHeads(new Set());
    setGpuResult(null);
    setGpuError(null);
    setIsRunningGpu(false);
    setFocusedHead(cfg.defaultHead);
  };

  const resetHeads = () => {
    ablationReqIdRef.current += 1;
    if (toggleSound && disabledHeads.size > 0) {
      playToggleClick(true);
    }
    setDisabledHeads(new Set());
    setGpuResult(null);
    setGpuError(null);
    setIsRunningGpu(false);
    if (isGpuConnected) {
      void runLiveAblation(new Set(), ablationDataset);
    }
  };

  const baselineAcc = ablationRows[0]?.base_acc ?? 0;
  const focusedRow = headMap.get(`${focusedHead.layer}-${focusedHead.head}`) ?? ablationRows[0];

  const estimatedConfigDeltaPp = useMemo(() => {
    if (disabledHeads.size === 0) return 0;
    if (disabledHeads.size === 1) {
      const [onlyKey] = Array.from(disabledHeads);
      return headMap.get(onlyKey)?.delta_acc_pp ?? 0;
    }
    let sum = 0;
    for (const k of disabledHeads) {
      sum += headMap.get(k)?.delta_acc_pp ?? 0;
    }
    return sum;
  }, [disabledHeads, headMap]);

  const useTargetedGpu =
    gpuResult &&
    ablationDataset === "csprng_backdoor" &&
    ablationSubset === "targeted" &&
    gpuResult.targeted_baseline_acc !== null &&
    gpuResult.targeted_ablated_acc !== null;

  const displayBaseAccPct = useTargetedGpu
    ? gpuResult.targeted_baseline_acc! * 100
    : gpuResult
      ? gpuResult.baseline_acc * 100
      : baselineAcc * 100;

  const displayAblatedAccPct = useTargetedGpu
    ? gpuResult.targeted_ablated_acc! * 100
    : gpuResult
      ? gpuResult.ablated_acc * 100
      : Math.max(0, Math.min(100, displayBaseAccPct + estimatedConfigDeltaPp));

  const displayConfigDeltaPp = useTargetedGpu
    ? gpuResult.targeted_delta_acc_pp ?? 0
    : gpuResult
      ? gpuResult.delta_acc_pp
      : estimatedConfigDeltaPp;

  // 2. Крипто-осциллограф (CSPRNG Backdoor)
  const backdoor = data.samples.csprng_backdoor;
  const triggers = backdoor.triggers;
  const [triggerCursor, setTriggerCursor] = useState(0);
  const cryptoSvgRef = useRef<SVGSVGElement>(null);

  useEffect(() => {
    return animateSvgOscilloscope(cryptoSvgRef.current);
  }, [triggerCursor]);
  const currentTrig = triggers[triggerCursor % Math.max(1, triggers.length)];
  const targetLocalIdx = currentTrig ? currentTrig.t : 35;
  const winStart = Math.max(0, targetLocalIdx - 26);
  const winEnd = Math.min(backdoor.digits.length, targetLocalIdx + 3);
  const winDigits = backdoor.digits.slice(winStart, winEnd);
  const winMask = backdoor.mask.slice(winStart, winEnd);

  const cryptoAttn = data.exp5_mech_interp.crypto_attn_profile;
  const cryptoDetectors = useMemo(
    () => data.exp5_mech_interp.metrics.filter((m) => m.module === "Module2_CryptoBackdoor"),
    [data.exp5_mech_interp.metrics]
  );

  // 3. Геометрия эмбеддингов (PCA) + Linear Probing
  const [embKey, setEmbKey] = useState<string>("e_cf");
  const embEntry =
    data.exp5_mech_interp.embedding_geometry[embKey] ??
    data.exp5_mech_interp.embedding_geometry.e_cf;
  const embPi = data.exp5_mech_interp.embedding_geometry.true_pi;
  const probingRows = data.exp5_mech_interp.linear_probing;

  return (
    <div className="space-y-14 pb-20">
      {/* Открытая шапка на бумаге + оглавление раздела */}
      <header className="space-y-5 border-b border-[var(--rule)] pb-6">
        <div className="grid gap-4 md:grid-cols-[1fr_auto] md:items-end">
          <div>
            <span className="desk-kicker text-[var(--sig-h1)]">
              ЭКСПЕРИМЕНТ 5 · МЕХАНИСТИЧЕСКАЯ ИНТЕРПРЕТИРУЕМОСТЬ
            </span>
            <h1 className="mt-1 font-sans text-3xl font-semibold tracking-tight text-[var(--ink)] sm:text-4xl">
              Внутренняя механика трансформера
            </h1>
            <p className="mt-2 max-w-3xl text-sm leading-relaxed text-[var(--ink-2)]">
              Высокая точность на тесте ещё не объясняет, <strong className="font-medium text-[var(--ink)]">как</strong> модель получила ответ.
              Ниже собраны четыре прибора для разбора обученного{" "}
              <code className="font-mono text-[var(--ink)]">DigitTransformer</code>: по-головая абляция внимания,
              осциллограф поиска закладки в <code className="font-mono text-[var(--ink)]">os.urandom</code>,
              геометрия цифр в PCA и послойное формирование прогноза.
            </p>
          </div>
          <div className="font-sans text-xs text-[var(--ink-muted)] md:text-right">
            <div>3 слоя × 4 головы · поправка Холма–Бонферрони</div>
            <div className="font-mono text-[11px]">120 проверок · 33 значимых · 0/12 ложных на π</div>
          </div>
        </div>

        {/* Быстрая навигация по 4 блокам */}
        <nav aria-label="Разделы Мехинтерпа" className="flex flex-wrap gap-2">
          {[
            { href: "#mech-ablation", label: "1. Пульт отключения голов (3×4)" },
            { href: "#mech-backdoor", label: "2. Как сеть находит закладку в шуме" },
            { href: "#mech-pca-probe", label: "3. Карта цифр 0..9 и зонды памяти" },
            { href: "#mech-xray", label: "4. Послойный X-Ray и 3D-орбиты" },
          ].map((item) => (
            <a
              key={item.href}
              href={item.href}
              className="rounded-[4px] border border-[var(--rule-strong)] bg-[var(--bg-alt)]/60 px-3 py-1.5 font-sans text-xs text-[var(--ink)] transition-colors hover:border-[var(--sig-h1)] hover:text-[var(--sig-h1)]"
            >
              {item.label}
            </a>
          ))}
        </nav>
      </header>

      {/* БЛОК 1: ПОНЯТНОЕ ВВЕДЕНИЕ + ПУЛЬТ АБЛЯЦИИ 3×4 */}
      <section id="mech-ablation" className="space-y-4 scroll-mt-20">
        <div className="grid gap-4 lg:grid-cols-12 lg:items-end">
          <div className="lg:col-span-8">
            <h2 className="font-sans text-2xl font-semibold tracking-tight text-[var(--ink)]">
              1. Пульт отключения голов внимания (Причинная абляция)
            </h2>
            <p className="mt-1.5 text-sm leading-relaxed text-[var(--ink-2)]">
              Трансформер состоит из 3 слоёв, в каждом — по 4 независимых «головы внимания» (всего 12).
              Каждая голова умеет смотреть на свои позиции в прошлом: одна ищет чётные звенья в{" "}
              <code className="font-mono text-[var(--ink)]">e_cf</code>, другая — скрытую закладку на{" "}
              <code className="font-mono text-[var(--ink)]">t−24</code>.
              Нажмите на любой тумблер ниже, чтобы <strong className="font-medium text-[var(--ink)]">временно отключить</strong> эту голову и увидеть,
              рухнет ли точность сети. Если модель проседает (бейдж{" "}
              <code className="font-mono text-[var(--sig-h1)]">ВАЖНАЯ</code>) — мы нашли ключевую деталь алгоритма.
            </p>
          </div>
          <div className="rounded-[4px] border border-[var(--rule)] bg-[var(--bg-alt)]/60 p-3 font-sans text-xs text-[var(--ink-2)] lg:col-span-4">
            <div className="font-medium text-[var(--ink)]">Как проверять:</div>
            <div className="mt-1 leading-relaxed">
              Выберите <code className="font-mono">Backdoor</code> и отключите{" "}
              <code className="font-mono text-[var(--sig-h1)]">L0·H1</code> — точность на закладках рухнет на{" "}
              <strong>−13.11 п.п.</strong> А на <code className="font-mono">true_pi (H₀)</code> не сломается ни одна из 12 голов.
            </div>
          </div>
        </div>

        <div className="hardware-device overflow-hidden">
          <div className="flex flex-wrap items-center justify-between gap-4 border-b border-[var(--device-rule)] px-5 py-4">
            <div className="space-y-1">
              <div className="flex flex-wrap items-center gap-3">
                <span className="font-sans text-lg font-semibold tracking-tight text-[var(--device-ink)]">
                  Матрица переключателей 3 слоёв × 4 головы
                </span>
                <button
                  type="button"
                  onClick={() => setToggleSound((s) => !s)}
                  aria-label="Переключить звук тумблеров"
                  className="inline-flex items-center gap-1.5 rounded-[3px] border border-[var(--device-rule)] bg-[var(--device-well)] px-2.5 py-0.5 font-sans text-[11px] text-[var(--device-ink-2)] hover:text-[var(--device-ink)]"
                >
                  {toggleSound ? (
                    <Volume2 className="h-3 w-3 text-[var(--dev-signal)]" />
                  ) : (
                    <VolumeX className="h-3 w-3 text-[var(--device-ink-muted)]" />
                  )}
                  Звук: {toggleSound ? "Вкл" : "Выкл"}
                </button>
              </div>
              <div className="flex flex-wrap items-center gap-4 font-sans text-[11px] text-[var(--device-ink-muted)]">
                <span className="inline-flex items-center gap-1.5">
                  <span className="h-1.5 w-1.5 rounded-full bg-[var(--dev-led-on)]" />
                  Зелёный — голова работает
                </span>
                <span className="inline-flex items-center gap-1.5">
                  <span className="h-1.5 w-1.5 rounded-full bg-[var(--dev-led-off)]" />
                  Красный — отключена (обнулена)
                </span>
                <span>
                  Срез данных: <span className="font-mono text-[var(--device-ink)]">{ablationSubset}</span>
                </span>
              </div>
            </div>

          <div className="flex flex-col items-start gap-2 sm:items-end">
            <div className="flex flex-wrap rounded-[4px] border border-[var(--device-rule)] bg-[var(--device-well)] p-0.5">
              {ABLATION_DATASETS.map((ds) => {
                const active = ablationDataset === ds.id;
                return (
                  <button
                    key={ds.id}
                    type="button"
                    onClick={() => handleDatasetChange(ds.id)}
                    className={`rounded-[3px] border-b-[1.5px] px-2.5 py-1 font-mono text-[11px] transition-colors ${
                      active
                        ? "border-[var(--dev-signal)] bg-[var(--device-bg)] font-medium text-[var(--device-ink)]"
                        : "border-transparent text-[var(--device-ink-2)] hover:text-[var(--device-ink)]"
                    }`}
                  >
                    {ds.label}
                  </button>
                );
              })}
            </div>

            <div className="flex flex-wrap items-center gap-1.5 font-sans text-xs">
              <span className="text-[var(--device-ink-muted)]">Срез:</span>
              {activeDsConfig.subsets.map((sub) => {
                const active = ablationSubset === sub.id;
                return (
                  <button
                    key={sub.id}
                    type="button"
                    onClick={() => {
                      setAblationSubset(sub.id);
                      setGpuResult(null);
                      setGpuError(null);
                    }}
                    className={`rounded-[3px] border px-2 py-0.5 font-mono text-[10px] transition-colors ${
                      active
                        ? "border-[var(--dev-signal)]/75 bg-[#DF6244]/15 text-[var(--device-ink)]"
                        : "border-[var(--device-rule)] text-[var(--device-ink-2)] hover:text-[var(--device-ink)]"
                    }`}
                  >
                    {sub.label}
                  </button>
                );
              })}
            </div>
          </div>
        </div>

        <div className="grid lg:grid-cols-[1.34fr_0.66fr]">
          {/* Монолитная матрица 3×4 */}
          <div className="hardware-well grid grid-cols-2 gap-px border-0 border-b border-[var(--device-rule)] bg-[var(--device-rule)] sm:grid-cols-4 lg:border-r lg:border-b-0">
            {[0, 1, 2].map((layer) =>
              [0, 1, 2, 3].map((head) => {
                const key = `${layer}-${head}`;
                const row = headMap.get(key);
                const isDisabled = disabledHeads.has(key);
                const isSig = row?.mcnemar_sig_holm ?? false;
                const isFocused = focusedHead.layer === layer && focusedHead.head === head;

                return (
                  <button
                    key={key}
                    type="button"
                    data-testid={`ablation-switch-L${layer}-H${head}`}
                    onMouseEnter={() => setFocusedHead({ layer, head })}
                    onClick={() => toggleHead(layer, head)}
                    className={`group relative flex flex-col justify-between p-4 text-left transition-colors ${
                      isDisabled
                        ? "bg-[var(--device-well)]"
                        : isFocused
                          ? "bg-[var(--device-elevated)]"
                          : "bg-[var(--device-bg)] hover:bg-[var(--device-elevated)]"
                    }`}
                  >
                    <CornerReticles
                      active={isDisabled || isFocused}
                      variant={isDisabled ? "signal" : "device"}
                      offset={4}
                    />

                    <div className="flex w-full items-center justify-between gap-2">
                      <div className="flex items-center gap-2">
                        <span
                          className="h-[5px] w-[5px] rounded-full"
                          style={{
                            backgroundColor: isDisabled
                              ? "var(--dev-led-off)"
                              : "var(--dev-led-on)",
                          }}
                        />
                        <span className="font-mono text-xs font-medium tracking-tight text-[var(--device-ink)]">
                          L{layer}·H{head}
                        </span>
                      </div>

                      <span
                        className="relative inline-flex h-[18px] w-[34px] items-center rounded-[2px] border border-[var(--device-rule-strong)] bg-[var(--device-well)] p-[2px]"
                        style={{ boxShadow: "inset 0 1px 3px rgba(0,0,0,0.75)" }}
                        aria-label={isDisabled ? "Отключена" : "Активна"}
                      >
                        <span
                          className={`h-[12px] w-[14px] rounded-[1px] border-t border-white/25 transition-transform duration-150 ease-[cubic-bezier(0.22,1,0.36,1)] ${
                            isDisabled ? "translate-x-0" : "translate-x-[14px]"
                          }`}
                          style={{
                            backgroundColor: isDisabled
                              ? "var(--dev-led-off)"
                              : "var(--device-ink)",
                          }}
                        />
                      </span>
                    </div>

                    <div className="mt-5 flex items-end justify-between gap-2">
                      <div>
                        <div
                          className={`font-mono text-xs tabular-nums ${
                            isSig
                              ? "font-medium text-[var(--dev-signal)]"
                              : "text-[var(--device-ink-2)]"
                          }`}
                        >
                          {row
                            ? `Δ ${row.delta_acc_pp >= 0 ? "+" : ""}${row.delta_acc_pp.toFixed(2)} п.п.`
                            : "—"}
                        </div>
                        <div className="mt-0.5 font-mono text-[10px] tabular-nums text-[var(--device-ink-muted)]">
                          {row
                            ? `${row.delta_bits >= 0 ? "+" : ""}${row.delta_bits.toFixed(4)} b`
                            : ""}
                        </div>
                      </div>

                      {isSig && (
                        <span
                          title="Статистически значимый вклад после поправки Холма–Бонферрони"
                          className="rounded-[2px] border border-[var(--dev-signal)]/65 px-1.5 py-0.5 font-mono text-[9px] font-medium text-[var(--dev-signal)]"
                        >
                          ВАЖНАЯ
                        </span>
                      )}
                    </div>
                  </button>
                );
              })
            )}
          </div>

          {/* Правая панель телеметрии */}
          <div className="flex flex-col justify-between bg-[var(--device-bg)] p-5">
            <div className="space-y-5">
              <div className="flex items-center justify-between border-b border-[var(--device-rule)] pb-3 font-sans text-xs">
                <span className="text-[var(--device-ink-2)]">
                  {isRunningGpu
                    ? "Вычисление на GPU..."
                    : gpuResult
                      ? `Live GPU (${gpuResult.elapsed_ms.toFixed(0)} ms)`
                      : "Предпросчёт (Exp 5)"}
                </span>
                <span className="font-mono text-[11px] tabular-nums text-[var(--device-ink-2)]">
                  Откл.: {disabledHeads.size}/12
                </span>
              </div>

              <div>
                <div className="mb-2 font-sans text-xs font-medium text-[var(--device-ink-2)]">
                  {disabledHeads.size === 0
                    ? "Состояние пульта · Все 12/12 голов активны"
                    : `Конфигурация пульта · Откл.: ${Array.from(disabledHeads)
                        .map((k) => `L${k.replace("-", "·H")}`)
                        .join(", ")}`}
                </div>
                <div className="grid grid-cols-2 gap-4 border-b border-[var(--device-rule)] pb-4">
                  <div>
                    <div className="font-sans text-[11px] text-[var(--device-ink-muted)]">
                      Базовая точность
                    </div>
                    <div className="mt-1 font-mono text-[24px] leading-none font-medium tabular-nums text-[var(--device-ink)]">
                      {displayBaseAccPct.toFixed(2)}%
                    </div>
                  </div>
                  <div>
                    <div className="font-sans text-[11px] text-[var(--device-ink-muted)]">
                      {disabledHeads.size === 0 ? "Текущая Δ пульта" : "После абляции"}
                    </div>
                    <div
                      className={`mt-1 font-mono text-[24px] leading-none font-medium tabular-nums ${
                        disabledHeads.size > 0 && Math.abs(displayConfigDeltaPp) >= 0.1
                          ? "text-[var(--dev-signal)]"
                          : "text-[var(--device-ink)]"
                      }`}
                    >
                      {disabledHeads.size === 0
                        ? "0.00 п.п."
                        : `${displayAblatedAccPct.toFixed(2)}%`}
                    </div>
                  </div>
                </div>
              </div>

              <div>
                <div className="mb-1.5 font-sans text-xs font-medium text-[var(--device-ink-2)]">
                  Инспектор головы L{focusedHead.layer}·H{focusedHead.head} (срез:{" "}
                  <span className="font-mono">{ablationSubset}</span>)
                </div>
                <dl className="divide-y divide-[var(--device-rule)] text-xs">
                  <div className="flex justify-between py-1.5">
                    <dt className="text-[var(--device-ink-muted)]">Эффект отключения</dt>
                    <dd
                      className={`font-mono tabular-nums ${
                        focusedRow?.mcnemar_sig_holm
                          ? "font-medium text-[var(--dev-signal)]"
                          : "text-[var(--device-ink)]"
                      }`}
                    >
                      {focusedRow
                        ? `${focusedRow.delta_acc_pp >= 0 ? "+" : ""}${focusedRow.delta_acc_pp.toFixed(2)} п.п.`
                        : "—"}
                    </dd>
                  </div>
                  <div className="flex justify-between py-1.5">
                    <dt className="text-[var(--device-ink-muted)]">Рост битрейта Δ</dt>
                    <dd className="font-mono tabular-nums text-[var(--device-ink-2)]">
                      {focusedRow
                        ? `${focusedRow.delta_bits >= 0 ? "+" : ""}${focusedRow.delta_bits.toFixed(4)} бит`
                        : "—"}
                    </dd>
                  </div>
                  <div className="flex justify-between py-1.5">
                    <dt className="text-[var(--device-ink-muted)]">p_holm (McNemar)</dt>
                    <dd className="font-mono tabular-nums text-[var(--device-ink)]">
                      {focusedRow ? formatPVal(focusedRow.mcnemar_p_holm) : "—"}
                    </dd>
                  </div>
                  <div className="flex justify-between gap-3 py-1.5">
                    <dt className="text-[var(--device-ink-muted)]">Роль схемы</dt>
                    <dd className="text-right font-sans text-[var(--device-ink-2)]">
                      {formatHeadRoleRu(focusedRow?.head_role, focusedRow?.mcnemar_sig_holm)}
                    </dd>
                  </div>
                </dl>
              </div>

              {gpuError && (
                <div className="rounded-[3px] border border-[var(--dev-led-off)]/50 px-3 py-2 font-sans text-xs text-[var(--dev-led-off)]">
                  {gpuError}
                </div>
              )}
            </div>

            <div className="mt-5 flex flex-wrap gap-2 border-t border-[var(--device-rule)] pt-4">
              <button
                type="button"
                disabled={isRunningGpu}
                onClick={() => {
                  if (!isGpuConnected) {
                    onOpenGpuModal();
                  } else {
                    void runLiveAblation(disabledHeads, ablationDataset);
                  }
                }}
                className="flex-1 rounded-[4px] bg-[var(--device-ink)] px-3.5 py-2 font-sans text-xs font-medium text-[var(--device-bg)] transition-opacity hover:opacity-90 disabled:opacity-50"
              >
                {isGpuConnected ? "Выполнить абляцию на GPU" : "Подключить GPU"}
              </button>
              <button
                type="button"
                onClick={resetHeads}
                className="rounded-[4px] border border-[var(--device-rule-strong)] px-3 py-2 font-sans text-xs text-[var(--device-ink-2)] hover:text-[var(--device-ink)]"
              >
                Сбросить
              </button>
            </div>
          </div>
        </div>
        </div>
      </section>

      {/* БЛОК 2: КРИПТО-ОСЦИЛЛОГРАФ С ПОНЯТНЫМ ОБЪЯСНЕНИЕМ */}
      <section id="mech-backdoor" className="space-y-4 border-t border-[var(--rule)] pt-10 scroll-mt-20">
        <div className="max-w-4xl space-y-1.5">
          <h2 className="font-sans text-2xl font-semibold tracking-tight text-[var(--ink)]">
            2. Как нейросеть находит скрытую закладку в криптографическом шуме
          </h2>
          <p className="text-sm leading-relaxed text-[var(--ink-2)]">
            Мы взяли криптостойкий шум (<code className="font-mono text-[var(--ink)]">os.urandom</code>) и в 4% мест незаметно подменили цифру по секретному правилу,
            связывающему позиции <strong className="font-medium text-[var(--ink)]">24 шага назад</strong> (<code className="font-mono">t−24</code>) и{" "}
            <strong className="font-medium text-[var(--ink)]">7 шагов назад</strong> (<code className="font-mono">t−7</code>): если их сумма кратна 10, а предыдущая цифра меньше 4,
            следующая цифра вычисляется по формуле{" "}
            <code className="font-mono text-[var(--ink)]">(4·a + b + 5) mod 10</code>.
            Все 10 цифр продолжают выпадать одинаково часто, поэтому классические тесты (хи-квадрат и PPM-C) ничего не замечают — а{" "}
            <strong className="font-medium text-[var(--ink)]">дуги внимания ниже</strong> показывают, как Transformer находит обе далёкие опоры и предсказывает закладку со 100%-й точностью.
          </p>
        </div>

        <div className="hardware-device p-5 space-y-6">
        <div className="flex flex-wrap items-center justify-between gap-4 border-b border-[var(--device-rule)] pb-4">
          <div>
            <h3 className="font-sans text-lg font-semibold tracking-tight text-[var(--device-ink)]">
              Осциллограф закладки: куда смотрит голова {cryptoAttn.focus_head_label}
            </h3>
            <p className="mt-1 text-xs text-[var(--device-ink-2)]">
              Сработало условие:{" "}
              <code className="font-mono text-[var(--device-ink)]">
                (d[t-24] + d[t-7]) mod 10 == 0 и d[t-1] &lt; 4
              </code>{" "}
              →{" "}
              <code className="font-mono text-[var(--dev-signal)]">
                d[t] = (4·a + b + 5) mod 10
              </code>
              {currentTrig && (
                <span className="ml-2 font-mono text-[11px] text-[var(--device-ink-muted)]">
                  (индекс t={currentTrig.t}: a={currentTrig.a}, b={currentTrig.b}, c={currentTrig.c} →{" "}
                  {currentTrig.target})
                </span>
              )}
            </p>
          </div>

          <button
            type="button"
            data-testid="next-trigger-btn"
            onClick={() => setTriggerCursor((n) => (n + 1) % Math.max(1, triggers.length))}
            className="rounded-[4px] border border-[var(--device-rule-strong)] bg-[var(--device-well)] px-3.5 py-2 font-sans text-xs font-medium text-[var(--device-ink)] transition-colors hover:border-[var(--dev-signal)]"
          >
            Следующий триггер ({(triggerCursor % Math.max(1, triggers.length)) + 1}/
            {triggers.length}) →
          </button>
        </div>

        {/* Утопленный экран дуг внимания */}
        <div className="hardware-well overflow-x-auto rounded-[4px] p-4">
          <div className="mb-2 flex flex-wrap items-center justify-between gap-3 text-xs">
            <span className="font-sans text-[var(--device-ink-2)]">
              Фокус внимания головы{" "}
              <strong className="font-mono text-[var(--device-ink)]">
                {cryptoAttn.focus_head_label}
              </strong>
              :
            </span>
            <div className="flex flex-wrap items-center gap-4 font-mono text-[11px]">
              <span className="flex items-center gap-1.5 text-[var(--dev-signal)]">
                <span className="h-0.5 w-3 bg-[var(--dev-signal)]" />
                lag t−24 ({(cryptoAttn.trigger_lag24_attn * 100).toFixed(2)}%)
              </span>
              <span className="flex items-center gap-1.5 text-[var(--dev-ochre)]">
                <span className="h-0.5 w-3 bg-[var(--dev-ochre)]" />
                lag t−7 ({(cryptoAttn.trigger_lag7_attn * 100).toFixed(2)}%)
              </span>
              <span className="flex items-center gap-1.5 text-[var(--device-ink-2)]">
                <span className="h-2 w-2 border border-[var(--device-rule-strong)]" />
                условие t−1 (&lt;4)
              </span>
            </div>
          </div>

          <svg
            ref={cryptoSvgRef}
            viewBox={`0 0 ${winDigits.length * 34} 134`}
            className="h-[134px] w-full min-w-[740px]"
            role="img"
            aria-label="Крипто-осциллограф внимания по лагам t-24, t-7 и условию t-1"
          >
            {currentTrig &&
              winDigits.map((_, idx) => {
                const absIdx = winStart + idx;
                const targetVisIdx = currentTrig.t - winStart;
                const xTarget = targetVisIdx * 34 + 17;
                const xSrc = idx * 34 + 17;
                if (absIdx === currentTrig.lag24_idx) {
                  const mid = (xSrc + xTarget) / 2;
                  return (
                    <path
                      key="arc-24"
                      data-crypto-arc="24"
                      d={`M ${xSrc} 78 Q ${mid} 6 ${xTarget} 78`}
                      fill="none"
                      stroke="#DF6244"
                      strokeWidth={2.2}
                    />
                  );
                }
                if (absIdx === currentTrig.lag7_idx) {
                  const mid = (xSrc + xTarget) / 2;
                  return (
                    <path
                      key="arc-7"
                      data-crypto-arc="7"
                      d={`M ${xSrc} 78 Q ${mid} 34 ${xTarget} 78`}
                      fill="none"
                      stroke="#D4A148"
                      strokeWidth={1.8}
                    />
                  );
                }
                return null;
              })}

            {winDigits.map((d, idx) => {
              const absIdx = winStart + idx;
              const isTarget = currentTrig ? absIdx === currentTrig.t : false;
              const isLag24 = currentTrig ? absIdx === currentTrig.lag24_idx : false;
              const isLag7 = currentTrig ? absIdx === currentTrig.lag7_idx : false;
              const isLag1 = currentTrig ? absIdx === currentTrig.lag1_idx : false;
              const isOtherTrig = !isTarget && winMask[idx] === 1;
              const x = idx * 34 + 2;

              const strokeColor =
                isTarget || isLag24
                  ? "#DF6244"
                  : isLag7
                    ? "#D4A148"
                    : isLag1
                      ? "#EFE9DE"
                      : isOtherTrig
                        ? "#DF6244"
                        : "rgba(239,233,222,0.14)";
              const fillColor = isTarget
                ? "#DF6244"
                : isLag24
                  ? "rgba(223,98,68,0.18)"
                  : isLag7
                    ? "rgba(212,161,72,0.18)"
                    : isLag1
                      ? "rgba(239,233,222,0.10)"
                      : "#1B1A18";

              return (
                <g
                  key={absIdx}
                  data-crypto-node={isTarget || isLag24 || isLag7 || isLag1 ? "active" : "idle"}
                  style={{ transformOrigin: `${x + 15}px 97px` }}
                >
                  <rect
                    x={x}
                    y={80}
                    width={30}
                    height={34}
                    rx={3}
                    fill={fillColor}
                    stroke={strokeColor}
                    strokeWidth={isTarget || isLag24 || isLag7 || isLag1 ? 1.4 : 1}
                  />
                  <text
                    x={x + 15}
                    y={101}
                    textAnchor="middle"
                    className="font-mono text-xs"
                    fill={isTarget ? "#FAF9F5" : "#EFE9DE"}
                  >
                    {d}
                  </text>
                  {(isTarget || isLag24 || isLag7 || isLag1) && (
                    <text
                      x={x + 15}
                      y={128}
                      textAnchor="middle"
                      className="font-mono text-[9px]"
                      fill={isLag7 ? "#D4A148" : isLag1 ? "#B4ABA0" : "#DF6244"}
                    >
                      {isTarget ? "t" : isLag24 ? "t-24" : isLag7 ? "t-7" : "t-1"}
                    </text>
                  )}
                </g>
              );
            })}
          </svg>
        </div>

        {/* 4 детектора с достаточным воздухом */}
        <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4">
          {cryptoDetectors.map((det) => {
            const isWinner = det.model === "DigitTransformer";
            const label = det.model === "Uniform" ? "Классика (χ² / Uniform)" : det.model;
            return (
              <div
                key={det.model}
                className={`hardware-well rounded-[4px] p-4 ${
                  isWinner ? "border-t-2 border-t-[var(--dev-signal)]" : ""
                }`}
              >
                <div className="flex items-center justify-between gap-2 text-xs">
                  <span className="font-sans font-medium text-[var(--device-ink)]">{label}</span>
                  <span className="font-mono text-[11px] text-[var(--device-ink-muted)]">
                    {det.targeted_z_score !== null
                      ? `Z=${det.targeted_z_score >= 0 ? "+" : ""}${det.targeted_z_score.toFixed(1)}σ`
                      : `Z=${det.z_score.toFixed(1)}σ`}
                  </span>
                </div>
                <div className="mt-4 flex items-baseline justify-between gap-3 font-mono tabular-nums">
                  <div>
                    <div className="font-sans text-[11px] text-[var(--device-ink-muted)]">
                      Targeted Acc
                    </div>
                    <div
                      className={`mt-0.5 text-xl font-medium ${
                        isWinner ? "text-[var(--dev-signal)]" : "text-[var(--device-ink)]"
                      }`}
                    >
                      {((det.targeted_acc ?? det.overall_acc) * 100).toFixed(2)}%
                    </div>
                  </div>
                  <div className="text-right">
                    <div className="font-sans text-[11px] text-[var(--device-ink-muted)]">
                      Overall
                    </div>
                    <div className="mt-0.5 text-sm text-[var(--device-ink-2)]">
                      {(det.overall_acc * 100).toFixed(2)}%
                    </div>
                  </div>
                </div>
              </div>
            );
          })}
        </div>

        {/* Профиль внимания внутри прибора */}
        <div>
          <div className="mb-2 font-sans text-xs text-[var(--device-ink-2)]">
            Профиль внимания головы {cryptoAttn.focus_head_label} по лагам (n=
            {cryptoAttn.trigger_samples_averaged} окон)
          </div>
          <PlotlyChart
            theme="dark"
            height={250}
            data={[
              {
                x: cryptoAttn.lags,
                y: cryptoAttn.trigger_mean_attn.map((v) => v * 100),
                type: "bar",
                name: "При триггере (mask=1)",
                marker: { color: "#DF6244" },
              },
              {
                x: cryptoAttn.lags,
                y: cryptoAttn.nontrigger_mean_attn.map((v) => v * 100),
                type: "scatter",
                mode: "lines",
                name: "Фоновый шум (mask=0)",
                line: { color: "#5E9EA8", width: 1.5 },
              },
            ]}
              layout={{
                margin: { l: 48, r: 16, t: 16, b: 44 },
                xaxis: { title: { text: "Лаг относительно целевой позиции t" } },
                yaxis: { title: { text: "Вес внимания (%)" } },
                legend: { orientation: "h", y: 1.15 },
              }}
            />
          </div>
        </div>
      </section>

      {/* БЛОК 3: КАРТА ЭМБЕДДИНГОВ 2D PCA И ЛИНЕЙНОЕ ЗОНДИРОВАНИЕ */}
      <section id="mech-pca-probe" className="grid grid-cols-1 gap-10 border-t border-[var(--rule)] pt-10 lg:grid-cols-2 scroll-mt-20">
        <div className="space-y-4">
          <div className="flex flex-wrap items-start justify-between gap-3 border-b border-[var(--rule)] pb-3">
            <div>
              <h2 className="font-sans text-xl font-semibold tracking-tight text-[var(--ink)]">
                3а. Карта цифр 0..9 внутри сети («арифметические часы»)
              </h2>
              <p className="mt-1 text-xs leading-relaxed text-[var(--ink-2)]">
                Каждой цифре в модели соответствует числовой вектор (эмбеддинг). После 5-сидовой калибровки
                и поправки Холма статистически значимое кольцо подтверждается на{" "}
                <code className="font-mono text-[var(--ink)]">1/999983</code> (p_holm = 0.0006), на{" "}
                <code className="font-mono text-[var(--ink)]">champernowne</code> и{" "}
                <code className="font-mono text-[var(--ink)]">e_cf</code> заметны лишь номинальные сдвиги
                (p_raw &lt; 0.03), а на <code className="font-mono text-[var(--ink)]">true_pi</code> точки случайны.
              </p>
              <div className="mt-1 font-sans text-[11px] text-[var(--ink-muted)]">
                Перестановочный тест (10,000 проверок) · d_model = {embEntry.d_model}
              </div>
            </div>

            <select
              aria-label="Выбор модели для PCA"
              value={embKey}
              onChange={(e) => setEmbKey(e.target.value)}
              className="desk-select"
            >
              {EMB_OPTIONS.map((o) => (
                <option key={o.key} value={o.key}>
                  {o.label}
                </option>
              ))}
            </select>
          </div>

          <PlotlyChart
            theme={theme}
            height={300}
            data={[
              {
                x: embEntry.coords.slice(0, 10).map((p) => p[0]),
                y: embEntry.coords.slice(0, 10).map((p) => p[1]),
                text: Array.from({ length: 10 }, (_, i) => String(i)),
                mode: "text+lines+markers",
                type: "scatter",
                name: embKey,
                textposition: "top center",
                line: { color: c.h1, width: 1.2, dash: "dot" },
                marker: { color: c.h1, size: 8 },
                textfont: { color: c.text, size: 11, family: "JetBrains Mono" },
              },
              ...(embKey !== "true_pi"
                ? [
                    {
                      x: embPi.coords.slice(0, 10).map((p) => p[0]),
                      y: embPi.coords.slice(0, 10).map((p) => p[1]),
                      text: Array.from({ length: 10 }, (_, i) => String(i)),
                      mode: "markers" as const,
                      type: "scatter" as const,
                      name: "true_pi (H₀)",
                      marker: { color: c.h0, size: 6, symbol: "diamond" },
                    },
                  ]
                : []),
            ]}
            layout={{
              margin: { l: 42, r: 16, t: 16, b: 42 },
              xaxis: { title: { text: "PC1" } },
              yaxis: { title: { text: "PC2" } },
              legend: { orientation: "h", y: 1.14 },
            }}
          />

          <div className="grid grid-cols-3 divide-x divide-[var(--rule)] border-t border-[var(--rule)] pt-3 text-xs">
            <div>
              <div className="font-sans text-[11px] text-[var(--ink-muted)]">Дисперсия PC1–PC2</div>
              <div className="font-mono tabular-nums text-[var(--ink)]">
                {(embEntry.explained_variance_pc1_pc2 * 100).toFixed(1)}%
              </div>
            </div>
            <div className="pl-3">
              <div className="font-sans text-[11px] text-[var(--ink-muted)]">Соседний cos 0..8</div>
              <div className="font-mono tabular-nums text-[var(--ink)]">
                {embEntry.adjacent_cosine_0_to_8.toFixed(3)}
              </div>
            </div>
            <div className="pl-3">
              <div className="font-sans text-[11px] text-[var(--ink-muted)]">Перест. p-value</div>
              <div className="font-mono tabular-nums text-[var(--sig-h1)]">
                {embEntry.adj_0_to_8_perm_p.toFixed(4)}
              </div>
            </div>
          </div>
        </div>

        <div className="space-y-4">
          <div className="border-b border-[var(--rule)] pb-3">
            <h2 className="font-sans text-xl font-semibold tracking-tight text-[var(--ink)]">
              3б. Линейное зондирование памяти (GRU против Transformer)
            </h2>
            <p className="mt-1 text-xs leading-relaxed text-[var(--ink-2)]">
              Проверяем, какие скрытые понятия нейросеть научилась хранить внутри своих слоёв: сравниваем{" "}
              <strong className="font-medium text-[var(--ink)]">обученную сеть</strong> с точно такой же{" "}
              <strong className="font-medium text-[var(--ink)]">необученной (контроль)</strong>.
              Простые фазы <code className="font-mono text-[var(--ink)]">e_cf_phase</code> и{" "}
              <code className="font-mono text-[var(--ink)]">rat97_phase</code> разделимы уже по входному{" "}
              <code className="font-mono text-[var(--ink)]">RawOneHot</code> (100%), поэтому важны позиция{" "}
              <code className="font-mono text-[var(--ink)]">champ_pos</code> (86.93% у GRU) и перенос{" "}
              <code className="font-mono text-[var(--ink)]">champ_carry</code> (98.44% Balanced Acc).
            </p>
          </div>

          <PlotlyChart
            theme={theme}
            height={335}
            data={[
              {
                x: probingRows
                  .filter((r) => r.state === "Trained")
                  .map((r) => `${r.task} (${r.model.replace("Digit", "")})`),
                y: probingRows
                  .filter((r) => r.state === "Trained")
                  .map((r) => r.balanced_acc * 100),
                type: "bar",
                name: "Обученная модель",
                marker: { color: c.h1 },
              },
              {
                x: probingRows
                  .filter((r) => r.state === "Untrained")
                  .map((r) => `${r.task} (${r.model.replace("Digit", "")})`),
                y: probingRows
                  .filter((r) => r.state === "Untrained")
                  .map((r) => r.balanced_acc * 100),
                type: "bar",
                name: "До обучения (контроль)",
                marker: { color: c.h0 },
              },
            ]}
            layout={{
              barmode: "group",
              margin: { l: 48, r: 16, t: 16, b: 120 },
              xaxis: { automargin: true, tickangle: -28 },
              yaxis: { title: { text: "Balanced Accuracy (%)" }, range: [0, 108] },
              legend: { orientation: "h", y: 1.12 },
            }}
          />
        </div>
      </section>

      <div id="mech-xray" className="scroll-mt-20">
        <TransformerXRayPanel
          data={data}
          theme={theme}
          isGpuConnected={isGpuConnected}
          onOpenGpuModal={onOpenGpuModal}
          onInspectXrayGpu={onInspectXrayGpu}
        />
      </div>
    </div>
  );
}
