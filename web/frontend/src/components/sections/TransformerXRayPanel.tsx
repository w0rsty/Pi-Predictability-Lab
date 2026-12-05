import { useEffect, useMemo, useRef, useState } from "react";
import { Pause, Play, RotateCcw } from "lucide-react";
import type {
  LabData,
  MechInterpXRayEntry,
  ThemeMode,
} from "../../types/lab";
import { animateFlipGrid, animateStaggerReveal } from "../../utils/animeMotion";
import { getPlotlyColors } from "../../utils/plotlyTheme";
import { PlotlyChart } from "../ui/PlotlyChart";

type AttributionMode = "grad_saliency" | "attn_rollout" | "head_attn";

type XRayDatasetId =
  | "true_pi"
  | "e_cf"
  | "champernowne"
  | "rational_1_97"
  | "rational_1_999983"
  | "csprng_backdoor";

export interface TransformerXRayPanelProps {
  data: LabData;
  theme: ThemeMode;
  isGpuConnected: boolean;
  onOpenGpuModal: () => void;
  onInspectXrayGpu?: (payload: {
    dataset: XRayDatasetId;
    sample_idx?: number | null;
    find_next_trigger?: boolean;
    traj_steps?: number;
    focus_layer?: number | null;
    focus_head?: number | null;
  }) => Promise<MechInterpXRayEntry>;
}

const PRESET_DATASET_MAP: Record<string, XRayDatasetId> = {
  csprng_backdoor_trigger: "csprng_backdoor",
  csprng_backdoor_noise: "csprng_backdoor",
  champernowne_carry: "champernowne",
  e_cf: "e_cf",
  rational_1_97: "rational_1_97",
  rational_1_999983: "rational_1_999983",
  true_pi: "true_pi",
};

export function TransformerXRayPanel({
  data,
  theme,
  isGpuConnected,
  onOpenGpuModal,
  onInspectXrayGpu,
}: TransformerXRayPanelProps) {
  const c = useMemo(() => getPlotlyColors(theme), [theme]);
  const presetBundle = data.exp5_mech_interp.xray_presets;
  const presetOrder = presetBundle?.order ?? [];

  const [selectedId, setSelectedId] = useState<string>(
    presetOrder[0] ?? "csprng_backdoor_trigger"
  );
  const [liveEntry, setLiveEntry] = useState<MechInterpXRayEntry | null>(null);
  const [liveLoading, setLiveLoading] = useState(false);
  const [liveError, setLiveError] = useState<string | null>(null);
  const xrayReqIdRef = useRef(0);

  const [attrMode, setAttrMode] = useState<AttributionMode>("grad_saliency");
  const [attrView, setAttrView] = useState<"strip" | "matrix">("strip");
  const [hoveredPos, setHoveredPos] = useState<number | null>(null);
  const [focusLayer, setFocusLayer] = useState<number>(0);
  const [focusHead, setFocusHead] = useState<number | null>(null);

  const [trajSource, setTrajSource] = useState<"trained" | "untrained">("trained");
  const [trajCursor, setTrajCursor] = useState<number>(0);
  const [isPlaying, setIsPlaying] = useState<boolean>(false);
  const lensStagesRef = useRef<HTMLDivElement>(null);
  const attrStripRef = useRef<HTMLDivElement>(null);

  const staticEntry = presetBundle?.presets?.[selectedId] ?? null;
  const activeEntry = liveEntry ?? staticEntry;

  useEffect(() => {
    const container = lensStagesRef.current;
    if (!container) return;
    const cards = Array.from(container.querySelectorAll("[data-lens-stage]"));
    return animateFlipGrid(cards, 55);
  }, [selectedId, activeEntry?.sample_idx]);

  useEffect(() => {
    if (attrView !== "strip") return;
    const container = attrStripRef.current;
    if (!container) return;
    const tokens = Array.from(container.querySelectorAll("[data-attr-token]"));
    return animateStaggerReveal(tokens, {
      delayStep: 10,
      duration: 360,
      offsetY: 16,
      scaleFrom: 0.65,
      rotateFrom: -8,
      ease: "outBack",
    });
  }, [selectedId, activeEntry?.sample_idx, attrMode, attrView]);

  const activeDataset =
    (activeEntry?.dataset as XRayDatasetId | undefined) ??
    PRESET_DATASET_MAP[selectedId] ??
    "csprng_backdoor";

  const activeTraj =
    trajSource === "untrained" && activeEntry?.untrained_comparison
      ? activeEntry.untrained_comparison.trajectory_pca
      : activeEntry?.trajectory_pca;
  const totalSteps = activeTraj?.points.length ?? 0;

  useEffect(() => {
    setTrajCursor(Math.max(0, Math.min(24, totalSteps - 1)));
    setIsPlaying(false);
    setHoveredPos(null);
  }, [selectedId, activeEntry?.sample_idx, totalSteps]);

  useEffect(() => {
    if (!isPlaying || totalSteps <= 1) return;
    const timer = window.setInterval(() => {
      setTrajCursor((prev) => (prev + 1 >= totalSteps ? 0 : prev + 1));
    }, 130);
    return () => window.clearInterval(timer);
  }, [isPlaying, totalSteps]);

  const runLiveInspect = async (opts: {
    sample_idx?: number | null;
    find_next_trigger?: boolean;
    layer?: number | null;
    head?: number | null;
  }) => {
    if (!isGpuConnected || !onInspectXrayGpu) {
      onOpenGpuModal();
      return;
    }
    const reqId = ++xrayReqIdRef.current;
    setLiveLoading(true);
    setLiveError(null);
    try {
      const ds = activeDataset;
      const steps = ds === "rational_1_97" ? 104 : ds === "e_cf" ? 60 : 72;
      const res = await onInspectXrayGpu({
        dataset: ds,
        sample_idx: opts.sample_idx ?? activeEntry?.sample_idx ?? null,
        find_next_trigger: Boolean(opts.find_next_trigger),
        traj_steps: steps,
        focus_layer: opts.layer !== undefined ? opts.layer : focusLayer,
        focus_head: opts.head !== undefined ? opts.head : focusHead,
      });
      if (reqId !== xrayReqIdRef.current) return;
      setLiveEntry(res);
    } catch (err) {
      if (reqId !== xrayReqIdRef.current) return;
      setLiveError(err instanceof Error ? err.message : "Ошибка GPU X-Ray");
    } finally {
      if (reqId === xrayReqIdRef.current) {
        setLiveLoading(false);
      }
    }
  };

  const handleSelectPreset = (id: string) => {
    xrayReqIdRef.current += 1;
    setSelectedId(id);
    setLiveEntry(null);
    setLiveError(null);
    setLiveLoading(false);
    setFocusHead(null);
  };

  const attrWeights = useMemo(() => {
    if (!activeEntry) return [];
    const a = activeEntry.attribution;
    if (attrMode === "attn_rollout") return a.attn_rollout;
    if (attrMode === "head_attn") return a.head_attn;
    return a.grad_saliency;
  }, [activeEntry, attrMode]);

  const maxAttrWeight = useMemo(() => {
    if (attrWeights.length === 0) return 1e-6;
    return Math.max(...attrWeights, 1e-6);
  }, [attrWeights]);

  const topLags = useMemo(() => {
    if (!activeEntry) return [];
    const a = activeEntry.attribution;
    if (attrMode === "attn_rollout") return a.top_rollout_lags;
    if (attrMode === "head_attn") return a.top_head_lags;
    return a.top_saliency_lags;
  }, [activeEntry, attrMode]);

  if (!activeEntry || presetOrder.length === 0) {
    return null;
  }

  const lens = activeEntry.logit_lens;
  const attr = activeEntry.attribution;
  const untrainedCmp = activeEntry.untrained_comparison ?? null;
  const traj = activeTraj ?? activeEntry.trajectory_pca;
  const points = traj.points;
  const clampedCursor = Math.min(trajCursor, Math.max(0, points.length - 1));
  const currentPoint = points[clampedCursor];
  const passedPoints = points.slice(0, clampedCursor + 1);

  const digitLabels = Array.from({ length: lens.radix }, (_, i) =>
    lens.radix === 11 && i === 10 ? "sep" : String(i)
  );
  const heatZ = lens.stages.map((st) => st.probs.map((p) => Number((p * 100).toFixed(1))));
  const stageLabels = lens.stages.map((st) => st.label);

  const inspectPos =
    hoveredPos !== null && hoveredPos >= 0 && hoveredPos < attr.digits.length
      ? hoveredPos
      : topLags[0]?.pos ?? attr.digits.length - 1;

  return (
    <section className="space-y-6 border-t border-[var(--rule)] pt-10">
      <div className="flex flex-wrap items-start justify-between gap-4 border-b border-[var(--rule)] pb-4">
        <div>
          <span className="desk-kicker text-[var(--sig-h1)]">
            Послойный рентген Трансформера (Logit Lens · Атрибуция · 3D-траектория)
          </span>
          <h2 className="mt-1 font-sans text-xl font-semibold tracking-tight text-[var(--ink)]">
            Как решение рождается от слоя к слою и движется в пространстве состояний
          </h2>
          <p className="mt-1 max-w-3xl text-xs leading-relaxed text-[var(--ink-2)]">
            Все графики ниже посчитаны по реальным весам обученных{" "}
            <code className="font-mono text-[var(--ink)]">DigitTransformer</code> из{" "}
            <code className="font-mono text-[var(--ink)]">runs/</code> на тестовом сплите (90%–100%).
            Для <code className="font-mono text-[var(--ink)]">true_pi</code> и фона CSPRNG честно
            видно отсутствие сигнала (H ≈ 3.32 бит).
          </p>
        </div>

        <div className="font-mono text-[11px] text-[var(--ink-muted)]">
          {liveEntry
            ? `LIVE GPU · окно #${activeEntry.sample_idx} · ${activeEntry.elapsed_ms ?? 0} мс`
            : `STATIC CACHE · окно #${activeEntry.sample_idx} · L=${activeEntry.window_size}`}
        </div>
      </div>

      {/* Выбор примера и live-управление */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap gap-1.5">
          {presetOrder.map((pid) => {
            const item = presetBundle!.presets[pid];
            const isActivePreset = pid === selectedId;
            return (
              <button
                key={pid}
                type="button"
                onClick={() => handleSelectPreset(pid)}
                className={`rounded-[3px] border px-2.5 py-1.5 font-sans text-xs transition-colors ${
                  isActivePreset
                    ? "border-[var(--sig-h1)] bg-[var(--sig-h1)]/10 font-medium text-[var(--ink)]"
                    : "border-[var(--rule)] bg-transparent text-[var(--ink-2)] hover:border-[var(--rule-strong)] hover:text-[var(--ink)]"
                }`}
                title={item.note ?? item.label}
              >
                {item.label ?? pid}
              </button>
            );
          })}
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            disabled={liveLoading}
            onClick={() =>
              void runLiveInspect({
                sample_idx: Math.max(0, activeEntry.sample_idx - 1),
              })
            }
            className="rounded-[3px] border border-[var(--rule-strong)] px-2.5 py-1 font-mono text-[11px] text-[var(--ink-2)] hover:text-[var(--ink)] disabled:opacity-40"
          >
            ← −1 шаг
          </button>
          <button
            type="button"
            disabled={liveLoading}
            onClick={() =>
              void runLiveInspect({
                sample_idx: activeEntry.sample_idx + 1,
              })
            }
            className="rounded-[3px] border border-[var(--rule-strong)] px-2.5 py-1 font-mono text-[11px] text-[var(--ink-2)] hover:text-[var(--ink)] disabled:opacity-40"
          >
            +1 шаг →
          </button>
          {activeDataset === "csprng_backdoor" && (
            <button
              type="button"
              disabled={liveLoading}
              onClick={() => void runLiveInspect({ find_next_trigger: true })}
              className="rounded-[3px] border border-[var(--sig-h1)]/60 px-2.5 py-1 font-mono text-[11px] text-[var(--sig-h1)] hover:bg-[var(--sig-h1)]/10 disabled:opacity-40"
            >
              {isGpuConnected ? "След. триггер (GPU)" : "Триггер на GPU"}
            </button>
          )}
        </div>
      </div>

      {activeEntry.note && (
        <div className="border-l-2 border-[var(--sig-h1)] pl-3 text-xs leading-relaxed text-[var(--ink-2)]">
          <strong className="font-medium text-[var(--ink)]">Наблюдение:</strong>{" "}
          {activeEntry.note}
          {liveError && <span className="ml-2 text-[var(--sig-h1)]">({liveError})</span>}
        </div>
      )}

      {/* ВИДЖЕТ 1: LOGIT LENS */}
      <div className="grid grid-cols-1 gap-8 border-t border-[var(--rule)] pt-6 lg:grid-cols-12">
        <div className="space-y-3 lg:col-span-7">
          <div className="flex flex-wrap items-baseline justify-between gap-2">
            <h3 className="font-sans text-lg font-semibold tracking-tight text-[var(--ink)]">
              1. Logit Lens: эволюция вероятностей по слоям
            </h3>
            <span className="font-mono text-xs text-[var(--ink-2)]">
              Истинный следующий токен:{" "}
              <strong className="text-[var(--sig-h1)]">
                {activeEntry.target_digit === 10 && lens.radix === 11
                  ? "sep"
                  : activeEntry.target_digit}
              </strong>
            </span>
          </div>

          <PlotlyChart
            theme={theme}
            height={250}
            data={[
              {
                z: heatZ,
                x: digitLabels,
                y: stageLabels,
                type: "heatmap",
                colorscale:
                  theme === "dark"
                    ? [
                        [0, "#181715"],
                        [0.35, "#3E3228"],
                        [1, "#E06D4F"],
                      ]
                    : [
                        [0, "#FAF8F3"],
                        [0.35, "#E8D4B4"],
                        [1, "#C44D34"],
                      ],
                zmin: 0,
                zmax: 100,
                colorbar: { title: { text: "P (%)" }, thickness: 12 },
                hovertemplate: "%{y} · цифра %{x}: %{z:.1f}%<extra></extra>",
              },
            ]}
            layout={{
              margin: { l: 155, r: 45, t: 12, b: 36 },
              xaxis: { title: { text: "Кандидат следующей цифры" }, type: "category" },
              yaxis: { autorange: "reversed" },
            }}
          />
        </div>

        <div className="flex flex-col justify-between space-y-4 lg:col-span-5">
          <div>
            <h3 className="font-sans text-lg font-semibold tracking-tight text-[var(--ink)]">
              Падение энтропии H по глубине сети
            </h3>
            <p className="mt-1 text-xs text-[var(--ink-2)]">
              На <code className="font-mono text-[var(--ink)]">Embed</code> из-за weight tying
              проекция повторяет последний токен входа. Настоящее вычисление правила начинается с{" "}
              <code className="font-mono text-[var(--ink)]">Layer 1 → Layer 3</code>.
            </p>
          </div>

          <PlotlyChart
            theme={theme}
            height={175}
            data={[
              {
                x: stageLabels,
                y: lens.stages.map((s) => s.entropy_bits),
                type: "scatter",
                mode: "lines+markers",
                name: "Обученная модель",
                line: { color: c.h1, width: 2 },
                marker: { size: 7, color: c.h1 },
              },
              ...(untrainedCmp && untrainedCmp.logit_lens_entropy.length === stageLabels.length
                ? [
                    {
                      x: stageLabels,
                      y: untrainedCmp.logit_lens_entropy,
                      type: "scatter" as const,
                      mode: "lines+markers" as const,
                      name: "До обучения (контроль)",
                      line: { color: c.h0, width: 1.5, dash: "dot" as const },
                      marker: { size: 5, color: c.h0 },
                    },
                  ]
                : []),
              {
                x: stageLabels,
                y: lens.stages.map((s) => (s.target_prob ?? 0) * Math.log2(lens.radix)),
                type: "bar",
                name: "Уверенность в цели",
                opacity: 0.22,
                marker: { color: c.h0 },
              },
            ]}
            layout={{
              margin: { l: 44, r: 12, t: 16, b: 38 },
              yaxis: {
                title: { text: "Бит" },
                range: [0, Number((Math.log2(lens.radix) + 0.35).toFixed(2))],
              },
              legend: { orientation: "h", y: 1.24, font: { size: 10 } },
            }}
          />

          <div ref={lensStagesRef} className="grid grid-cols-2 gap-2 sm:grid-cols-4">
            {lens.stages.map((st) => {
              const hit = st.top1_digit === activeEntry.target_digit;
              const predTok = st.top1_digit === 10 && lens.radix === 11 ? "sep" : st.top1_digit;
              return (
                <div
                  key={st.id}
                  data-lens-stage
                  className="rounded-[3px] border border-[var(--rule)] px-2.5 py-2 text-xs"
                >
                  <div className="truncate font-sans text-[10px] text-[var(--ink-muted)]">
                    {st.label}
                  </div>
                  <div className="mt-1 flex items-baseline justify-between font-mono tabular-nums">
                    <span className={hit ? "font-semibold text-[var(--sig-h1)]" : "text-[var(--ink)]"}>
                      → {predTok}
                    </span>
                    <span className="text-[11px] text-[var(--ink-2)]">
                      {(st.top1_prob * 100).toFixed(0)}%
                    </span>
                  </div>
                  <div className="mt-0.5 font-mono text-[10px] text-[var(--ink-muted)]">
                    H={st.entropy_bits.toFixed(2)}b
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      </div>

      {/* ВИДЖЕТ 2: ПОДСВЕТКА ВЛИЯНИЯ ТОКЕНОВ */}
      <div className="space-y-4 border-t border-[var(--rule)] pt-6">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h3 className="font-sans text-lg font-semibold tracking-tight text-[var(--ink)]">
              2. Подсветка влияния токенов в окне (L = {attr.window_size})
            </h3>
            <p className="mt-0.5 text-xs text-[var(--ink-2)]">
              Сравнение реального вклада позиций:{" "}
              <strong className="font-medium text-[var(--ink)]">Input-Grad Saliency</strong> (‖∇logit‖)
              и <strong className="font-medium text-[var(--ink)]">Attention Rollout</strong>.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-1.5">
            {(
              [
                ["grad_saliency", "Grad × Emb (Saliency)"],
                ["attn_rollout", "Attention Rollout"],
                ["head_attn", `Голова ${attr.head_label}`],
              ] as Array<[AttributionMode, string]>
            ).map(([mId, mLabel]) => (
              <button
                key={mId}
                type="button"
                onClick={() => setAttrMode(mId)}
                className={`rounded-[3px] border px-2.5 py-1 font-sans text-xs transition-colors ${
                  attrMode === mId
                    ? "border-[var(--ink)] bg-[var(--ink)] text-[var(--bg)]"
                    : "border-[var(--rule-strong)] text-[var(--ink-2)] hover:text-[var(--ink)]"
                }`}
              >
                {mLabel}
              </button>
            ))}

            {isGpuConnected && (
              <>
                <select
                  aria-label="Слой внимания"
                  value={focusLayer}
                  onChange={(e) => {
                    const l = Number(e.target.value);
                    setFocusLayer(l);
                    void runLiveInspect({ layer: l, head: focusHead });
                  }}
                  className="desk-select text-xs"
                >
                  {Array.from({ length: attr.n_layers ?? 3 }, (_, i) => (
                    <option key={i} value={i}>
                      Слой {i}
                    </option>
                  ))}
                </select>
                <select
                  aria-label="Голова внимания"
                  value={focusHead ?? attr.focus_head}
                  onChange={(e) => {
                    const h = Number(e.target.value);
                    setFocusHead(h);
                    void runLiveInspect({ layer: focusLayer, head: h });
                  }}
                  className="desk-select text-xs"
                >
                  {Array.from({ length: attr.n_heads ?? 4 }, (_, i) => (
                    <option key={i} value={i}>
                      Голова H{i}
                    </option>
                  ))}
                </select>
              </>
            )}

            {attr.head_matrix && attr.head_matrix.length > 0 && (
              <div className="ml-1 flex rounded-[3px] border border-[var(--rule-strong)] p-0.5 text-xs">
                <button
                  type="button"
                  onClick={() => setAttrView("strip")}
                  className={`rounded-[2px] px-2 py-0.5 ${
                    attrView === "strip"
                      ? "bg-[var(--ink)] text-[var(--bg)]"
                      : "text-[var(--ink-2)] hover:text-[var(--ink)]"
                  }`}
                >
                  Лента
                </button>
                <button
                  type="button"
                  onClick={() => setAttrView("matrix")}
                  className={`rounded-[2px] px-2 py-0.5 ${
                    attrView === "matrix"
                      ? "bg-[var(--ink)] text-[var(--bg)]"
                      : "text-[var(--ink-2)] hover:text-[var(--ink)]"
                  }`}
                >
                  Матрица Q×K
                </button>
              </div>
            )}
          </div>
        </div>

        {/* Честный индикатор наличия сигнала */}
        <div
          className={`flex flex-wrap items-center justify-between gap-3 rounded-[4px] border px-3.5 py-2.5 text-xs ${
            attr.signal_present
              ? "border-[var(--sig-h1)]/45 bg-[var(--sig-h1)]/5 text-[var(--ink)]"
              : "border-[var(--rule-strong)] bg-[var(--bg-alt)] text-[var(--ink-2)]"
          }`}
        >
          <div>
            {attr.signal_present ? (
              <span>
                <strong className="font-medium text-[var(--sig-h1)]">Сигнал подтверждён (H₁):</strong>{" "}
                уверенность {(attr.top1_prob * 100).toFixed(1)}%, энтропия{" "}
                {attr.entropy_bits.toFixed(2)} бит, пик Saliency{" "}
                <span className="font-mono">{attr.saliency_max_mean_ratio.toFixed(1)}×</span> от среднего.
              </span>
            ) : (
              <span>
                <strong className="font-medium text-[var(--ink)]">
                  Сигнал отсутствует (отрицательный контроль H₀):
                </strong>{" "}
                энтропия {attr.entropy_bits.toFixed(2)} бит, уверенность{" "}
                {(attr.top1_prob * 100).toFixed(1)}% (на уровне случайного выбора). Подсветка
                отражает лишь фоновые флуктуации.
              </span>
            )}
          </div>

          <div className="flex flex-wrap items-center gap-2 font-mono text-[11px]">
            <span className="text-[var(--ink-muted)]">Топ лаги:</span>
            {topLags.slice(0, 4).map((item) => (
              <button
                key={item.pos}
                type="button"
                onClick={() => setHoveredPos(item.pos)}
                className="rounded-[3px] border border-[var(--rule-strong)] px-1.5 py-0.5 hover:border-[var(--sig-h1)]"
              >
                t−{item.lag} ({item.digit === 10 && lens.radix === 11 ? "sep" : item.digit}):{" "}
                {(item.weight * 100).toFixed(1)}%
              </button>
            ))}
          </div>
        </div>

        {/* Лента токенов окна или треугольная матрица Q×K */}
        {attrView === "matrix" && attr.head_matrix && attr.head_matrix.length > 0 ? (
          <div className="rounded-[4px] border border-[var(--rule)] bg-[var(--bg-alt)]/55 p-3">
            <div className="mb-2 flex flex-wrap items-center justify-between gap-2 font-mono text-[11px] text-[var(--ink-2)]">
              <span>
                Каузальная матрица внимания головы <strong className="text-[var(--ink)]">{attr.head_label}</strong>{" "}
                (последние {attr.head_matrix.length} запросов × {attr.window_size} ключей)
              </span>
              <span>Диагональ вниз = сдвиг на фиксированный лаг (например, t−24, t−7 или t−96)</span>
            </div>
            <PlotlyChart
              theme={theme}
              height={340}
              data={[
                {
                  z: attr.head_matrix,
                  x: Array.from({ length: attr.window_size }, (_, k) => k),
                  y: Array.from(
                    { length: attr.head_matrix.length },
                    (_, i) => (attr.head_matrix_q_start ?? 0) + i
                  ),
                  type: "heatmap",
                  colorscale:
                    theme === "dark"
                      ? [
                          [0, "#141312"],
                          [0.25, "#362B23"],
                          [1, "#E06D4F"],
                        ]
                      : [
                          [0, "#FAF8F3"],
                          [0.25, "#E8D4B4"],
                          [1, "#C44D34"],
                        ],
                  zmin: 0,
                  colorbar: { title: { text: "Вес" }, thickness: 12 },
                  hovertemplate: "Query pos %{y} → Key pos %{x}: %{z:.3f}<extra></extra>",
                },
              ]}
              layout={{
                margin: { l: 54, r: 44, t: 12, b: 44 },
                xaxis: { title: { text: "Позиция Key в окне (от прошлого к настоящему)" } },
                yaxis: { title: { text: "Позиция Query" }, autorange: "reversed" },
              }}
            />
          </div>
        ) : (
        <div className="rounded-[4px] border border-[var(--rule)] bg-[var(--bg-alt)]/55 p-3">
          <div ref={attrStripRef} className="flex flex-wrap gap-1">
            {attr.digits.map((d, pos) => {
              const w = attrWeights[pos] ?? 0;
              const norm = Math.min(1, w / maxAttrWeight);
              const lag = attr.window_size - pos;
              const isInspect = pos === inspectPos;
              const isHigh = norm >= 0.45 && attr.signal_present;
              const tokStr = d === 10 && lens.radix === 11 ? "S" : String(d);

              return (
                <button
                  key={pos}
                  data-attr-token
                  type="button"
                  onMouseEnter={() => setHoveredPos(pos)}
                  onClick={() => setHoveredPos(pos)}
                  title={`Позиция ${pos} (t−${lag}), токен=${tokStr}, вес=${(w * 100).toFixed(2)}%`}
                  style={{
                    backgroundColor: attr.signal_present
                      ? `rgba(210, 82, 52, ${(0.06 + norm * 0.78).toFixed(2)})`
                      : `rgba(120, 120, 120, ${(0.05 + norm * 0.28).toFixed(2)})`,
                  }}
                  className={`flex h-8 w-7 flex-col items-center justify-center rounded-[2px] border font-mono text-xs transition-transform ${
                    isInspect
                      ? "scale-105 border-[var(--ink)] font-semibold ring-1 ring-[var(--ink)]"
                      : isHigh
                        ? "border-[var(--sig-h1)] font-medium text-[var(--ink)]"
                        : "border-[var(--rule)] text-[var(--ink-2)]"
                  }`}
                >
                  <span className="leading-none">{tokStr}</span>
                  <span className="mt-0.5 text-[8px] leading-none opacity-70">−{lag}</span>
                </button>
              );
            })}
          </div>

          <div className="mt-3 flex flex-wrap items-center justify-between gap-3 border-t border-[var(--rule)] pt-2.5 font-mono text-[11px] text-[var(--ink-2)]">
            <div>
              Выбран токен:{" "}
              <strong className="text-[var(--ink)]">
                t−{attr.window_size - inspectPos} (цифра{" "}
                {attr.digits[inspectPos] === 10 && lens.radix === 11
                  ? "sep"
                  : attr.digits[inspectPos]}
                )
              </strong>
            </div>
            <div className="flex flex-wrap gap-4">
              <span>Grad Saliency: {((attr.grad_saliency[inspectPos] ?? 0) * 100).toFixed(2)}%</span>
              <span>Attn Rollout: {((attr.attn_rollout[inspectPos] ?? 0) * 100).toFixed(2)}%</span>
              <span>
                {attr.head_label}: {((attr.head_attn[inspectPos] ?? 0) * 100).toFixed(2)}%
              </span>
            </div>
          </div>
        </div>
        )}
      </div>

      {/* ВИДЖЕТ 3: 3D PCA ТРАЕКТОРИЯ СКРЫТЫХ СОСТОЯНИЙ */}
      <div className="space-y-4 border-t border-[var(--rule)] pt-6">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h3 className="font-sans text-lg font-semibold tracking-tight text-[var(--ink)]">
              3. 3D PCA траектория скрытых состояний по шагам времени
            </h3>
            <p className="mt-0.5 text-xs text-[var(--ink-2)]">
              Векторы <code className="font-mono text-[var(--ink)]">ln_f(h[-1])</code> (d=96 →
              PCA 3D) за {traj.steps} последовательных шагов. Объяснённая дисперсия:{" "}
              <span className="font-mono text-[var(--ink)]">
                {(traj.explained_variance_sum * 100).toFixed(1)}%
              </span>{" "}
              ({traj.explained_variance_ratio.map((v) => `${(v * 100).toFixed(1)}%`).join(" + ")}).
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            {untrainedCmp && (
              <div className="flex rounded-[3px] border border-[var(--rule-strong)] p-0.5 text-xs">
                <button
                  type="button"
                  onClick={() => setTrajSource("trained")}
                  className={`rounded-[2px] px-2.5 py-1 ${
                    trajSource === "trained"
                      ? "bg-[var(--sig-h1)] font-medium text-[#FAF9F5]"
                      : "text-[var(--ink-2)] hover:text-[var(--ink)]"
                  }`}
                >
                  Обученная
                </button>
                <button
                  type="button"
                  onClick={() => setTrajSource("untrained")}
                  className={`rounded-[2px] px-2.5 py-1 ${
                    trajSource === "untrained"
                      ? "bg-[var(--ink)] font-medium text-[var(--bg)]"
                      : "text-[var(--ink-2)] hover:text-[var(--ink)]"
                  }`}
                >
                  До обучения
                </button>
              </div>
            )}

            <button
              type="button"
              onClick={() => setIsPlaying((v) => !v)}
              className="inline-flex items-center gap-1.5 rounded-[3px] border border-[var(--rule-strong)] bg-[var(--bg-alt)] px-3 py-1.5 font-sans text-xs font-medium text-[var(--ink)] hover:border-[var(--sig-h1)]"
            >
              {isPlaying ? <Pause className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />}
              {isPlaying ? "Пауза" : "Проиграть орбиту"}
            </button>
            <button
              type="button"
              onClick={() => {
                setIsPlaying(false);
                setTrajCursor(0);
              }}
              title="В начало траектории"
              className="rounded-[3px] border border-[var(--rule-strong)] p-1.5 text-[var(--ink-2)] hover:text-[var(--ink)]"
            >
              <RotateCcw className="h-3.5 w-3.5" />
            </button>
          </div>
        </div>

        <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
          <div className="lg:col-span-8">
            <PlotlyChart
              theme={theme}
              height={400}
              data={[
                {
                  x: points.map((p) => p.x),
                  y: points.map((p) => p.y),
                  z: points.map((p) => p.z),
                  type: "scatter3d",
                  mode: "lines",
                  name: "Полный маршрут",
                  line: { color: theme === "dark" ? "rgba(239,233,222,0.20)" : "rgba(40,36,30,0.20)", width: 2 },
                  hoverinfo: "skip",
                },
                {
                  x: passedPoints.map((p) => p.x),
                  y: passedPoints.map((p) => p.y),
                  z: passedPoints.map((p) => p.z),
                  type: "scatter3d",
                  mode: "lines+markers",
                  name: "Пройденный путь",
                  line: { color: c.h1, width: 4 },
                  marker: {
                    size: passedPoints.map((p) => (p.is_trigger ? 6 : 3)),
                    color: passedPoints.map((p) => (p.is_trigger ? "#DF6244" : c.h0)),
                  },
                  text: passedPoints.map(
                    (p) =>
                      `шаг ${p.step} | target=${p.target} pred=${p.pred} | H=${p.entropy_bits.toFixed(2)}b${
                        p.is_trigger ? " [TRIGGER]" : ""
                      }`
                  ),
                  hoverinfo: "text",
                },
                ...(currentPoint
                  ? [
                      {
                        x: [currentPoint.x],
                        y: [currentPoint.y],
                        z: [currentPoint.z],
                        type: "scatter3d" as const,
                        mode: "markers" as const,
                        name: "Текущий шаг t",
                        marker: { size: 8, color: "#DF6244", symbol: "diamond" },
                      },
                    ]
                  : []),
              ]}
              layout={{
                margin: { l: 0, r: 0, t: 8, b: 8 },
                scene: {
                  aspectmode: "cube",
                  xaxis: { title: { text: "PC1" } },
                  yaxis: { title: { text: "PC2" } },
                  zaxis: { title: { text: "PC3" } },
                },
                legend: { orientation: "h", y: 1.02 },
              }}
            />
          </div>

          <div className="flex flex-col justify-between space-y-4 rounded-[4px] border border-[var(--rule)] p-4 lg:col-span-4">
            <div className="space-y-3">
              <div>
                <div className="flex items-center justify-between text-xs">
                  <span className="text-[var(--ink-2)]">Позиция вдоль траектории</span>
                  <span className="font-mono text-[var(--ink)]">
                    {clampedCursor + 1} / {points.length}
                  </span>
                </div>
                <input
                  type="range"
                  min={0}
                  max={Math.max(0, points.length - 1)}
                  value={clampedCursor}
                  onChange={(e) => {
                    setIsPlaying(false);
                    setTrajCursor(Number(e.target.value));
                  }}
                  className="mt-2 w-full accent-[var(--sig-h1)]"
                />
              </div>

              {currentPoint && (
                <dl className="divide-y divide-[var(--rule)] text-xs">
                  <div className="flex justify-between py-1.5">
                    <dt className="text-[var(--ink-muted)]">Абсолютный индекс (test)</dt>
                    <dd className="font-mono text-[var(--ink)]">{currentPoint.abs_pos}</dd>
                  </div>
                  <div className="flex justify-between py-1.5">
                    <dt className="text-[var(--ink-muted)]">Истина / Предсказание</dt>
                    <dd
                      className={`font-mono font-medium ${
                        currentPoint.correct ? "text-[var(--sig-h1)]" : "text-[var(--ink-2)]"
                      }`}
                    >
                      {currentPoint.target} / {currentPoint.pred} (
                      {currentPoint.correct ? "верно" : "промах"})
                    </dd>
                  </div>
                  <div className="flex justify-between py-1.5">
                    <dt className="text-[var(--ink-muted)]">Энтропия на шаге</dt>
                    <dd className="font-mono text-[var(--ink)]">
                      {currentPoint.entropy_bits.toFixed(3)} бит
                    </dd>
                  </div>
                  <div className="flex justify-between py-1.5">
                    <dt className="text-[var(--ink-muted)]">Режим точки</dt>
                    <dd className="font-mono text-[var(--ink)]">
                      {currentPoint.is_trigger ? "Триггер (mask=1)" : "Обычный шаг"}
                    </dd>
                  </div>
                </dl>
              )}
            </div>

            <div className="border-t border-[var(--rule)] pt-3 text-[11px] leading-relaxed text-[var(--ink-2)]">
              На периодических/счётных рядах (<code className="font-mono">1/97</code>,{" "}
              <code className="font-mono">e_cf</code>, <code className="font-mono">champernowne</code>)
              скрытое состояние движется по устойчивой орбите; на{" "}
              <code className="font-mono">csprng_backdoor</code> триггеры отбрасываются вдоль
              отдельной оси PC1.
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
