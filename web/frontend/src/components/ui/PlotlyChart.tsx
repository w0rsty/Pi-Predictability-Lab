import { useEffect, useRef, useState } from "react";
import type { Config, Data, Layout } from "plotly.js";
import type { ThemeMode } from "../../types/lab";
import { buildPlotlyLayout, PLOTLY_CONFIG } from "../../utils/plotlyTheme";

interface PlotlyChartProps {
  data: Data[];
  layout?: Partial<Layout>;
  config?: Partial<Config>;
  theme: ThemeMode;
  className?: string;
  height?: number;
}

type PlotlyModule = typeof import("plotly.js-dist-min");

let plotlyPromise: Promise<PlotlyModule> | null = null;
function loadPlotly(): Promise<PlotlyModule> {
  if (!plotlyPromise) {
    plotlyPromise = import("plotly.js-dist-min");
  }
  return plotlyPromise;
}

export function PlotlyChart({
  data,
  layout = {},
  config = {},
  theme,
  className = "",
  height = 360,
}: PlotlyChartProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const plotlyModRef = useRef<PlotlyModule | null>(null);
  const [ready, setReady] = useState(false);

  useEffect(() => {
    let cancelled = false;
    const node = containerRef.current;
    if (!node) return;

    void loadPlotly()
      .then((mod) => {
        if (cancelled || !containerRef.current) return;
        plotlyModRef.current = mod;
        const Plotly = (mod.default ?? mod) as unknown as typeof import("plotly.js");
        const fullLayout = buildPlotlyLayout(theme, { height, ...layout });
        const fullConfig = { ...PLOTLY_CONFIG, ...config };
        return Plotly.react(containerRef.current, data, fullLayout, fullConfig);
      })
      .then(() => {
        if (!cancelled) setReady(true);
      })
      .catch(() => {
        if (!cancelled) setReady(true);
      });

    return () => {
      cancelled = true;
    };
  }, [data, layout, config, theme, height]);

  // Освобождаем WebGL/DOM ресурсы Plotly только при реальном размонтировании компонента
  useEffect(() => {
    const node = containerRef.current;
    return () => {
      const mod = plotlyModRef.current;
      if (mod && node) {
        const Plotly = (mod.default ?? mod) as unknown as typeof import("plotly.js");
        try {
          Plotly.purge(node);
        } catch {
          // игнорируем при размонтировании
        }
      }
    };
  }, []);

  useEffect(() => {
    const node = containerRef.current;
    if (!node || typeof ResizeObserver === "undefined") return;
    let rafId = 0;
    const ro = new ResizeObserver(() => {
      if (rafId) cancelAnimationFrame(rafId);
      rafId = requestAnimationFrame(() => {
        const mod = plotlyModRef.current;
        if (!mod || !containerRef.current) return;
        const Plotly = (mod.default ?? mod) as unknown as typeof import("plotly.js");
        try {
          Plotly.Plots.resize(containerRef.current);
        } catch {
          // игнорируем
        }
      });
    });
    ro.observe(node);
    return () => {
      if (rafId) cancelAnimationFrame(rafId);
      ro.disconnect();
    };
  }, []);

  return (
    <div className={`relative w-full ${className}`} style={{ minHeight: height }}>
      {!ready && (
        <div className="absolute inset-0 flex items-center justify-center rounded-[4px] border border-[var(--rule)] bg-[var(--bg-alt)]/50 text-xs font-mono text-[var(--ink-muted)]">
          Загрузка графика…
        </div>
      )}
      <div ref={containerRef} className="w-full" />
    </div>
  );
}
