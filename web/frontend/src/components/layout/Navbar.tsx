import { useEffect, useRef, useState } from "react";
import { BookOpen, Check, Compass, Link2, Monitor, Moon, Sun } from "lucide-react";
import type { GpuConnectionStatus } from "../../hooks/useLocalGpu";
import type { HealthResponse, TabId, ThemeMode } from "../../types/lab";
import { animateContinuousOrbit, animateSpinOnce } from "../../utils/animeMotion";

interface NavbarProps {
  activeTab: TabId;
  onSelectTab: (tab: TabId) => void;
  theme: ThemeMode;
  onToggleTheme: () => void;
  presentationMode?: boolean;
  onTogglePresentation?: () => void;
  gpuStatus: GpuConnectionStatus;
  gpuHealth: HealthResponse | null;
  onOpenGpuModal: () => void;
  onStartTour?: () => void;
  onOpenGlossary?: () => void;
}

const TABS: Array<{
  id: TabId;
  label: string;
}> = [
  { id: "overview", label: "Обзор" },
  { id: "atlas", label: "Атлас" },
  { id: "mech-interp", label: "Мехинтерп" },
  { id: "sandbox", label: "Песочница" },
  { id: "arena", label: "Арена" },
];

export function Navbar({
  activeTab,
  onSelectTab,
  theme,
  onToggleTheme,
  presentationMode = false,
  onTogglePresentation,
  gpuStatus,
  gpuHealth,
  onOpenGpuModal,
  onStartTour,
  onOpenGlossary,
}: NavbarProps) {
  const [linkCopied, setLinkCopied] = useState(false);
  const isConnected = gpuStatus === "connected" && gpuHealth !== null;
  const gpuLabel = isConnected
    ? gpuHealth.gpu_name.replace("NVIDIA GeForce ", "")
    : "Browser ONNX";

  const logoRef = useRef<SVGSVGElement>(null);
  const reticleOrbitRef = useRef<SVGGElement>(null);
  const themeIconRef = useRef<HTMLSpanElement>(null);
  const compassRef = useRef<SVGSVGElement>(null);

  useEffect(() => {
    const cleanSpin = animateSpinOnce(logoRef.current, 360, 720);
    const cleanOrbit = animateContinuousOrbit(reticleOrbitRef.current, 24000);
    return () => {
      cleanSpin();
      cleanOrbit();
    };
  }, []);

  return (
    <header className="sticky top-0 z-40 border-b border-[var(--rule)] bg-[var(--bg)]/90 backdrop-blur-sm">
      <div className="mx-auto flex h-[56px] max-w-[1360px] items-center justify-between gap-4 px-5 sm:px-6 lg:px-12">
        {/* SVG-знак π + название Pi-Predictability-Lab */}
        <button
          type="button"
          onClick={() => {
            animateSpinOnce(logoRef.current, 360, 560);
            onSelectTab("overview");
          }}
          className="flex shrink-0 items-center gap-2.5 text-left focus-visible:outline-1 focus-visible:outline-offset-4 focus-visible:outline-[var(--sig-h1)]"
        >
          <svg
            ref={logoRef}
            viewBox="0 0 24 24"
            className="h-6 w-6 shrink-0"
            fill="none"
            aria-hidden="true"
          >
            <g ref={reticleOrbitRef} style={{ transformOrigin: "12px 12px" }}>
              <path
                d="M2 6V2H6M18 2H22V6M22 18V22H18M6 22H2V18"
                stroke="var(--ink-muted)"
                strokeWidth="1.2"
              />
            </g>
            <path
              d="M6.5 9H17.5M10 9V16.5M14.5 9V15.5L16.5 16.5"
              stroke="var(--ink)"
              strokeWidth="1.6"
              strokeLinecap="square"
            />
            <circle cx="16.5" cy="16.5" r="1.6" fill="var(--sig-h1)" />
          </svg>
          <span className="hidden font-sans text-[14px] font-medium tracking-tight text-[var(--ink)] sm:inline">
            Pi-Predictability-Lab
          </span>
        </button>

        {/* Навигация на Golos Text */}
        <nav
          aria-label="Разделы лаборатории"
          className="flex h-full min-w-0 items-center gap-3 overflow-x-auto sm:gap-7"
        >
          {TABS.map((tab) => {
            const active = activeTab === tab.id;
            return (
              <button
                key={tab.id}
                type="button"
                aria-current={active ? "page" : undefined}
                onClick={() => onSelectTab(tab.id)}
                className={`relative flex h-full shrink-0 items-center font-sans text-[12px] font-medium transition-colors sm:text-[13px] ${
                  active
                    ? "text-[var(--ink)]"
                    : "text-[var(--ink-2)] hover:text-[var(--ink)]"
                }`}
              >
                <span>{tab.label}</span>
                {active && (
                  <span className="absolute inset-x-0 bottom-0 h-[2px] bg-[var(--sig-h1)]" />
                )}
              </button>
            );
          })}
        </nav>

        {/* Правая панель: экскурсия, словарь, статус GPU, тема, GitHub */}
        <div className="flex shrink-0 items-center gap-1.5 sm:gap-2.5">
          {onStartTour && (
            <button
              type="button"
              onClick={() => {
                animateSpinOnce(compassRef.current, 360, 520);
                onStartTour();
              }}
              aria-label="Экскурсия по лаборатории"
              title="Интерактивная экскурсия по лаборатории (9 шагов)"
              className="inline-flex items-center gap-1.5 rounded-[4px] border border-[var(--rule-strong)] px-2 py-1 font-sans text-[11px] font-medium text-[var(--ink)] transition-colors hover:border-[var(--sig-h1)] hover:text-[var(--sig-h1)]"
            >
              <Compass ref={compassRef} className="h-3.5 w-3.5 text-[var(--sig-h1)]" />
              <span className="hidden lg:inline">Экскурсия</span>
            </button>
          )}
          {onOpenGlossary && (
            <button
              type="button"
              onClick={onOpenGlossary}
              aria-label="Словарь терминов"
              title="Словарь терминов, формул и мини-калькуляторов"
              className="inline-flex items-center gap-1.5 rounded-[4px] border border-[var(--rule-strong)] px-2 py-1 font-sans text-[11px] font-medium text-[var(--ink)] transition-colors hover:border-[var(--sig-h1)] hover:text-[var(--sig-h1)]"
            >
              <BookOpen className="h-3.5 w-3.5 text-[var(--sig-h1)]" />
              <span className="hidden lg:inline">Словарь</span>
            </button>
          )}
          <button
            type="button"
            onClick={onOpenGpuModal}
            data-testid="gpu-status-btn"
            className="flex items-center gap-1.5 rounded-[4px] border border-transparent px-1.5 py-1 font-mono text-[11px] text-[var(--ink-2)] transition-colors hover:border-[var(--rule-strong)] hover:text-[var(--ink)] sm:gap-2 sm:px-2"
            title={
              isConnected
                ? "Подключён локальный GPU-мост PyTorch"
                : "Автономный режим Browser ONNX (WASM SIMD). Нажмите для подключения Local GPU"
            }
          >
            {isConnected ? (
              <span
                className="h-1.5 w-1.5 rounded-full"
                style={{ backgroundColor: "var(--sig-gpu)" }}
              />
            ) : (
              <span
                aria-hidden="true"
                className="inline-block h-2 w-2 rounded-full border border-[var(--sig-h1)]"
                style={{
                  background:
                    "linear-gradient(90deg, var(--sig-h1) 50%, transparent 50%)",
                }}
              />
            )}
            <span className="hidden max-w-[160px] truncate sm:inline">{gpuLabel}</span>
            <span className="sm:hidden">{isConnected ? "GPU" : "ONNX"}</span>
          </button>

          <span className="h-4 w-px bg-[var(--rule)]" aria-hidden="true" />

          {onTogglePresentation && (
            <button
              type="button"
              onClick={onTogglePresentation}
              data-testid="projector-toggle-btn"
              aria-pressed={presentationMode}
              title={
                presentationMode
                  ? "Выключить режим доклада / проектора (обычный масштаб)"
                  : "Режим доклада / проектора (крупный масштаб 112.5%)"
              }
              className={`inline-flex h-7 items-center gap-1 rounded-[4px] border px-1.5 font-sans text-[11px] font-medium transition-colors ${
                presentationMode
                  ? "border-[var(--sig-h1)] bg-[var(--bg-alt)] text-[var(--sig-h1)]"
                  : "border-transparent text-[var(--ink-2)] hover:border-[var(--rule-strong)] hover:text-[var(--ink)]"
              }`}
            >
              <Monitor className="h-3.5 w-3.5" />
              <span className="hidden xl:inline">Проектор</span>
            </button>
          )}

          <button
            type="button"
            onClick={async () => {
              try {
                await navigator.clipboard.writeText(window.location.href);
                setLinkCopied(true);
                window.setTimeout(() => setLinkCopied(false), 1600);
              } catch {
                // игнорируем ограничения буфера
              }
            }}
            data-testid="copy-deeplink-btn"
            aria-label="Скопировать прямую ссылку на текущий раздел"
            title="Скопировать ссылку на открытый раздел / вкладку"
            className="flex h-7 w-7 items-center justify-center rounded-[4px] text-[var(--ink-2)] transition-colors hover:bg-[var(--bg-hover)] hover:text-[var(--ink)]"
          >
            {linkCopied ? (
              <Check className="h-3.5 w-3.5 text-[var(--sig-gpu)]" />
            ) : (
              <Link2 className="h-3.5 w-3.5" />
            )}
          </button>

          <button
            type="button"
            onClick={() => {
              animateSpinOnce(themeIconRef.current, 180, 440);
              onToggleTheme();
            }}
            data-testid="theme-toggle-btn"
            aria-label={
              theme === "light"
                ? "Переключить на тёмную тему (Dark Workbench)"
                : "Переключить на светлую тему (Field Desk)"
            }
            title={theme === "light" ? "Тёмная тема (Dark Workbench)" : "Светлая тема (Field Desk)"}
            className="flex h-7 w-7 items-center justify-center text-[var(--ink-2)] transition-colors hover:text-[var(--ink)]"
          >
            <span ref={themeIconRef} className="inline-flex items-center justify-center">
              {theme === "dark" ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
            </span>
          </button>

          <a
            href="https://github.com/w0rsty/Pi-Predictability-Lab"
            target="_blank"
            rel="noreferrer"
            aria-label="Репозиторий на GitHub"
            className="hidden h-7 w-7 items-center justify-center text-[var(--ink-2)] transition-colors hover:text-[var(--ink)] sm:flex"
          >
            <svg viewBox="0 0 24 24" className="h-4 w-4" fill="currentColor" aria-hidden="true">
              <path d="M12 2C6.477 2 2 6.484 2 12.017c0 4.425 2.865 8.18 6.839 9.504.5.092.682-.217.682-.483 0-.237-.008-.868-.013-1.703-2.782.605-3.369-1.343-3.369-1.343-.454-1.158-1.11-1.466-1.11-1.466-.908-.62.069-.608.069-.608 1.003.07 1.53 1.032 1.53 1.032.892 1.53 2.341 1.088 2.91.832.092-.647.35-1.088.636-1.338-2.22-.253-4.555-1.113-4.555-4.951 0-1.093.39-1.988 1.029-2.688-.103-.253-.446-1.272.098-2.65 0 0 .84-.27 2.75 1.026A9.564 9.564 0 0112 6.844c.85.004 1.705.115 2.504.337 1.909-1.296 2.747-1.027 2.747-1.027.546 1.379.202 2.398.1 2.651.64.7 1.028 1.595 1.028 2.688 0 3.848-2.339 4.695-4.566 4.943.359.309.678.92.678 1.855 0 1.338-.012 2.419-.012 2.747 0 .268.18.58.688.482A10.019 10.019 0 0022 12.017C22 6.484 17.522 2 12 2z" />
            </svg>
          </a>
        </div>
      </div>
    </header>
  );
}
