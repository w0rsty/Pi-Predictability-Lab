import { lazy, Suspense, useCallback, useEffect, useRef, useState } from "react";
import { animateTabEnter } from "./utils/animeMotion";
import { GuidedTourWidget } from "./components/layout/GuidedTourWidget";
import { LocalGpuModal } from "./components/layout/LocalGpuModal";
import { Navbar } from "./components/layout/Navbar";
import type { PianoStreamKey } from "./components/hero/PiPianoSynth";
import type { AtlasSubTab } from "./components/sections/AtlasView";
import { OverviewView, type WorkbenchTab } from "./components/sections/OverviewView";
import type { SandboxTab } from "./components/sections/SandboxView";
import { useLocalGpu } from "./hooks/useLocalGpu";
import { useTheme } from "./hooks/useTheme";
import type { LabData, TabId } from "./types/lab";

const AtlasView = lazy(() =>
  import("./components/sections/AtlasView").then((m) => ({ default: m.AtlasView })),
);
const MechInterpView = lazy(() =>
  import("./components/sections/MechInterpView").then((m) => ({ default: m.MechInterpView })),
);
const SandboxView = lazy(() =>
  import("./components/sections/SandboxView").then((m) => ({ default: m.SandboxView })),
);
const ArenaView = lazy(() =>
  import("./components/arena/ArenaView").then((m) => ({ default: m.ArenaView })),
);
const GlossaryDrawer = lazy(() =>
  import("./components/layout/GlossaryDrawer").then((m) => ({ default: m.GlossaryDrawer })),
);

const PRESENTATION_KEY = "pi-lab-presentation-v1";
const VALID_WORKBENCH: WorkbenchTab[] = ["walk", "piano", "leakage"];
const VALID_ATLAS: AtlasSubTab[] = ["exp1", "exp2", "exp3", "exp4", "leakage"];
const VALID_SANDBOX: SandboxTab[] = ["rational", "formula", "presets", "backdoor-designer", "dream"];

interface ParsedHashRoute {
  tab: TabId;
  workbench?: WorkbenchTab;
  atlas?: AtlasSubTab;
  sandbox?: SandboxTab;
  anchorId?: string;
}

function isGpuMagicHash(rawHash: string): boolean {
  if (!rawHash || rawHash.length < 2) return false;
  return new URLSearchParams(rawHash.slice(1)).has("gpu");
}

function parseHashRoute(rawHash: string): ParsedHashRoute | null {
  if (!rawHash || rawHash === "#" || isGpuMagicHash(rawHash)) return null;
  const clean = rawHash.replace(/^#/, "").trim();
  if (!clean) return null;

  if (clean.startsWith("mech-")) {
    return {
      tab: "mech-interp",
      anchorId: clean === "mech-interp" ? undefined : clean,
    };
  }

  const [head, sub] = clean.split("/");
  if (head === "overview") {
    const wb = VALID_WORKBENCH.includes(sub as WorkbenchTab) ? (sub as WorkbenchTab) : undefined;
    return {
      tab: "overview",
      workbench: wb,
      anchorId: wb ? "lab-workbench" : undefined,
    };
  }
  if (head === "atlas") {
    return {
      tab: "atlas",
      atlas: VALID_ATLAS.includes(sub as AtlasSubTab) ? (sub as AtlasSubTab) : undefined,
    };
  }
  if (head === "sandbox") {
    return {
      tab: "sandbox",
      sandbox: VALID_SANDBOX.includes(sub as SandboxTab) ? (sub as SandboxTab) : undefined,
    };
  }
  if (head === "arena") {
    return { tab: "arena" };
  }
  return null;
}

export function App() {
  const { theme, toggleTheme } = useTheme();
  const gpu = useLocalGpu();
  const [presentationMode, setPresentationMode] = useState<boolean>(() => {
    try {
      return localStorage.getItem(PRESENTATION_KEY) === "1";
    } catch {
      return false;
    }
  });

  const initialRoute =
    typeof window !== "undefined" ? parseHashRoute(window.location.hash) : null;

  const [activeTab, setActiveTab] = useState<TabId>(initialRoute?.tab ?? "overview");
  const [workbenchHint, setWorkbenchHint] = useState<
    { module: WorkbenchTab; nonce: number } | undefined
  >(() => (initialRoute?.workbench ? { module: initialRoute.workbench, nonce: 1 } : undefined));
  const [atlasHint, setAtlasHint] = useState<{ subTab: AtlasSubTab; nonce: number } | undefined>(
    () => (initialRoute?.atlas ? { subTab: initialRoute.atlas, nonce: 1 } : undefined),
  );
  const [sandboxHint, setSandboxHint] = useState<{ subTab: SandboxTab; nonce: number } | undefined>(
    () => (initialRoute?.sandbox ? { subTab: initialRoute.sandbox, nonce: 1 } : undefined),
  );

  const [gpuModalOpen, setGpuModalOpen] = useState<boolean>(false);
  const [tourOpen, setTourOpen] = useState<boolean>(false);
  const [glossaryOpen, setGlossaryOpen] = useState<boolean>(false);
  const [labData, setLabData] = useState<LabData | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [externalPianoStream, setExternalPianoStream] = useState<{
    label: string;
    digits: number[];
    mask?: number[] | null;
  } | null>(null);
  const [pianoOverride, setPianoOverride] = useState<{ key: PianoStreamKey; nonce: number } | undefined>(
    undefined,
  );
  const tabStageRef = useRef<HTMLDivElement>(null);
  const navTimerRef = useRef<number | null>(null);
  const initialAnchorRef = useRef<string | undefined>(initialRoute?.anchorId);
  const hasLoadedData = labData !== null;

  useEffect(() => {
    document.documentElement.dataset.presentation = presentationMode ? "true" : "false";
    try {
      localStorage.setItem(PRESENTATION_KEY, presentationMode ? "1" : "0");
    } catch {
      // игнорируем ограничения хранилища
    }
  }, [presentationMode]);

  useEffect(() => {
    if (!hasLoadedData) return;
    return animateTabEnter(tabStageRef.current);
  }, [activeTab, hasLoadedData]);

  useEffect(() => {
    return () => {
      if (navTimerRef.current !== null) window.clearTimeout(navTimerRef.current);
    };
  }, []);

  useEffect(() => {
    if (!hasLoadedData || !initialAnchorRef.current) return;
    const anchor = initialAnchorRef.current;
    initialAnchorRef.current = undefined;
    window.setTimeout(() => {
      document.getElementById(anchor)?.scrollIntoView({ behavior: "smooth", block: "start" });
    }, 120);
  }, [hasLoadedData]);

  const updateUrlHash = useCallback((nextHash: string) => {
    if (typeof window === "undefined" || isGpuMagicHash(window.location.hash)) return;
    const clean = nextHash.startsWith("#") ? nextHash : `#${nextHash}`;
    if (window.location.hash !== clean) {
      window.history.replaceState(null, "", `${window.location.pathname}${window.location.search}${clean}`);
    }
  }, []);

  useEffect(() => {
    const onHashChange = () => {
      const parsed = parseHashRoute(window.location.hash);
      if (!parsed) return;
      setActiveTab(parsed.tab);
      if (parsed.workbench) setWorkbenchHint({ module: parsed.workbench, nonce: Date.now() });
      if (parsed.atlas) setAtlasHint({ subTab: parsed.atlas, nonce: Date.now() });
      if (parsed.sandbox) setSandboxHint({ subTab: parsed.sandbox, nonce: Date.now() });
      if (parsed.anchorId) {
        if (navTimerRef.current !== null) window.clearTimeout(navTimerRef.current);
        navTimerRef.current = window.setTimeout(() => {
          document
            .getElementById(parsed.anchorId!)
            ?.scrollIntoView({ behavior: "smooth", block: "start" });
        }, 90);
      }
    };
    window.addEventListener("hashchange", onHashChange);
    return () => window.removeEventListener("hashchange", onHashChange);
  }, []);

  useEffect(() => {
    const base = import.meta.env.BASE_URL || "/";
    const dataUrl = `${base.endsWith("/") ? base : `${base}/`}data/lab_data.json`;
    fetch(dataUrl)
      .then((res) => {
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        return res.json() as Promise<LabData>;
      })
      .then((json) => setLabData(json))
      .catch((err) => {
        setLoadError(err instanceof Error ? err.message : "Ошибка загрузки lab_data.json");
      });
  }, []);

  const handleSelectTopTab = (tab: TabId) => {
    setActiveTab(tab);
    updateUrlHash(`#${tab}`);
  };

  const handleSendToPiano = (stream: { label: string; digits: number[]; mask?: number[] | null }) => {
    setExternalPianoStream(stream);
    setPianoOverride({ key: "custom", nonce: Date.now() });
    setWorkbenchHint({ module: "piano", nonce: Date.now() });
    setActiveTab("overview");
    updateUrlHash("#overview/piano");
    if (navTimerRef.current !== null) window.clearTimeout(navTimerRef.current);
    navTimerRef.current = window.setTimeout(() => {
      const el = document.getElementById("pi-piano-synth");
      if (el) el.scrollIntoView({ behavior: "smooth", block: "start" });
      else window.scrollTo({ top: 520, behavior: "smooth" });
    }, 90);
  };

  const handleNavigate = (tab: TabId, subHint?: string) => {
    setActiveTab(tab);
    if (tab === "atlas" && subHint && VALID_ATLAS.includes(subHint as AtlasSubTab)) {
      setAtlasHint({ subTab: subHint as AtlasSubTab, nonce: Date.now() });
      updateUrlHash(`#atlas/${subHint}`);
    } else if (tab === "sandbox" && subHint && VALID_SANDBOX.includes(subHint as SandboxTab)) {
      setSandboxHint({ subTab: subHint as SandboxTab, nonce: Date.now() });
      updateUrlHash(`#sandbox/${subHint}`);
    } else if (tab === "overview" && subHint && VALID_WORKBENCH.includes(subHint as WorkbenchTab)) {
      setWorkbenchHint({ module: subHint as WorkbenchTab, nonce: Date.now() });
      updateUrlHash(`#overview/${subHint}`);
    } else if (subHint && subHint.startsWith("#")) {
      updateUrlHash(subHint);
    } else {
      updateUrlHash(`#${tab}`);
    }
    if (navTimerRef.current !== null) window.clearTimeout(navTimerRef.current);
    navTimerRef.current = window.setTimeout(() => {
      if (subHint && subHint.startsWith("#")) {
        const el = document.getElementById(subHint.slice(1));
        if (el) {
          el.scrollIntoView({ behavior: "smooth", block: "start" });
          return;
        }
      }
      window.scrollTo({ top: 0, behavior: "smooth" });
    }, 90);
  };

  return (
      <div className="relative min-h-screen overflow-x-clip bg-[var(--bg)] text-[var(--ink)]">
        <Navbar
          activeTab={activeTab}
          onSelectTab={handleSelectTopTab}
          theme={theme}
          onToggleTheme={toggleTheme}
          presentationMode={presentationMode}
          onTogglePresentation={() => setPresentationMode((v) => !v)}
          gpuStatus={gpu.status}
          gpuHealth={gpu.health}
          onOpenGpuModal={() => setGpuModalOpen(true)}
          onStartTour={() => {
            handleSelectTopTab("overview");
            setTourOpen(true);
            window.scrollTo({ top: 0, behavior: "smooth" });
          }}
          onOpenGlossary={() => setGlossaryOpen(true)}
        />

        <main className="relative z-10 mx-auto max-w-[1360px] px-5 pt-8 sm:px-6 lg:px-12 lg:pt-10">
          {loadError ? (
            <div className="rounded-[4px] border border-[var(--sig-h1)]/50 bg-[var(--bg-alt)] p-6 font-mono text-sm text-[var(--sig-h1)]">
              Не удалось загрузить данные лаборатории: {loadError}
            </div>
          ) : !labData ? (
            <div className="flex min-h-[55vh] items-center justify-center font-mono text-xs text-[var(--ink-muted)]">
              Загружаем канонический датасет lab_data.json…
            </div>
          ) : (
            <div key={activeTab} ref={tabStageRef}>
              {activeTab === "overview" && (
                <OverviewView
                  data={labData}
                  theme={theme}
                  onNavigate={handleNavigate}
                  externalPianoStream={externalPianoStream}
                  onClearExternalPianoStream={() => {
                    setExternalPianoStream(null);
                    setPianoOverride({ key: "true_pi", nonce: Date.now() });
                  }}
                  pianoOverride={pianoOverride}
                  requestedWorkbench={workbenchHint}
                  onWorkbenchChange={(mod) => updateUrlHash(`#overview/${mod}`)}
                />
              )}
              <Suspense
                fallback={
                  <div className="flex min-h-[45vh] items-center justify-center font-mono text-xs text-[var(--ink-muted)]">
                    Загрузка модуля лаборатории…
                  </div>
                }
              >
                {activeTab === "atlas" && (
                  <AtlasView
                    data={labData}
                    theme={theme}
                    requestedSubTab={atlasHint}
                    onSubTabChange={(st) => updateUrlHash(`#atlas/${st}`)}
                  />
                )}
                {activeTab === "mech-interp" && (
                  <MechInterpView
                    data={labData}
                    theme={theme}
                    isGpuConnected={gpu.isConnected}
                    onOpenGpuModal={() => setGpuModalOpen(true)}
                    onAblateGpu={gpu.ablateHeads}
                    onInspectXrayGpu={gpu.inspectXray}
                  />
                )}
                {activeTab === "sandbox" && (
                  <SandboxView
                    data={labData}
                    theme={theme}
                    requestedSubTab={sandboxHint}
                    onSubTabChange={(st) => updateUrlHash(`#sandbox/${st}`)}
                    isGpuConnected={gpu.isConnected}
                    onOpenGpuModal={() => setGpuModalOpen(true)}
                    onSendToPiano={handleSendToPiano}
                    onGenerateGpu={gpu.generateFormula}
                    onAnalyzeGpu={gpu.analyzeSequence}
                    onTrainBackdoorGpu={gpu.trainBackdoor}
                    onGenerateDreamGpu={gpu.generateDream}
                  />
                )}
                {activeTab === "arena" && (
                  <ArenaView
                    theme={theme}
                    isGpuConnected={gpu.isConnected}
                    onFetchLiveSession={gpu.fetchArenaSession}
                  />
                )}
              </Suspense>
            </div>
          )}
        </main>

        <footer className="relative z-10 border-t border-[var(--rule)]">
          <div className="mx-auto flex max-w-[1360px] flex-wrap items-center justify-between gap-4 px-5 py-6 font-sans text-xs text-[var(--ink-muted)] sm:px-6 lg:px-12">
            <div>Pi-Predictability-Lab · 2026 · MIT License</div>
            <div className="flex flex-wrap items-center gap-5">
              <a
                href="https://github.com/w0rsty/Pi-Predictability-Lab"
                target="_blank"
                rel="noreferrer"
                className="transition-colors hover:text-[var(--ink)]"
              >
                GitHub
              </a>
              <a
                href="https://github.com/w0rsty/Pi-Predictability-Lab/blob/main/docs/RESEARCH_LOG.md"
                target="_blank"
                rel="noreferrer"
                className="transition-colors hover:text-[var(--ink)]"
              >
                Документация (Research Log)
              </a>
              <span className="font-mono text-[11px] text-[var(--ink-2)]">
                {gpu.isConnected ? `Compute Bridge: ${gpu.baseUrl}` : "Browser ONNX / Static"}
              </span>
            </div>
          </div>
        </footer>

        <LocalGpuModal
          open={gpuModalOpen}
          onClose={() => setGpuModalOpen(false)}
          baseUrl={gpu.baseUrl}
          onChangeBaseUrl={gpu.setBaseUrl}
          token={gpu.token}
          onChangeToken={gpu.setToken}
          status={gpu.status}
          health={gpu.health}
          latencyMs={gpu.latencyMs}
          error={gpu.error}
          onConnect={gpu.connect}
          onDisconnect={gpu.disconnect}
        />

        <GuidedTourWidget
          open={tourOpen}
          onClose={() => setTourOpen(false)}
          onNavigateTab={handleSelectTopTab}
          onOpenGlossary={() => setGlossaryOpen(true)}
        />

        {glossaryOpen && (
          <Suspense fallback={null}>
            <GlossaryDrawer
              open={glossaryOpen}
              onClose={() => setGlossaryOpen(false)}
              onJumpToLab={(tab, scrollY) => {
                handleSelectTopTab(tab);
                if (navTimerRef.current !== null) window.clearTimeout(navTimerRef.current);
                navTimerRef.current = window.setTimeout(() => {
                  window.scrollTo({ top: scrollY ?? 0, behavior: "smooth" });
                }, 90);
              }}
            />
          </Suspense>
        )}
      </div>
  );
}
export default App;
