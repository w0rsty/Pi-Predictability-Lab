import { useCallback, useEffect, useRef, useState } from "react";
import type {
  AblationResponse,
  ArenaModeId,
  ArenaSessionResponse,
  BackdoorTrainResponse,
  DreamDatasetId,
  DreamGpuResponse,
  HealthResponse,
  MechInterpXRayEntry,
  SandboxAnalyzeResponse,
  SandboxGenerateResponse,
} from "../types/lab";

const DEFAULT_GPU_URL = "http://127.0.0.1:8000";
const URL_SESSION_KEY = "pi-lab-gpu-url";
const TOKEN_SESSION_KEY = "pi-lab-gpu-token";

export type GpuConnectionStatus = "offline" | "connecting" | "connected" | "auth_required" | "error";

export function normalizeBridgeUrl(raw: string): string {
  return raw.trim().replace(/\/+$/, "");
}

function isRemoteUrl(cleanUrl: string): boolean {
  try {
    const h = new URL(cleanUrl).hostname.toLowerCase();
    return h !== "localhost" && h !== "127.0.0.1" && h !== "[::1]";
  } catch {
    return false;
  }
}

function isRemoteHttpBlockedOnHttps(cleanUrl: string): boolean {
  if (typeof window === "undefined" || window.location.protocol !== "https:") {
    return false;
  }
  try {
    const parsed = new URL(cleanUrl);
    if (parsed.protocol !== "http:") return false;
    return isRemoteUrl(cleanUrl);
  } catch {
    return false;
  }
}

function parseGpuHashLink(): { url: string; token: string } | null {
  if (typeof window === "undefined") return null;
  const rawHash = window.location.hash;
  if (!rawHash || rawHash.length < 2) return null;
  const params = new URLSearchParams(rawHash.slice(1));
  const rawGpu = params.get("gpu");
  if (!rawGpu) return null;
  try {
    const parsed = new URL(normalizeBridgeUrl(rawGpu));
    if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
      return null;
    }
    return {
      url: normalizeBridgeUrl(parsed.toString()),
      token: (params.get("token") || "").trim(),
    };
  } catch {
    return null;
  }
}

export function useLocalGpu() {
  const [baseUrl, setBaseUrl] = useState<string>(() => {
    try {
      return normalizeBridgeUrl(sessionStorage.getItem(URL_SESSION_KEY) || "") || DEFAULT_GPU_URL;
    } catch {
      return DEFAULT_GPU_URL;
    }
  });
  const [token, setToken] = useState<string>(() => {
    try {
      return sessionStorage.getItem(TOKEN_SESSION_KEY) || "";
    } catch {
      return "";
    }
  });
  const [status, setStatus] = useState<GpuConnectionStatus>("offline");
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [latencyMs, setLatencyMs] = useState<number | null>(null);
  const [error, setError] = useState<string | null>(null);
  const probeSeqRef = useRef(0);

  const probe = useCallback(
    async (targetUrl: string, silent = false, tokenOverride?: string): Promise<boolean> => {
      const seq = ++probeSeqRef.current;
      const clean = normalizeBridgeUrl(targetUrl);
      const activeToken = (tokenOverride ?? token).trim();
      if (!clean) {
        if (!silent && seq === probeSeqRef.current) {
          setStatus("error");
          setError("Укажите адрес FastAPI-моста (например, http://127.0.0.1:8000 или https://...)");
        }
        return false;
      }

      if (isRemoteHttpBlockedOnHttps(clean)) {
        if (!silent && seq === probeSeqRef.current) {
          setStatus("error");
          setHealth(null);
          setError(
            "Браузер заблокирует небезопасный HTTP с HTTPS-страницы (Mixed Content). Используйте https://-ссылку туннеля (Tuna / cloudflared / Tailscale)."
          );
        }
        return false;
      }

      if (!silent && seq === probeSeqRef.current) {
        setStatus("connecting");
        setError(null);
      }

      const remote = isRemoteUrl(clean);
      const timeoutMs = silent ? 1200 : remote ? 10_000 : 4500;
      const controller = new AbortController();
      const timer = window.setTimeout(() => controller.abort(), timeoutMs);
      const t0 = performance.now();
      try {
        const headers: Record<string, string> = {
          "tuna-skip-browser-warning": "true",
        };
        if (activeToken) {
          headers["X-Lab-Token"] = activeToken;
        }
        const res = await fetch(`${clean}/api/health`, {
          method: "GET",
          headers,
          signal: controller.signal,
        });
        if (!res.ok) {
          throw new Error(`Сервер вернул HTTP ${res.status}${res.statusText ? ` (${res.statusText})` : ""}`);
        }
        const contentType = res.headers.get("content-type") || "";
        if (!contentType.includes("application/json")) {
          throw new Error(
            "Прокси туннеля вернул HTML вместо JSON (проверьте адрес туннеля и заголовок tuna-skip-browser-warning)."
          );
        }
        let data: HealthResponse;
        try {
          data = (await res.json()) as HealthResponse;
        } catch {
          throw new Error("Ответ /api/health не является корректным JSON.");
        }
        const dt = Math.round(performance.now() - t0);
        if (seq !== probeSeqRef.current) return false;
        setBaseUrl(clean);
        setLatencyMs(dt);

        try {
          sessionStorage.setItem(URL_SESSION_KEY, clean);
          if (activeToken) {
            sessionStorage.setItem(TOKEN_SESSION_KEY, activeToken);
          } else {
            sessionStorage.removeItem(TOKEN_SESSION_KEY);
          }
        } catch {
          // игнорируем ограничения sessionStorage
        }

        if (data.auth_required && !data.auth_valid) {
          if (seq !== probeSeqRef.current) return false;
          setHealth(data);
          setStatus(silent ? "offline" : "auth_required");
          if (!silent) {
            setError("Сервер найден, нужен верный токен");
          }
          return false;
        }

        if (seq !== probeSeqRef.current) return false;
        setHealth(data);
        setStatus("connected");
        setError(null);
        return true;
      } catch (err) {
        if (!silent && seq === probeSeqRef.current) {
          let msg = remote
            ? `Не удалось подключиться к туннелю (${clean}). Проверьте, что туннель не блокирует CORS/OPTIONS, или подключите локальный 127.0.0.1:8000.`
            : "Не удалось подключиться к мосту. Проверьте адрес и запуск uvicorn web.server:app --port 8000.";
          if (err instanceof Error) {
            if (err.name === "AbortError") {
              msg = `Превышен таймаут ожидания (${remote ? "10с" : "4.5с"}). Проверьте, запущен ли uvicorn или туннель.`;
            } else if (
              err.message.startsWith("Сервер вернул HTTP") ||
              err.message.startsWith("Прокси туннеля") ||
              err.message.startsWith("Ответ /api/health")
            ) {
              msg = err.message;
            }
          }
          setError(msg);
          setStatus("error");
          setHealth(null);
        }
        return false;
      } finally {
        window.clearTimeout(timer);
      }
    },
    [token]
  );

  // Автоподключение по Magic Link (#gpu=...&token=...), при перезагрузке вкладки или локальном хостинге
  useEffect(() => {
    const fromHash = parseGpuHashLink();
    if (fromHash) {
      // Сразу убираем токен из адресной строки, чтобы он не остался в истории браузера
      window.history.replaceState(null, "", window.location.pathname + window.location.search);
      setBaseUrl(fromHash.url);
      setToken(fromHash.token);
      void probe(fromHash.url, false, fromHash.token);
      return;
    }

    const host = window.location.hostname;
    const port = window.location.port;
    if ((host === "localhost" || host === "127.0.0.1") && (port === "8000" || port === "5173")) {
      const originUrl = `${window.location.protocol}//${window.location.host}`;
      const candidate = port === "8000" ? originUrl : baseUrl || DEFAULT_GPU_URL;
      void probe(candidate, true);
      return;
    }

    try {
      const savedUrl = normalizeBridgeUrl(sessionStorage.getItem(URL_SESSION_KEY) || "");
      const savedTok = sessionStorage.getItem(TOKEN_SESSION_KEY) || "";
      if (savedUrl) {
        void probe(savedUrl, true, savedTok);
      }
    } catch {
      // игнорируем ограничения sessionStorage
    }
    // Запускаем один раз при монтировании, чтобы не дёргать сервер при каждом нажатии клавиши в токене/URL
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const disconnect = useCallback(() => {
    probeSeqRef.current += 1;
    setStatus("offline");
    setHealth(null);
    setLatencyMs(null);
    setError(null);
  }, []);

  const postJson = useCallback(
    async <T,>(path: string, body: unknown): Promise<T> => {
      if (status !== "connected") {
        throw new Error("GPU-мост не подключён");
      }
      const clean = normalizeBridgeUrl(baseUrl);
      const headers: Record<string, string> = {
        "Content-Type": "application/json",
        "tuna-skip-browser-warning": "true",
      };
      const activeToken = token.trim();
      if (activeToken) {
        headers["X-Lab-Token"] = activeToken;
      }
      const res = await fetch(`${clean}${path}`, {
        method: "POST",
        headers,
        body: JSON.stringify(body),
      });
      if (!res.ok) {
        let detail = `HTTP ${res.status}`;
        try {
          const errJson = (await res.json()) as { detail?: string };
          if (errJson.detail) detail = errJson.detail;
        } catch {
          // оставляем статус
        }
        if (res.status === 401) {
          setStatus("auth_required");
          setError("Сервер найден, нужен верный токен");
        }
        throw new Error(detail);
      }
      return (await res.json()) as T;
    },
    [baseUrl, status, token]
  );

  const generateFormula = useCallback(
    (payload: {
      mode: "formula" | "rational" | "backdoor";
      expression?: string;
      numerator?: number;
      denominator?: number;
      length: number;
      radix: number;
    }) => postJson<SandboxGenerateResponse>("/api/sandbox/generate", payload),
    [postJson]
  );

  const analyzeSequence = useCallback(
    (payload: {
      name: string;
      digits: number[];
      mask?: number[] | null;
      radix: number;
      run_ppm?: boolean;
      run_models?: boolean;
    }) => postJson<SandboxAnalyzeResponse>("/api/sandbox/analyze", payload),
    [postJson]
  );

  const ablateHeads = useCallback(
    (payload: {
      dataset: string;
      ablate_heads: [number, number][];
      max_windows?: number;
    }) => postJson<AblationResponse>("/api/mech-interp/ablate", payload),
    [postJson]
  );

  const inspectXray = useCallback(
    (payload: {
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
    }) => postJson<MechInterpXRayEntry>("/api/mech-interp/xray", payload),
    [postJson]
  );

  const fetchArenaSession = useCallback(
    (payload: { dataset: ArenaModeId; n_rounds: number; seed?: number }) =>
      postJson<ArenaSessionResponse>("/api/arena/session", payload),
    [postJson]
  );

  const trainBackdoor = useCallback(
    (payload: {
      lag_a: number;
      lag_b: number;
      prev_threshold: number;
      coeff_a: number;
      coeff_b: number;
      coeff_const: number;
      length?: number;
      epochs?: number;
      seed?: number;
    }) => postJson<BackdoorTrainResponse>("/api/sandbox/train-backdoor", payload),
    [postJson]
  );

  const generateDream = useCallback(
    (payload: {
      dataset: DreamDatasetId;
      seed_tokens: number[];
      steps: number;
      temperature: number;
      top_k: number;
      random_seed?: number;
    }) => postJson<DreamGpuResponse>("/api/sandbox/dream", payload),
    [postJson]
  );

  return {
    baseUrl,
    setBaseUrl,
    token,
    setToken,
    status,
    health,
    latencyMs,
    error,
    isConnected: status === "connected",
    connect: (url?: string, tok?: string) => probe(url ?? baseUrl, false, tok),
    disconnect,
    generateFormula,
    analyzeSequence,
    ablateHeads,
    inspectXray,
    fetchArenaSession,
    trainBackdoor,
    generateDream,
  };
}
