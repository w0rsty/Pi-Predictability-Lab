import type * as OrtType from "onnxruntime-web/wasm";
import type { OnnxBatchResult, OnnxLagWeight, OnnxModelKey, OnnxSinglePrediction } from "./onnxEngine";

type WorkerRequest =
  | { id: number; op: "single"; baseUrl: string; key: OnnxModelKey; context64: number[] }
  | { id: number; op: "probs"; baseUrl: string; key: OnnxModelKey; context64: number[] }
  | {
      id: number;
      op: "batch";
      baseUrl: string;
      key: OnnxModelKey;
      windows: number[][];
      targets: number[];
      batchSize: number;
      baseOffset: number;
    };

const MODEL_FILES: Record<OnnxModelKey, string> = {
  true_pi: "transformer_true_pi.onnx",
  csprng_backdoor: "transformer_csprng_backdoor.onnx",
  champernowne: "transformer_champernowne.onnx",
  e_cf: "transformer_e_cf.onnx",
};

let ortPromise: Promise<typeof OrtType> | null = null;
let configuredBase: string | null = null;
const sessions = new Map<OnnxModelKey, Promise<OrtType.InferenceSession>>();
const loadedKeys = new Set<OnnxModelKey>();

async function getOrt(baseUrl: string): Promise<typeof OrtType> {
  if (!ortPromise) {
    ortPromise = import("onnxruntime-web/wasm");
  }
  const ort = await ortPromise;
  if (configuredBase !== baseUrl) {
    ort.env.wasm.numThreads = 1;
    ort.env.wasm.simd = true;
    ort.env.wasm.wasmPaths = `${baseUrl}ort/`;
    configuredBase = baseUrl;
  }
  return ort;
}

async function getSession(baseUrl: string, key: OnnxModelKey): Promise<OrtType.InferenceSession> {
  const cached = sessions.get(key);
  if (cached) return cached;
  const promise = (async () => {
    const ort = await getOrt(baseUrl);
    const res = await fetch(`${baseUrl}models/${MODEL_FILES[key]}`);
    if (!res.ok) {
      throw new Error(`Не удалось загрузить ONNX-модель ${key} (HTTP ${res.status})`);
    }
    const buffer = await res.arrayBuffer();
    const sess = await ort.InferenceSession.create(new Uint8Array(buffer), {
      executionProviders: ["wasm"],
      graphOptimizationLevel: "all",
    });
    loadedKeys.add(key);
    return sess;
  })().catch((err) => {
    sessions.delete(key);
    throw err;
  });
  sessions.set(key, promise);
  return promise;
}

async function buildTensor(baseUrl: string, windows: number[][]): Promise<OrtType.Tensor> {
  const ort = await getOrt(baseUrl);
  const seqLen = 64;
  const arr = new BigInt64Array(windows.length * seqLen);
  for (let b = 0; b < windows.length; b++) {
    const win = windows[b];
    const off = b * seqLen;
    for (let i = 0; i < seqLen; i++) arr[off + i] = BigInt(win[i] ?? 0);
  }
  return new ort.Tensor("int64", arr, [windows.length, seqLen]);
}

function extractTopLags(profile: number[], topK = 6): OnnxLagWeight[] {
  const items = profile.map((w, idx) => ({ lag: 64 - idx, weight: w }));
  items.sort((a, b) => b.weight - a.weight);
  return items.slice(0, topK);
}

async function runSingle(baseUrl: string, key: OnnxModelKey, context64: number[]): Promise<OnnxSinglePrediction> {
  const session = await getSession(baseUrl, key);
  const inputTensor = await buildTensor(baseUrl, [context64]);
  const outputs = await session.run({ tokens: inputTensor });
  try {
    const probsData = outputs.probs.data as Float32Array;
    const attnData = outputs.attn_last.data as Float32Array;
    const attnDims = outputs.attn_last.dims;
    const vocab = Number(outputs.probs.dims[1] ?? probsData.length);
    const probs = Array.from(probsData.slice(0, vocab));
    let pred = 0;
    for (let i = 1; i < probs.length; i++) if (probs[i] > probs[pred]) pred = i;

    const nLayers = Number(attnDims[1] ?? 3);
    const nHeads = Number(attnDims[2] ?? 4);
    const seqLen = Number(attnDims[3] ?? 64);
    const attnLast: number[][][] = [];
    const lagProfile = new Array<number>(seqLen).fill(0);

    for (let l = 0; l < nLayers; l++) {
      const headsArr: number[][] = [];
      for (let h = 0; h < nHeads; h++) {
        const start = (l * nHeads + h) * seqLen;
        const row = Array.from(attnData.slice(start, start + seqLen));
        headsArr.push(row);
        for (let i = 0; i < seqLen; i++) if (row[i] > lagProfile[i]) lagProfile[i] = row[i];
      }
      attnLast.push(headsArr);
    }
    const sumProf = lagProfile.reduce((a, b) => a + b, 0) || 1;
    const normProfile = lagProfile.map((v) => v / sumProf);
    return {
      probs,
      pred,
      confidence: probs[pred] ?? 0,
      attnLast,
      lagProfile: normProfile,
      topLags: extractTopLags(normProfile, 6),
    };
  } finally {
    inputTensor.dispose?.();
    outputs.probs?.dispose?.();
    outputs.attn_last?.dispose?.();
  }
}

async function runProbsOnly(baseUrl: string, key: OnnxModelKey, context64: number[]): Promise<number[]> {
  const session = await getSession(baseUrl, key);
  const inputTensor = await buildTensor(baseUrl, [context64]);
  const outputs = await session.run({ tokens: inputTensor });
  try {
    const probsData = outputs.probs.data as Float32Array;
    const vocab = Number(outputs.probs.dims[1] ?? probsData.length);
    return Array.from(probsData.slice(0, vocab));
  } finally {
    inputTensor.dispose?.();
    outputs.probs?.dispose?.();
    outputs.attn_last?.dispose?.();
  }
}

async function runBatch(
  req: Extract<WorkerRequest, { op: "batch" }>,
  postProgress: (done: number, total: number) => void,
): Promise<OnnxBatchResult> {
  const t0 = performance.now();
  const session = await getSession(req.baseUrl, req.key);
  const total = req.windows.length;
  const predictions = new Array<number>(total);
  const confidences = new Array<number>(total);
  const windowProfiles: number[][] = new Array(total);
  let correctCount = 0;

  for (let start = 0; start < total; start += req.batchSize) {
    const end = Math.min(total, start + req.batchSize);
    const slice = req.windows.slice(start, end);
    const inputTensor = await buildTensor(req.baseUrl, slice);
    const outputs = await session.run({ tokens: inputTensor });
    try {
      const probsData = outputs.probs.data as Float32Array;
      const attnData = outputs.attn_last.data as Float32Array;
      const vocab = Number(outputs.probs.dims[1] ?? 10);
      const nLayers = Number(outputs.attn_last.dims[1] ?? 3);
      const nHeads = Number(outputs.attn_last.dims[2] ?? 4);
      const seqLen = Number(outputs.attn_last.dims[3] ?? 64);

      for (let b = 0; b < slice.length; b++) {
        const idx = start + b;
        const pOff = b * vocab;
        let pred = 0;
        for (let v = 1; v < vocab; v++) if (probsData[pOff + v] > probsData[pOff + pred]) pred = v;
        predictions[idx] = pred;
        confidences[idx] = probsData[pOff + pred];
        if (pred === req.targets[idx]) correctCount += 1;

        const prof = new Array<number>(seqLen).fill(0);
        const bOff = b * nLayers * nHeads * seqLen;
        for (let l = 0; l < nLayers; l++) {
          for (let h = 0; h < nHeads; h++) {
            const rStart = bOff + (l * nHeads + h) * seqLen;
            for (let i = 0; i < seqLen; i++) if (attnData[rStart + i] > prof[i]) prof[i] = attnData[rStart + i];
          }
        }
        const pSum = prof.reduce((a, x) => a + x, 0) || 1;
        windowProfiles[idx] = prof.map((x) => x / pSum);
      }
    } finally {
      inputTensor.dispose?.();
      outputs.probs?.dispose?.();
      outputs.attn_last?.dispose?.();
    }
    postProgress(end, total);
  }

  const highIdx: number[] = [];
  for (let i = 0; i < total; i++) if (confidences[i] >= 0.45) highIdx.push(i);
  const srcIdx = highIdx.length > 0 ? highIdx : Array.from({ length: total }, (_, i) => i);
  const peakLagProfile = new Array<number>(64).fill(0);
  for (const i of srcIdx) for (let p = 0; p < 64; p++) peakLagProfile[p] += windowProfiles[i][p];
  const aggSum = peakLagProfile.reduce((a, b) => a + b, 0) || 1;
  for (let p = 0; p < 64; p++) peakLagProfile[p] /= aggSum;

  const anomalies: OnnxBatchResult["anomalies"] = [];
  for (let i = 0; i < total; i++) {
    if (confidences[i] >= 0.35) {
      anomalies.push({
        windowIdx: i,
        targetPos: req.baseOffset + i,
        pred: predictions[i],
        actual: req.targets[i],
        confidence: confidences[i],
        topLags: extractTopLags(windowProfiles[i], 3),
      });
    }
  }
  anomalies.sort((a, b) => b.confidence - a.confidence);

  return {
    modelKey: req.key,
    elapsedMs: Math.round(performance.now() - t0),
    windowsScanned: total,
    predictions,
    confidences,
    peakLagProfile,
    topLags: extractTopLags(peakLagProfile, 6),
    anomalies: anomalies.slice(0, 12),
    overallAcc: total > 0 ? correctCount / total : 0,
  };
}

const workerScope = globalThis as unknown as {
  postMessage: (message: unknown) => void;
  addEventListener: (type: "message", listener: (ev: MessageEvent<WorkerRequest>) => void) => void;
};

workerScope.addEventListener("message", (ev: MessageEvent<WorkerRequest>) => {
  const req = ev.data;
  void (async () => {
    try {
      let data: OnnxSinglePrediction | number[] | OnnxBatchResult;
      if (req.op === "single") {
        data = await runSingle(req.baseUrl, req.key, req.context64);
      } else if (req.op === "probs") {
        data = await runProbsOnly(req.baseUrl, req.key, req.context64);
      } else {
        data = await runBatch(req, (done, total) => {
          workerScope.postMessage({ id: req.id, kind: "progress", done, total });
        });
      }
      workerScope.postMessage({
        id: req.id,
        kind: "result",
        data,
        loadedKeys: Array.from(loadedKeys),
      });
    } catch (err) {
      workerScope.postMessage({
        id: req.id,
        kind: "error",
        message: err instanceof Error ? err.message : String(err),
      });
    }
  })();
});
