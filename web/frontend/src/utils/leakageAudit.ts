// Живой браузерный аудит утечки перекрывающихся окон при shuffle=True vs честного сплита

export interface LeakageInspectionExample {
  testIdx: number;
  matchedTrainIdx: number | null;
  shift: number | null;
  testContext: number[];
  trainContext: number[] | null;
  target: number;
  predicted: number;
  isHit: boolean;
  isLeaked: boolean;
}

export interface LeakageAuditResult {
  mode: "shuffle" | "chronological";
  windowSize: number;
  totalWindows: number;
  trainCount: number;
  testCount: number;
  accuracy: number;
  leakedCount: number;
  leakRate: number;
  overlapDigits: number;
  examples: LeakageInspectionExample[];
}

function createRng(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s += 0x6d2b79f5;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t ^= t + Math.imul(t ^ (t >>> 7), 61 | t);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function encodeSlice(digits: number[], start: number, len: number): string {
  let out = "";
  for (let i = 0; i < len; i++) {
    out += String.fromCharCode(48 + (digits[start + i] ?? 0));
  }
  return out;
}

function splitWindowIndices(
  digitsLen: number,
  windowSize: number,
  mode: "shuffle" | "chronological",
  seed: number,
): { totalWindows: number; trainIndices: number[]; testIndices: number[] } {
  const totalWindows = Math.max(0, digitsLen - windowSize);
  const split = Math.floor(totalWindows * 0.8);
  if (mode === "chronological") {
    const trainEnd = Math.max(0, split - windowSize);
    const trainIndices = Array.from({ length: trainEnd }, (_, i) => i);
    const testIndices = Array.from({ length: totalWindows - split }, (_, i) => split + i);
    return { totalWindows, trainIndices, testIndices };
  }
  const all = Array.from({ length: totalWindows }, (_, i) => i);
  const rand = createRng(seed);
  for (let i = all.length - 1; i > 0; i--) {
    const j = Math.floor(rand() * (i + 1));
    [all[i], all[j]] = [all[j], all[i]];
  }
  return {
    totalWindows,
    trainIndices: all.slice(0, split),
    testIndices: all.slice(split),
  };
}

function buildTrainLookup(
  digits: number[],
  trainIndices: number[],
  windowSize: number,
): {
  shiftMaps: Map<number, Map<string, { trainIdx: number; target: number }>>;
  bigramArgmax: number[];
} {
  const shiftMaps = new Map<number, Map<string, { trainIdx: number; target: number }>>();
  const shifts = [1, 2].filter((s) => windowSize - s >= 5);
  if (windowSize <= 16) shifts.push(0);

  for (const s of shifts) {
    const prefixLen = windowSize - s;
    const map = new Map<string, { trainIdx: number; target: number }>();
    for (const j of trainIndices) {
      const key = encodeSlice(digits, j, prefixLen);
      if (!map.has(key)) {
        map.set(key, { trainIdx: j, target: digits[j + prefixLen] ?? 0 });
      }
    }
    shiftMaps.set(s, map);
  }

  const counts = Array.from({ length: 10 }, () => new Array<number>(10).fill(0));
  for (const j of trainIndices) {
    const prev = digits[j + windowSize - 1] ?? 0;
    const tgt = digits[j + windowSize] ?? 0;
    if (prev >= 0 && prev < 10 && tgt >= 0 && tgt < 10) counts[prev][tgt] += 1;
  }
  const bigramArgmax = counts.map((row) => {
    let best = 0;
    for (let d = 1; d < 10; d++) if (row[d] > row[best]) best = d;
    return best;
  });

  return { shiftMaps, bigramArgmax };
}

export function runWindowLeakageAudit(
  digits: number[],
  windowSize: number,
  mode: "shuffle" | "chronological",
  seed = 42,
): LeakageAuditResult {
  const L = Math.max(6, Math.min(128, Math.floor(windowSize)));
  const { totalWindows, trainIndices, testIndices } = splitWindowIndices(digits.length, L, mode, seed);
  const { shiftMaps, bigramArgmax } = buildTrainLookup(digits, trainIndices, L);
  const shiftsOrder = Array.from(shiftMaps.keys()).sort((a, b) => a - b);
  const lookupOrder = [
    ...shiftsOrder.filter((s) => s > 0),
    ...shiftsOrder.filter((s) => s === 0),
  ];

  let hits = 0;
  let leakedCount = 0;
  let shiftSum = 0;
  const leakedExamples: LeakageInspectionExample[] = [];
  const cleanExamples: LeakageInspectionExample[] = [];

  for (const i of testIndices) {
    const target = digits[i + L] ?? 0;
    let match: { trainIdx: number; target: number; shift: number } | null = null;
    for (const s of lookupOrder) {
      const key = encodeSlice(digits, i + s, L - s);
      const found = shiftMaps.get(s)?.get(key);
      if (found) {
        match = { trainIdx: found.trainIdx, target: found.target, shift: s };
        break;
      }
    }

    const predicted = match ? match.target : bigramArgmax[digits[i + L - 1] ?? 0] ?? 0;
    const isHit = predicted === target;
    const isLeaked = match !== null;
    if (isHit) hits += 1;
    if (isLeaked && match) {
      leakedCount += 1;
      shiftSum += L - match.shift;
    }

    const bucket = isLeaked ? leakedExamples : cleanExamples;
    if (bucket.length < 8) {
      bucket.push({
        testIdx: i,
        matchedTrainIdx: match ? match.trainIdx : null,
        shift: match ? match.shift : null,
        testContext: digits.slice(i, i + L),
        trainContext: match ? digits.slice(match.trainIdx, match.trainIdx + L) : null,
        target,
        predicted,
        isHit,
        isLeaked,
      });
    }
  }

  const examples = (leakedExamples.length > 0 ? leakedExamples : cleanExamples).slice(0, 8);
  const testCount = Math.max(1, testIndices.length);
  return {
    mode,
    windowSize: L,
    totalWindows,
    trainCount: trainIndices.length,
    testCount: testIndices.length,
    accuracy: hits / testCount,
    leakedCount,
    leakRate: leakedCount / testCount,
    overlapDigits: leakedCount > 0 ? Math.round(shiftSum / leakedCount) : 0,
    examples,
  };
}
