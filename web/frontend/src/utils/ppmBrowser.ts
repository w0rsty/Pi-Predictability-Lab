// Компактный PPM-C компрессор для браузера (порядки 0..maxOrder со сбегом u / (c + u))

interface PpmContextNode {
  total: number;
  unique: number;
  counts: Map<number, number>;
}

export interface BrowserPpmResult {
  ppmAcc: number;
  ppmBits: number;
}

function buildPpmOrders(
  trainSeq: number[],
  radix: number,
  maxOrder: number,
): Array<Map<string, PpmContextNode>> {
  const orders: Array<Map<string, PpmContextNode>> = Array.from(
    { length: maxOrder + 1 },
    () => new Map<string, PpmContextNode>(),
  );
  const trainLen = trainSeq.length;
  for (let pos = 0; pos < trainLen; pos++) {
    const tok = trainSeq[pos];
    if (tok < 0 || tok >= radix) continue;
    let ctxKey = "";
    const topOrder = Math.min(maxOrder, pos);
    for (let ord = 0; ord <= topOrder; ord++) {
      if (ord > 0) {
        const prevTok = trainSeq[pos - ord];
        ctxKey = ord === 1 ? String(prevTok) : `${prevTok},${ctxKey}`;
      }
      const tbl = orders[ord];
      let node = tbl.get(ctxKey);
      if (!node) {
        node = { total: 0, unique: 0, counts: new Map<number, number>() };
        tbl.set(ctxKey, node);
      }
      const prevCnt = node.counts.get(tok) ?? 0;
      if (prevCnt === 0) node.unique += 1;
      node.counts.set(tok, prevCnt + 1);
      node.total += 1;
    }
  }
  return orders;
}

function predictPpmStep(
  digits: number[],
  pos: number,
  radix: number,
  maxOrder: number,
  orders: Array<Map<string, PpmContextNode>>,
  probsBuf: Float64Array,
  excludedBuf: Uint8Array,
): void {
  probsBuf.fill(0);
  excludedBuf.fill(0);
  let remainingMass = 1.0;
  let excludedCount = 0;
  let ctxKey = "";
  const ctxKeys: string[] = [""];
  const topOrder = Math.min(maxOrder, pos);

  for (let ord = 1; ord <= topOrder; ord++) {
    const prevTok = digits[pos - ord];
    ctxKey = ord === 1 ? String(prevTok) : `${prevTok},${ctxKey}`;
    ctxKeys.push(ctxKey);
  }

  for (let ord = topOrder; ord >= 0 && remainingMass > 1e-12; ord--) {
    const node = orders[ord].get(ctxKeys[ord]);
    if (!node || node.total === 0) continue;

    let effTotal = 0;
    let effUnique = 0;
    for (const [sym, cnt] of node.counts) {
      if (excludedBuf[sym] === 0 && cnt > 0) {
        effTotal += cnt;
        effUnique += 1;
      }
    }
    if (effTotal === 0 || effUnique === 0) continue;

    const denom = effTotal + effUnique;
    const hitScale = remainingMass / denom;
    for (const [sym, cnt] of node.counts) {
      if (excludedBuf[sym] === 0 && cnt > 0) {
        probsBuf[sym] += cnt * hitScale;
        excludedBuf[sym] = 1;
        excludedCount += 1;
      }
    }
    remainingMass *= effUnique / denom;
  }

  const unexcluded = Math.max(1, radix - excludedCount);
  const tailProb = remainingMass / unexcluded;
  for (let s = 0; s < radix; s++) {
    if (excludedBuf[s] === 0) probsBuf[s] += tailProb;
  }
}

export function computeBrowserPpmC(
  digits: number[],
  radix: number,
  maxOrder = 6,
): BrowserPpmResult {
  const n = digits.length;
  const fallbackBits = Math.log2(Math.max(2, radix));
  if (n < 40) return { ppmAcc: 1 / Math.max(2, radix), ppmBits: fallbackBits };

  const splitIdx = Math.max(20, Math.floor(n * 0.8));
  const trainStart = Math.max(0, splitIdx - 12_000);
  const trainSlice = digits.slice(trainStart, splitIdx);
  const effOrder = Math.min(maxOrder, 6);
  const orders = buildPpmOrders(trainSlice, radix, effOrder);

  const testEnd = Math.min(n, splitIdx + 2_500);
  const probsBuf = new Float64Array(radix);
  const excludedBuf = new Uint8Array(radix);
  let hits = 0;
  let ceSum = 0;
  let tested = 0;

  for (let pos = splitIdx; pos < testEnd; pos++) {
    const target = digits[pos];
    if (target < 0 || target >= radix) continue;
    predictPpmStep(digits, pos, radix, effOrder, orders, probsBuf, excludedBuf);
    let bestSym = 0;
    for (let s = 1; s < radix; s++) {
      if (probsBuf[s] > probsBuf[bestSym]) bestSym = s;
    }
    if (bestSym === target) hits += 1;
    ceSum -= Math.log(Math.max(probsBuf[target], 1e-12));
    tested += 1;
  }

  return {
    ppmAcc: tested > 0 ? hits / tested : 1 / Math.max(2, radix),
    ppmBits: tested > 0 ? ceSum / tested / Math.LN2 : fallbackBits,
  };
}

export function predictBrowserPpmProbs(
  history: number[],
  radix: number,
  maxOrder = 6,
): number[] {
  const safeRadix = Math.max(2, radix);
  if (history.length === 0) {
    return new Array<number>(safeRadix).fill(1 / safeRadix);
  }
  const slice = history.slice(-12_000);
  const effOrder = Math.min(maxOrder, 6, slice.length);
  const orders = buildPpmOrders(slice, safeRadix, effOrder);
  const probsBuf = new Float64Array(safeRadix);
  const excludedBuf = new Uint8Array(safeRadix);
  predictPpmStep(slice, slice.length, safeRadix, effOrder, orders, probsBuf, excludedBuf);
  let sum = 0;
  for (let i = 0; i < safeRadix; i++) sum += probsBuf[i];
  const norm = sum > 0 ? sum : 1;
  const out = new Array<number>(safeRadix);
  for (let i = 0; i < safeRadix; i++) out[i] = probsBuf[i] / norm;
  return out;
}
