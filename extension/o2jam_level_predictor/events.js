/**
 * Exact JavaScript port of o2calc/parser.py (7K .osu) and o2calc/events.py (82-dim 1ms events).
 */

const N_LANES = 7;
const LANE_FEAT_DIM = 10;
const GLOBAL_FEAT_DIM = 12;
export const EV_FEAT_DIM = N_LANES * LANE_FEAT_DIM + GLOBAL_FEAT_DIM; // 82
const BIN_MS = 500;
const INV_FAR = 100.0 / (1e6 + 25.0);

function rint(x) {
  const f = Math.floor(x);
  const d = x - f;
  if (d < 0.5) return f;
  if (d > 0.5) return f + 1;
  return (f & 1) === 0 ? f : f + 1;
}

function lowerBound(arr, target) {
  let lo = 0;
  let hi = arr.length;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (arr[mid] < target) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

function upperBound(arr, target) {
  let lo = 0;
  let hi = arr.length;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (arr[mid] <= target) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

export function parseOsuText(osuText, { minNotes = 5 } = {}) {
  const lines = osuText.split(/\r?\n/);
  let mode = null;
  let circleSize = null;
  let title = "";
  let version = "";
  let isHitObjects = false;
  const hitObjects = [];

  for (let i = 0; i < lines.length; i++) {
    const stripped = lines[i].trim();
    if (!stripped) continue;

    if (stripped === "[HitObjects]") {
      const csNum = parseInt(circleSize, 10);
      if (mode !== "3" || csNum !== 7) {
        return { is7KMania: false, circleSize: Number.isFinite(csNum) ? csNum : (circleSize || "?") };
      }
      isHitObjects = true;
      continue;
    }

    if (!isHitObjects) {
      if (stripped.startsWith("Mode:")) mode = stripped.slice(5).trim();
      else if (stripped.startsWith("CircleSize:")) circleSize = stripped.slice(11).trim();
      else if (stripped.startsWith("Title:")) title = stripped.slice(6).trim();
      else if (stripped.startsWith("Version:")) version = stripped.slice(8).trim();
    } else {
      if (stripped.startsWith("[")) break;
      const parts = stripped.split(",");
      if (parts.length >= 4) {
        const x = Number(parts[0]);
        const t = Number(parts[2]);
        const nType = parseInt(parts[3], 10);
        if (!Number.isFinite(x) || !Number.isFinite(t) || !Number.isFinite(nType)) continue;
        const col = Math.min(Math.max(Math.floor((x * 7) / 512), 0), 6);
        let endT = t;
        if ((nType & 128) && parts.length > 5) {
          const parsedEnd = Number(parts[5].split(":")[0]);
          if (Number.isFinite(parsedEnd) && parsedEnd > t) endT = parsedEnd;
        }
        hitObjects.push([t, endT, col]);
      }
    }
  }

  const csNum = parseInt(circleSize, 10);
  if (mode !== "3" || csNum !== 7) {
    return { is7KMania: false, circleSize: Number.isFinite(csNum) ? csNum : (circleSize || "?") };
  }

  if (hitObjects.length < minNotes) {
    return { is7KMania: true, error: `Too few notes (< ${minNotes})` };
  }

  hitObjects.sort((a, b) => a[0] - b[0] || a[1] - b[1] || a[2] - b[2]);
  const firstT = hitObjects[0][0];
  const n = hitObjects.length;
  const starts = new Float32Array(n);
  const ends = new Float32Array(n);
  const cols = new Uint8Array(n);
  let maxEnd = 0;

  for (let i = 0; i < n; i++) {
    const sf = hitObjects[i][0] - firstT;
    let ef = hitObjects[i][1] - firstT;
    if (ef < sf) ef = sf;
    starts[i] = sf;
    ends[i] = ef;
    cols[i] = hitObjects[i][2];
    if (ends[i] > maxEnd) maxEnd = ends[i];
  }

  return {
    is7KMania: true,
    title,
    version,
    starts,
    ends,
    cols,
    durationMs: maxEnd,
    noteCount: n,
  };
}

export function notesToEvents(starts, ends, cols, rate = 1.0) {
  const nNotes = starts.length;
  if (nNotes === 0) {
    return {
      evFeat: new Float32Array(EV_FEAT_DIM),
      evBinIdx: new BigInt64Array(1),
      nEv: 1,
      nBins: 1,
    };
  }

  const r = Number.isFinite(rate) && rate > 0 ? rate : 1.0;
  const sF = new Float64Array(nNotes);
  const eF = new Float64Array(nNotes);
  const sMs = new Int32Array(nNotes);
  const eMs = new Int32Array(nNotes);
  const isLn = new Uint8Array(nNotes);
  let lnCount = 0;

  for (let i = 0; i < nNotes; i++) {
    const sf = starts[i] / r;
    const ef = ends[i] / r;
    sF[i] = sf;
    eF[i] = ef;
    const sm = rint(sf);
    sMs[i] = sm;
    if (ef > sf) {
      isLn[i] = 1;
      lnCount++;
      const em = rint(ef);
      eMs[i] = em > sm + 1 ? em : sm + 1;
    } else {
      eMs[i] = sm;
    }
  }

  // Build sorted unique event timestamps (1ms)
  const rawTs = new Int32Array(nNotes + lnCount);
  let p = 0;
  for (let i = 0; i < nNotes; i++) rawTs[p++] = sMs[i];
  for (let i = 0; i < nNotes; i++) {
    if (isLn[i]) rawTs[p++] = eMs[i];
  }
  rawTs.sort();

  let nEv = 0;
  for (let i = 0; i < rawTs.length; i++) {
    if (i === 0 || rawTs[i] !== rawTs[i - 1]) nEv++;
  }
  const evTimesInt = new Int32Array(nEv);
  let u = 0;
  for (let i = 0; i < rawTs.length; i++) {
    if (i === 0 || rawTs[i] !== rawTs[i - 1]) evTimesInt[u++] = rawTs[i];
  }

  const evFeat = new Float32Array(nEv * EV_FEAT_DIM);
  const holdDiff = new Int32Array((nEv + 1) * N_LANES);

  for (let i = 0; i < nNotes; i++) {
    const c = cols[i];
    const si = lowerBound(evTimesInt, sMs[i]);
    const sBase = si * EV_FEAT_DIM + c * LANE_FEAT_DIM;

    if (!isLn[i]) {
      evFeat[sBase] = 1.0; // is_tap
    } else {
      const ei = lowerBound(evTimesInt, eMs[i]);
      const eBase = ei * EV_FEAT_DIM + c * LANE_FEAT_DIM;
      const dur = Math.max(eF[i] - sF[i], 1.0);
      const durLog = Math.log1p(dur / 100.0);
      const shortFlag = Math.exp(-dur / 70.0);

      evFeat[sBase + 1] = 1.0; // is_ln_head
      evFeat[eBase + 2] = 1.0; // is_ln_tail

      if (durLog > evFeat[sBase + 4]) evFeat[sBase + 4] = durLog;
      if (durLog > evFeat[eBase + 4]) evFeat[eBase + 4] = durLog;
      if (shortFlag > evFeat[sBase + 5]) evFeat[sBase + 5] = shortFlag;
      if (shortFlag > evFeat[eBase + 5]) evFeat[eBase + 5] = shortFlag;

      if (ei > si + 1) {
        holdDiff[(si + 1) * N_LANES + c] += 1;
        holdDiff[ei * N_LANES + c] -= 1;
      }
    }
  }

  // Prefix sum active holds per lane
  const runningHold = new Int32Array(N_LANES);
  const totalHold = new Float32Array(nEv);
  for (let t = 0; t < nEv; t++) {
    const rowOff = t * EV_FEAT_DIM;
    const hOff = t * N_LANES;
    let sumH = 0;
    for (let c = 0; c < N_LANES; c++) {
      runningHold[c] += holdDiff[hOff + c];
      if (runningHold[c] > 0) {
        evFeat[rowOff + c * LANE_FEAT_DIM + 3] = 1.0;
        sumH += 1;
      }
    }
    totalHold[t] = sumH;
  }

  // Per-lane unbounded inter-event intervals & pinned-finger tension
  for (let c = 0; c < N_LANES; c++) {
    const cOff = c * LANE_FEAT_DIM;
    let lastPress = -1;
    let lastRel = -1;
    let prevAct = -1;

    for (let t = 0; t < nEv; t++) {
      const base = t * EV_FEAT_DIM + cOff;
      const isPress = evFeat[base] > 0 || evFeat[base + 1] > 0;
      const isRel = evFeat[base + 2] > 0;
      if (isPress || isRel) {
        if (lastPress >= 0) {
          evFeat[base + 6] = 100.0 / (evTimesInt[t] - evTimesInt[lastPress] + 25.0);
        } else {
          evFeat[base + 6] = INV_FAR;
        }
        if (prevAct >= 0) {
          evFeat[prevAct * EV_FEAT_DIM + cOff + 8] = 100.0 / (evTimesInt[t] - evTimesInt[prevAct] + 25.0);
        }
        if (isPress) {
          if (lastRel >= 0) {
            evFeat[base + 7] = 100.0 / (evTimesInt[t] - evTimesInt[lastRel] + 25.0);
          } else {
            evFeat[base + 7] = INV_FAR;
          }
        }
        evFeat[base + 9] = (totalHold[t] - evFeat[base + 3]) / 6.0;
        prevAct = t;
      }
      if (isPress) lastPress = t;
      if (isRel) lastRel = t;
    }
    if (prevAct >= 0) {
      evFeat[prevAct * EV_FEAT_DIM + cOff + 8] = INV_FAR;
    }
  }

  // 12 mirror-invariant globals + sliding [t - 250ms, t + 250ms] prefix sums
  const csP = new Float64Array(nEv + 1);
  const csR = new Float64Array(nEv + 1);
  const csH = new Float64Array(nEv + 1);
  const gOffset = N_LANES * LANE_FEAT_DIM;

  for (let t = 0; t < nEv; t++) {
    const rowOff = t * EV_FEAT_DIM;
    const gBase = rowOff + gOffset;
    let nPress = 0;
    let nRel = 0;
    for (let c = 0; c < N_LANES; c++) {
      const b = rowOff + c * LANE_FEAT_DIM;
      if (evFeat[b] > 0 || evFeat[b + 1] > 0) nPress++;
      if (evFeat[b + 2] > 0) nRel++;
    }
    const nHold = totalHold[t];

    const dtPrev = t === 0 ? 5000.0 : Math.min(Math.max(evTimesInt[t] - evTimesInt[t - 1], 1.0), 5000.0);
    const dtNext = t === nEv - 1 ? 5000.0 : Math.min(Math.max(evTimesInt[t + 1] - evTimesInt[t], 1.0), 5000.0);

    evFeat[gBase + 0] = Math.log1p(dtPrev / 50.0);
    evFeat[gBase + 1] = 100.0 / (dtPrev + 20.0);
    evFeat[gBase + 2] = Math.log1p(dtNext / 50.0);
    evFeat[gBase + 3] = 100.0 / (dtNext + 20.0);
    evFeat[gBase + 4] = nPress / 7.0;
    evFeat[gBase + 5] = nRel / 7.0;
    evFeat[gBase + 6] = nHold / 7.0;
    evFeat[gBase + 7] = nRel > 0 && (nPress > 0 || nHold > 0) ? 1.0 : 0.0;

    csP[t + 1] = csP[t] + nPress;
    csR[t + 1] = csR[t] + nRel;
    csH[t + 1] = csH[t] + nHold;
  }

  let left = 0;
  let right = 0;
  const evBinIdx = new BigInt64Array(nEv);
  const t0 = evTimesInt[0];
  for (let t = 0; t < nEv; t++) {
    const ti = evTimesInt[t];
    while (left < nEv && evTimesInt[left] < ti - 250) left++;
    while (right < nEv && evTimesInt[right] <= ti + 250) right++;
    const winCnt = Math.max(right - left, 1);
    const gBase = t * EV_FEAT_DIM + gOffset;
    evFeat[gBase + 8] = (csP[right] - csP[left]) / 10.0;
    evFeat[gBase + 9] = (csR[right] - csR[left]) / 10.0;
    evFeat[gBase + 10] = winCnt / 10.0;
    evFeat[gBase + 11] = (csH[right] - csH[left]) / winCnt / 7.0;
    evBinIdx[t] = BigInt(Math.floor((ti - t0) / BIN_MS));
  }

  const nBins = Number(evBinIdx[nEv - 1]) + 1;
  return { evFeat, evBinIdx, nEv, nBins };
}
