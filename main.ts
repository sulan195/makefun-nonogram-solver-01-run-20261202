import { mkdirSync, readFileSync, readdirSync, statSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

const BRANCH_CAP = 64;

// Module-level reusable scratch buffers for sequential line DP operations.
let sEmptyBefore = new Int32Array(128);
let sFilledBefore = new Int32Array(128);
let sFillMark = new Int32Array(128);
let sCanEmpty = new Uint8Array(128);
let sFwd = new Uint8Array(8192);
let sBwd = new Uint8Array(8192);
let sCountDp = new Int32Array(8192);

// Reusable scratch buffers for lineSolve (never invoked re-entrantly).
let lsRowIn = new Int8Array(0);
let lsRowOut = new Int8Array(0);
let lsColIn = new Int8Array(0);
let lsColOut = new Int8Array(0);
let lsRowDirty = new Uint8Array(0);
let lsColDirty = new Uint8Array(0);

// Reusable scratch buffers for branchLine.
let brRowBuf = new Int8Array(0);
let brColBuf = new Int8Array(0);

function ensureScratch(L, k) {
  if (sEmptyBefore.length < L + 2) {
    const cap = (L + 2) * 2;
    sEmptyBefore = new Int32Array(cap);
    sFilledBefore = new Int32Array(cap);
    sFillMark = new Int32Array(cap);
    sCanEmpty = new Uint8Array(cap);
  }
  const needFwd = (k + 1) * (L + 1);
  if (sFwd.length < needFwd) {
    sFwd = new Uint8Array(needFwd * 2);
  }
  const needBwd = (k + 1) * (L + 2);
  if (sBwd.length < needBwd) {
    sBwd = new Uint8Array(needBwd * 2);
  }
  if (sCountDp.length < needFwd) {
    sCountDp = new Int32Array(needFwd * 2);
  }
}

function ensureLineSolveBuffers(W, H) {
  if (lsRowIn.length !== W) {
    lsRowIn = new Int8Array(W);
    lsRowOut = new Int8Array(W);
    lsColDirty = new Uint8Array(W);
  }
  if (lsColIn.length !== H) {
    lsColIn = new Int8Array(H);
    lsColOut = new Int8Array(H);
    lsRowDirty = new Uint8Array(H);
  }
}

function noEmpty(a, b) {
  return sEmptyBefore[b] === sEmptyBefore[a];
}

function noFilled(a, b) {
  return sFilledBefore[b] === sFilledBefore[a];
}

// Extract puzzle dimensions defensively from line 1 even if clue lines are malformed.
function parseDimensions(text) {
  const nl = text.indexOf('\n');
  const firstLine = (nl === -1 ? text : text.slice(0, nl)).trim();
  if (firstLine === '') return null;
  const parts = firstLine.split(/\s+/);
  if (parts.length < 2) return null;
  if (!/^\d+$/.test(parts[0]) || !/^\d+$/.test(parts[1])) return null;
  const width = Number(parts[0]);
  const height = Number(parts[1]);
  if (!Number.isSafeInteger(width) || !Number.isSafeInteger(height) || width <= 0 || height <= 0) {
    return null;
  }
  return { width, height };
}

function parseClueLine(line) {
  const trimmed = line.trim();
  if (trimmed === '0' || trimmed === '') return [];
  const parts = trimmed.split(/\s+/);
  const clue = new Array(parts.length);
  for (let i = 0; i < parts.length; i++) {
    const tok = parts[i];
    if (!/^\d+$/.test(tok)) {
      throw new Error('Malformed clue token');
    }
    const len = Number(tok);
    if (!Number.isSafeInteger(len) || len <= 0) {
      throw new Error('Invalid block length');
    }
    clue[i] = len;
  }
  return clue;
}

function parsePuzzle(text) {
  if (text.trim() === '') {
    throw new Error('Empty puzzle file');
  }
  const lines = text.split(/\r?\n/);
  const dims = parseDimensions(lines[0]);
  if (dims === null) {
    throw new Error('Invalid puzzle header');
  }
  const { width, height } = dims;
  const required = 1 + height + width;
  // Trim trailing blank lines only beyond the required header + row/column clue lines.
  while (lines.length > required && lines[lines.length - 1].trim() === '') {
    lines.pop();
  }
  if (lines.length < required) {
    throw new Error('Insufficient clue lines');
  }
  const rows = new Array(height);
  for (let y = 0; y < height; y++) {
    rows[y] = parseClueLine(lines[1 + y]);
  }
  const cols = new Array(width);
  for (let x = 0; x < width; x++) {
    cols[x] = parseClueLine(lines[1 + height + x]);
  }
  return { width, height, rows, cols };
}

// Exact single-line solver via forward/backward feasibility DP and difference-array marking.
// Separator rule: adjacent blocks require >= 1 non-FILLED cell between them; blocks cannot
// cover EMPTY cells; existing FILLED cells cannot lie outside blocks.
function solveLine(line, clue, out) {
  const L = line.length;
  const k = clue.length;
  ensureScratch(L, k);

  sEmptyBefore[0] = 0;
  sFilledBefore[0] = 0;
  for (let i = 0; i < L; i++) {
    const cell = line[i];
    sEmptyBefore[i + 1] = sEmptyBefore[i] + (cell === EMPTY ? 1 : 0);
    sFilledBefore[i + 1] = sFilledBefore[i] + (cell === FILLED ? 1 : 0);
  }

  // fwd[j][i] = 1 iff blocks 0..j-1 can fit in prefix line[0..i).
  const strideF = L + 1;
  for (let i = 0; i <= L; i++) {
    sFwd[i] = noFilled(0, i) ? 1 : 0;
  }
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const rowOff = j * strideF;
    const prevOff = (j - 1) * strideF;
    sFwd[rowOff] = 0;
    for (let i = 1; i <= L; i++) {
      let ok = 0;
      if (line[i - 1] !== FILLED && sFwd[rowOff + i - 1] === 1) {
        ok = 1;
      } else {
        const s = i - len;
        if (s >= 0 && noEmpty(s, i)) {
          if (j === 1) {
            if (sFwd[s] === 1) ok = 1;
          } else if (s >= 1 && line[s - 1] !== FILLED && sFwd[prevOff + s - 1] === 1) {
            ok = 1;
          }
        }
      }
      sFwd[rowOff + i] = ok;
    }
  }

  if (sFwd[k * strideF + L] !== 1) {
    return false;
  }

  // bwd[j][i] = 1 iff blocks j..k-1 can fit in suffix line[i..L).
  const strideB = L + 2;
  const baseK = k * strideB;
  for (let i = 0; i <= L; i++) {
    sBwd[baseK + i] = noFilled(i, L) ? 1 : 0;
  }
  sBwd[baseK + L + 1] = 0;

  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const rowOff = j * strideB;
    const nextOff = (j + 1) * strideB;
    sBwd[rowOff + L] = 0;
    sBwd[rowOff + L + 1] = 0;
    for (let i = L - 1; i >= 0; i--) {
      let ok = 0;
      if (line[i] !== FILLED && sBwd[rowOff + i + 1] === 1) {
        ok = 1;
      } else {
        const e = i + len;
        if (e <= L && noEmpty(i, e)) {
          if (j === k - 1) {
            if (sBwd[baseK + e] === 1) ok = 1;
          } else if (e < L && line[e] !== FILLED && sBwd[nextOff + e + 1] === 1) {
            ok = 1;
          }
        }
      }
      sBwd[rowOff + i] = ok;
    }
  }

  // Cell c can be EMPTY iff some split j places 0..j-1 before c and j..k-1 after c.
  for (let c = 0; c < L; c++) {
    let e = 0;
    for (let j = 0; j <= k; j++) {
      if (sFwd[j * strideF + c] === 1 && sBwd[j * strideB + c + 1] === 1) {
        e = 1;
        break;
      }
    }
    sCanEmpty[c] = e;
  }

  // Mark ranges [s, s + len) for every block j and start s that is both left- and right-feasible.
  sFillMark.fill(0, 0, L + 1);
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    const fwdOff = j * strideF;
    const bwdNextOff = (j + 1) * strideB;
    const maxS = L - len;
    for (let s = 0; s <= maxS; s++) {
      const leftOk = j === 0
        ? sFwd[s] === 1
        : (s >= 1 && line[s - 1] !== FILLED && sFwd[fwdOff + s - 1] === 1);
      if (!leftOk) continue;
      const end = s + len;
      const rightOk = j === k - 1
        ? sBwd[baseK + end] === 1
        : (end < L && line[end] !== FILLED && sBwd[bwdNextOff + end + 1] === 1);
      if (!rightOk) continue;
      if (!noEmpty(s, end)) continue;
      sFillMark[s] += 1;
      sFillMark[end] -= 1;
    }
  }

  let cover = 0;
  for (let c = 0; c < L; c++) {
    cover += sFillMark[c];
    if (line[c] === FILLED) {
      out[c] = FILLED;
      continue;
    }
    const f = cover > 0;
    const e = sCanEmpty[c] === 1;
    if (!f && !e) return false;
    out[c] = (f && e) ? UNKNOWN : f ? FILLED : EMPTY;
  }
  return true;
}

function lineMatchesClue(line, clue) {
  const L = line.length;
  const k = clue.length;
  let blockIdx = 0;
  let run = 0;
  for (let i = 0; i < L; i++) {
    if (line[i] === FILLED) {
      run++;
    } else if (run > 0) {
      if (blockIdx >= k || clue[blockIdx] !== run) return false;
      blockIdx++;
      run = 0;
    }
  }
  if (run > 0) {
    if (blockIdx >= k || clue[blockIdx] !== run) return false;
    blockIdx++;
  }
  return blockIdx === k;
}

function verifyGrid(puzzle, grid) {
  const W = puzzle.width;
  const H = puzzle.height;
  for (let y = 0; y < H; y++) {
    const clue = puzzle.rows[y];
    const k = clue.length;
    const base = y * W;
    let blockIdx = 0;
    let run = 0;
    for (let x = 0; x < W; x++) {
      const v = grid[base + x];
      if (v === UNKNOWN) return false;
      if (v === FILLED) {
        run++;
      } else if (run > 0) {
        if (blockIdx >= k || clue[blockIdx] !== run) return false;
        blockIdx++;
        run = 0;
      }
    }
    if (run > 0) {
      if (blockIdx >= k || clue[blockIdx] !== run) return false;
      blockIdx++;
    }
    if (blockIdx !== k) return false;
  }
  for (let x = 0; x < W; x++) {
    const clue = puzzle.cols[x];
    const k = clue.length;
    let blockIdx = 0;
    let run = 0;
    for (let y = 0; y < H; y++) {
      const v = grid[y * W + x];
      if (v === UNKNOWN) return false;
      if (v === FILLED) {
        run++;
      } else if (run > 0) {
        if (blockIdx >= k || clue[blockIdx] !== run) return false;
        blockIdx++;
        run = 0;
      }
    }
    if (run > 0) {
      if (blockIdx >= k || clue[blockIdx] !== run) return false;
      blockIdx++;
    }
    if (blockIdx !== k) return false;
  }
  return true;
}

// Propagate solveLine over dirty rows then dirty columns to a fixed point within work budget.
function lineSolve(puzzle, grid, budget, initRowDirty, initColDirty) {
  const W = puzzle.width;
  const H = puzzle.height;
  ensureLineSolveBuffers(W, H);

  if (initRowDirty) {
    lsRowDirty.set(initRowDirty);
  } else {
    lsRowDirty.fill(1);
  }
  if (initColDirty) {
    lsColDirty.set(initColDirty);
  } else {
    lsColDirty.fill(1);
  }

  let work = 0;
  let keepGoing = true;

  while (keepGoing) {
    keepGoing = false;

    for (let y = 0; y < H; y++) {
      if (lsRowDirty[y] === 0) continue;
      lsRowDirty[y] = 0;

      const rowBase = y * W;
      let unknowns = 0;
      for (let x = 0; x < W; x++) {
        const v = grid[rowBase + x];
        lsRowIn[x] = v;
        if (v === UNKNOWN) unknowns++;
      }

      if (unknowns === 0) {
        if (!lineMatchesClue(lsRowIn, puzzle.rows[y])) {
          return { status: 'contradiction', work, exhausted: false };
        }
        continue;
      }

      if (work >= budget) {
        return { status: 'stuck', work, exhausted: true };
      }
      work++;
      if (!solveLine(lsRowIn, puzzle.rows[y], lsRowOut)) {
        return { status: 'contradiction', work, exhausted: false };
      }

      for (let x = 0; x < W; x++) {
        const nv = lsRowOut[x];
        if (nv !== UNKNOWN && grid[rowBase + x] === UNKNOWN) {
          grid[rowBase + x] = nv;
          lsColDirty[x] = 1;
        }
      }
    }

    for (let x = 0; x < W; x++) {
      if (lsColDirty[x] === 0) continue;
      lsColDirty[x] = 0;

      let unknowns = 0;
      for (let y = 0; y < H; y++) {
        const v = grid[y * W + x];
        lsColIn[y] = v;
        if (v === UNKNOWN) unknowns++;
      }

      if (unknowns === 0) {
        if (!lineMatchesClue(lsColIn, puzzle.cols[x])) {
          return { status: 'contradiction', work, exhausted: false };
        }
        continue;
      }

      if (work >= budget) {
        return { status: 'stuck', work, exhausted: true };
      }
      work++;
      if (!solveLine(lsColIn, puzzle.cols[x], lsColOut)) {
        return { status: 'contradiction', work, exhausted: false };
      }

      for (let y = 0; y < H; y++) {
        const nv = lsColOut[y];
        const idx = y * W + x;
        if (nv !== UNKNOWN && grid[idx] === UNKNOWN) {
          grid[idx] = nv;
          lsRowDirty[y] = 1;
          keepGoing = true;
        }
      }
    }
  }

  const N = W * H;
  for (let i = 0; i < N; i++) {
    if (grid[i] === UNKNOWN) {
      return { status: 'stuck', work, exhausted: false };
    }
  }

  return {
    status: verifyGrid(puzzle, grid) ? 'solved' : 'contradiction',
    work,
    exhausted: false,
  };
}

// Singleton/agreement probing at the search root, yield-capped so DFS is never starved by
// barren sweeps, while recording per-cell propagation gains (gainF, gainE) for fallback branching.
// Cap policy (measured on the practice set, Dec 2026): a sweep is BARREN when it decides fewer
// than 1 cell per 1000 work units. Productive probing (44x43 practice puzzle: every sweep yields
// 6.8+ cells/1000 units, accelerating mid-probe) runs to natural termination; barren probing
// (60x67 practice puzzle: sweeps yielding 5, 1, 1 cells for ~22k units each) is cut as soon as
// the 30% minimum spend is passed, so DFS keeps a real budget. Yield is now evaluated ROLLING
// mid-sweep (two consecutive barren ~4k-unit windows past the floor cut the sweep) instead of
// only at sweep end, where one sweep could burn 22–45k units first. Hard backstop is 95%,
// lowered to 80% for side>50 so DFS keeps at least 20% on the largest puzzles.
function probe(puzzle, grid, budget, skipInit) {
  const W = puzzle.width;
  const H = puzzle.height;
  const N = W * H;
  const side = W > H ? W : H;

  // Yield cap: probe stops after a barren sweep once the 30% minimum spend is passed; the 80%/95%
  // hard backstop only binds when probing stays productive. Cap hits set capped=true, not exhausted.
  const probeFloor = Math.floor(budget * 0.30);
  const probeCap = budget > 0 ? Math.floor(budget * (side > 50 ? 0.80 : 0.95)) : 0;
  let probeSpent = 0;

  // Number of decided cells in the grid (UNKNOWN = 0), used to measure each sweep's yield.
  function decidedCount() {
    let d = 0;
    for (let i = 0; i < N; i++) if (grid[i] !== UNKNOWN) d++;
    return d;
  }

  // Gain arrays (-1 = cell not probed with both trials completing as 'stuck').
  const gainF = new Int32Array(N);
  const gainE = new Int32Array(N);
  gainF.fill(-1);
  gainE.fill(-1);
  const gains = { gainF, gainE };

  if (!skipInit) {
    const init = lineSolve(puzzle, grid, probeCap - probeSpent);
    probeSpent += init.work;
    if (init.exhausted) {
      return { status: 'stuck', work: probeSpent, exhausted: false, capped: true, gains };
    }
    if (init.status !== 'stuck') {
      return { status: init.status, work: probeSpent, exhausted: false, capped: false, gains: null };
    }
  }

  const trialFilled = new Int8Array(N);
  const trialEmpty = new Int8Array(N);
  const singleRowDirty = new Uint8Array(H);
  const singleColDirty = new Uint8Array(W);
  const mergeRowDirty = new Uint8Array(H);
  const mergeColDirty = new Uint8Array(W);
  const rowUnknowns = new Int32Array(H);
  const colUnknowns = new Int32Array(W);

  let moved = true;
  while (moved) {
    moved = false;
    const sweepSpent0 = probeSpent;
    const sweepDecided0 = decidedCount();
    // Rolling-yield state: yield is sampled every ~4k work units inside the sweep.
    let lastCheckSpent = sweepSpent0;
    let lastCheckDecided = sweepDecided0;
    let barrenWindows = 0;

    // Order candidate unknown cells by (row unknowns + col unknowns) ascending, tie-breaking by index.
    rowUnknowns.fill(0);
    colUnknowns.fill(0);
    const candidates = [];
    for (let y = 0; y < H; y++) {
      const base = y * W;
      for (let x = 0; x < W; x++) {
        const idx = base + x;
        if (grid[idx] === UNKNOWN) {
          rowUnknowns[y]++;
          colUnknowns[x]++;
          candidates.push(idx);
        }
      }
    }
    candidates.sort((a, b) => {
      const ay = (a / W) | 0;
      const by = (b / W) | 0;
      const sa = rowUnknowns[ay] + colUnknowns[a - ay * W];
      const sb = rowUnknowns[by] + colUnknowns[b - by * W];
      return sa !== sb ? sa - sb : a - b;
    });

    for (let ci = 0; ci < candidates.length; ci++) {
      // Rolling yield evaluation: once past the floor, sample the sweep's yield
      // every ~4k work units. Two consecutive barren windows (<1 decided cell
      // per 1000 units) cut the sweep here instead of letting it burn 22–45k
      // units to the sweep-end check. Productive sweeps (6.8+/1000 on i005)
      // never trip this: a 4k window there decides ~27+ cells.
      if (probeSpent > probeFloor && probeSpent - lastCheckSpent >= 4000) {
        const windowWork = probeSpent - lastCheckSpent;
        const windowDecided = decidedCount();
        const windowYield = windowDecided - lastCheckDecided;
        lastCheckSpent = probeSpent;
        lastCheckDecided = windowDecided;
        if (windowYield * 1000 < windowWork) {
          barrenWindows++;
          if (barrenWindows >= 2) {
            return { status: 'stuck', work: probeSpent, exhausted: false, capped: true, gains };
          }
        } else {
          barrenWindows = 0;
        }
      }

      const idx = candidates[ci];
      if (grid[idx] !== UNKNOWN) continue;

      const y = (idx / W) | 0;
      const x = idx - y * W;
      singleRowDirty.fill(0);
      singleColDirty.fill(0);
      singleRowDirty[y] = 1;
      singleColDirty[x] = 1;

      trialFilled.set(grid);
      trialFilled[idx] = FILLED;
      const resF = lineSolve(puzzle, trialFilled, probeCap - probeSpent, singleRowDirty, singleColDirty);
      probeSpent += resF.work;
      if (resF.status === 'solved') {
        grid.set(trialFilled);
        return { status: 'solved', work: probeSpent, exhausted: false, capped: false, gains: null };
      }
      if (resF.exhausted) {
        return { status: 'stuck', work: probeSpent, exhausted: false, capped: true, gains };
      }

      trialEmpty.set(grid);
      trialEmpty[idx] = EMPTY;
      const resE = lineSolve(puzzle, trialEmpty, probeCap - probeSpent, singleRowDirty, singleColDirty);
      probeSpent += resE.work;
      if (resE.status === 'solved') {
        grid.set(trialEmpty);
        return { status: 'solved', work: probeSpent, exhausted: false, capped: false, gains: null };
      }
      if (resE.exhausted) {
        // resF contradiction proves this cell must be EMPTY even though the EMPTY
        // trial ran out of budget: keep that deduction instead of dropping it
        // (both panels pointed at this early return; verified against the code —
        // the fBad branch below is never reached on this path without this fix).
        if (resF.status === 'contradiction') {
          grid.set(trialEmpty);
        }
        return { status: 'stuck', work: probeSpent, exhausted: false, capped: true, gains };
      }

      const fBad = resF.status === 'contradiction';
      const eBad = resE.status === 'contradiction';
      if (fBad && eBad) {
        return { status: 'contradiction', work: probeSpent, exhausted: false, capped: false, gains: null };
      }
      if (fBad) {
        grid.set(trialEmpty);
        moved = true;
        continue;
      }
      if (eBad) {
        grid.set(trialFilled);
        moved = true;
        continue;
      }

      // Both trials completed with status 'stuck': record propagation gains and merge agreed cells in one pass.
      let gf = 0;
      let ge = 0;
      mergeRowDirty.fill(0);
      mergeColDirty.fill(0);
      let anyEqual = false;
      for (let k = 0; k < N; k++) {
        if (grid[k] === UNKNOWN) {
          const vf = trialFilled[k];
          const ve = trialEmpty[k];
          if (vf !== UNKNOWN) gf++;
          if (ve !== UNKNOWN) ge++;
          if (vf !== UNKNOWN && vf === ve) {
            grid[k] = vf;
            const ry = (k / W) | 0;
            mergeRowDirty[ry] = 1;
            mergeColDirty[k - ry * W] = 1;
            anyEqual = true;
          }
        }
      }
      gainF[idx] = gf;
      gainE[idx] = ge;

      if (anyEqual) {
        moved = true;
        const resM = lineSolve(puzzle, grid, probeCap - probeSpent, mergeRowDirty, mergeColDirty);
        probeSpent += resM.work;
        if (resM.exhausted) {
          return { status: 'stuck', work: probeSpent, exhausted: false, capped: true, gains };
        }
        if (resM.status !== 'stuck') {
          return { status: resM.status, work: probeSpent, exhausted: false, capped: false, gains: null };
        }
      }
    }

    // Yield cutoff: stop probing after a barren sweep (under 1 decided cell per 1000 work
    // units) once the 30% minimum spend is passed. A sweep that moved nothing ends probing
    // naturally below (moved stays false); this only cuts sweeps that moved a little.
    if (moved && probeSpent > probeFloor) {
      const sweepWork = probeSpent - sweepSpent0;
      const sweepYield = decidedCount() - sweepDecided0;
      if (sweepWork > 0 && sweepYield * 1000 < sweepWork) {
        return { status: 'stuck', work: probeSpent, exhausted: false, capped: true, gains };
      }
    }
  }

  return { status: 'stuck', work: probeSpent, exhausted: false, capped: false, gains };
}

// Count valid placements of clue in line, capped at cap + 1.
function countPlacements(line, clue, cap) {
  const L = line.length;
  const k = clue.length;
  const limit = cap + 1;
  ensureScratch(L, k);

  sEmptyBefore[0] = 0;
  sFilledBefore[0] = 0;
  for (let i = 0; i < L; i++) {
    const cell = line[i];
    sEmptyBefore[i + 1] = sEmptyBefore[i] + (cell === EMPTY ? 1 : 0);
    sFilledBefore[i + 1] = sFilledBefore[i] + (cell === FILLED ? 1 : 0);
  }

  const stride = L + 1;
  for (let i = 0; i <= L; i++) {
    sCountDp[i] = noFilled(0, i) ? 1 : 0;
  }

  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const rowOff = j * stride;
    const prevOff = (j - 1) * stride;
    sCountDp[rowOff] = 0;
    for (let i = 1; i <= L; i++) {
      let ways = 0;
      if (line[i - 1] !== FILLED) {
        ways += sCountDp[rowOff + i - 1];
      }
      const s = i - len;
      if (s >= 0 && noEmpty(s, i)) {
        if (j === 1) {
          ways += sCountDp[s];
        } else if (s >= 1 && line[s - 1] !== FILLED) {
          ways += sCountDp[prevOff + s - 1];
        }
      }
      sCountDp[rowOff + i] = ways > limit ? limit : ways;
    }
  }

  return sCountDp[k * stride + L];
}

// Deterministically enumerate all valid placements (lexicographic block starts) via bwd-pruned recursion.
function enumeratePlacements(line, clue) {
  const L = line.length;
  const k = clue.length;
  ensureScratch(L, k);

  sEmptyBefore[0] = 0;
  sFilledBefore[0] = 0;
  for (let i = 0; i < L; i++) {
    const cell = line[i];
    sEmptyBefore[i + 1] = sEmptyBefore[i] + (cell === EMPTY ? 1 : 0);
    sFilledBefore[i + 1] = sFilledBefore[i] + (cell === FILLED ? 1 : 0);
  }

  if (k === 0) {
    return noFilled(0, L) ? [[]] : [];
  }

  const strideB = L + 2;
  const baseK = k * strideB;
  for (let i = 0; i <= L; i++) {
    sBwd[baseK + i] = noFilled(i, L) ? 1 : 0;
  }
  sBwd[baseK + L + 1] = 0;

  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const rowOff = j * strideB;
    const nextOff = (j + 1) * strideB;
    sBwd[rowOff + L] = 0;
    sBwd[rowOff + L + 1] = 0;
    for (let i = L - 1; i >= 0; i--) {
      let ok = 0;
      if (line[i] !== FILLED && sBwd[rowOff + i + 1] === 1) {
        ok = 1;
      } else {
        const e = i + len;
        if (e <= L && noEmpty(i, e)) {
          if (j === k - 1) {
            if (sBwd[baseK + e] === 1) ok = 1;
          } else if (e < L && line[e] !== FILLED && sBwd[nextOff + e + 1] === 1) {
            ok = 1;
          }
        }
      }
      sBwd[rowOff + i] = ok;
    }
  }

  if (sBwd[0] !== 1) return [];

  const placements = [];
  const chosen = new Array(k);

  function recurse(j, minStart) {
    const len = clue[j];
    const maxS = L - len;
    const nextOff = (j + 1) * strideB;
    for (let s = minStart; s <= maxS; s++) {
      if (s > minStart && line[s - 1] === FILLED) break;
      const end = s + len;
      if (!noEmpty(s, end)) continue;
      if (j === k - 1) {
        if (noFilled(end, L)) {
          chosen[j] = s;
          placements.push(chosen.slice());
        }
      } else if (end < L && line[end] !== FILLED && sBwd[nextOff + end + 1] === 1) {
        chosen[j] = s;
        recurse(j + 1, end + 1);
      }
    }
  }

  recurse(0, 0);
  return placements;
}

// Exact byte equality of two same-length line buffers (cache key for branchLine).
function lineEquals(a, b) {
  for (let i = 0; i < a.length; i++) {
    if (a[i] !== b[i]) return false;
  }
  return true;
}

// Select an unsettled row or column with the fewest placements in [2, 64] (rows before cols, lowest index).
// Charges 1 work unit per countPlacements DP scan and 1 work unit for enumeratePlacements, aborting on exhaustion.
// Placement counts are cached per line (exact line-content key) in the searchPuzzle-owned
// cache: a line whose cells did not change since the last DFS node reuses its count for
// 0 work units, so the full H+W scan per node collapses to only the lines the last
// branch + propagation actually touched.
function branchLine(puzzle, grid, bud, cache) {
  const W = puzzle.width;
  const H = puzzle.height;
  if (brRowBuf.length !== W) brRowBuf = new Int8Array(W);
  if (brColBuf.length !== H) brColBuf = new Int8Array(H);

  let bestCount = BRANCH_CAP + 1;
  let bestIsRow = true;
  let bestIndex = -1;

  for (let y = 0; y < H; y++) {
    const base = y * W;
    let hasUnknown = false;
    for (let x = 0; x < W; x++) {
      const v = grid[base + x];
      brRowBuf[x] = v;
      if (v === UNKNOWN) hasUnknown = true;
    }
    if (!hasUnknown) continue;
    let c;
    const cached = cache !== null && cache !== undefined ? cache.rows[y] : null;
    if (cached !== null && cached !== undefined && lineEquals(brRowBuf, cached.line)) {
      c = cached.count;
    } else {
      if (bud.remaining <= 0) return { aborted: true };
      c = countPlacements(brRowBuf, puzzle.rows[y], BRANCH_CAP);
      bud.remaining -= 1;
      if (cache !== null && cache !== undefined) {
        cache.rows[y] = { line: brRowBuf.slice(), count: c };
      }
    }
    if (c >= 2 && c <= BRANCH_CAP && c < bestCount) {
      bestCount = c;
      bestIsRow = true;
      bestIndex = y;
      if (bestCount === 2) break;
    }
  }

  if (bestCount > 2) {
    for (let x = 0; x < W; x++) {
      let hasUnknown = false;
      for (let y = 0; y < H; y++) {
        const v = grid[y * W + x];
        brColBuf[y] = v;
        if (v === UNKNOWN) hasUnknown = true;
      }
      if (!hasUnknown) continue;
      let c;
      const cached = cache !== null && cache !== undefined ? cache.cols[x] : null;
      if (cached !== null && cached !== undefined && lineEquals(brColBuf, cached.line)) {
        c = cached.count;
      } else {
        if (bud.remaining <= 0) return { aborted: true };
        c = countPlacements(brColBuf, puzzle.cols[x], BRANCH_CAP);
        bud.remaining -= 1;
        if (cache !== null && cache !== undefined) {
          cache.cols[x] = { line: brColBuf.slice(), count: c };
        }
      }
      if (c >= 2 && c <= BRANCH_CAP && c < bestCount) {
        bestCount = c;
        bestIsRow = false;
        bestIndex = x;
        if (bestCount === 2) break;
      }
    }
  }

  if (bestIndex === -1) return { aborted: false, branch: null };

  if (bud.remaining <= 0) return { aborted: true };
  bud.remaining -= 1;

  if (bestIsRow) {
    const base = bestIndex * W;
    for (let x = 0; x < W; x++) brRowBuf[x] = grid[base + x];
    return {
      aborted: false,
      branch: {
        isRow: true,
        index: bestIndex,
        placements: enumeratePlacements(brRowBuf, puzzle.rows[bestIndex]),
      },
    };
  }

  for (let y = 0; y < H; y++) brColBuf[y] = grid[y * W + bestIndex];
  return {
    aborted: false,
    branch: {
      isRow: false,
      index: bestIndex,
      placements: enumeratePlacements(brColBuf, puzzle.cols[bestIndex]),
    },
  };
}

// Depth-first search using placement branching first and probe-gain-guided fallback cell branching.
function searchPuzzle(puzzle, startGrid, budget, gains) {
  const W = puzzle.width;
  const H = puzzle.height;
  const bud = { remaining: budget };
  let out = false;
  let solution = null;
  // Freshest probe gains for fallback cell branching (refreshed by in-search
  // lookahead at top nodes); start with the root probe's gains.
  let curGains = gains;
  // Total work pool for in-search bounded probing across this puzzle's DFS.
  // At most four 1500-unit probes per puzzle; each draws from the shared budget.
  let lookPool = 6000;
  // Per-line placement-count cache for branchLine (one entry per row/col; exact
  // line-content key). Lives for this puzzle's whole DFS so unchanged lines
  // are never re-scanned with DP twice.
  const branchCache = {
    rows: new Array(H).fill(null),
    cols: new Array(W).fill(null),
  };

  function settle(grid, rDirty, cDirty) {
    const res = lineSolve(puzzle, grid, bud.remaining, rDirty, cDirty);
    bud.remaining -= res.work;
    if (res.exhausted) out = true;
    return res.status;
  }

  function visit(grid, rDirty, cDirty, d) {
    if (out || solution !== null) return;
    if (bud.remaining <= 0) {
      out = true;
      return;
    }

    const status = settle(grid, rDirty, cDirty);
    if (status === 'contradiction' || out) return;
    if (status === 'solved') {
      solution = grid;
      return;
    }

    // Level-2 lookahead at top DFS nodes (depth 1–2 only; the root already had
    // a full probe): a bounded singleton probe on this node's grid. It can
    // solve the node, prove it contradictory (backtrack), or — the usual case
    // on 60–70 puzzles — apply a few extra deductions and refresh the gains
    // the fallback cell branching uses. Bounded by the shared lookahead pool,
    // so it can never starve the search itself.
    if (d >= 1 && d <= 2 && lookPool > 0 && bud.remaining >= 10000) {
      const lb = lookPool < 1500 ? lookPool : 1500;
      const lr = probe(puzzle, grid, lb, true);
      lookPool -= lr.work;
      if (lr.status === 'solved') {
        solution = grid;
        return;
      }
      if (lr.status === 'contradiction') return;
      if (lr.gains !== null) curGains = lr.gains;
      // The lookahead grid may not be propagation-closed when capped: re-settle.
      const status2 = settle(grid, null, null);
      if (status2 === 'contradiction' || out) return;
      if (status2 === 'solved') {
        solution = grid;
        return;
      }
    }

    const br = branchLine(puzzle, grid, bud, branchCache);
    if (br.aborted || bud.remaining <= 0) {
      out = true;
      return;
    }

    const branch = br.branch;
    if (branch !== null) {
      const { isRow, index, placements } = branch;
      const clue = isRow ? puzzle.rows[index] : puzzle.cols[index];
      const L = isRow ? W : H;
      const lineValues = new Int8Array(L);

      for (let p = 0; p < placements.length; p++) {
        const starts = placements[p];
        lineValues.fill(EMPTY);
        for (let j = 0; j < clue.length; j++) {
          const s = starts[j];
          const end = s + clue[j];
          for (let c = s; c < end; c++) lineValues[c] = FILLED;
        }

        let compatible = true;
        if (isRow) {
          const base = index * W;
          for (let x = 0; x < W; x++) {
            const cur = grid[base + x];
            if (cur !== UNKNOWN && cur !== lineValues[x]) {
              compatible = false;
              break;
            }
          }
          if (!compatible) continue;

          const child = grid.slice();
          const nextR = new Uint8Array(H);
          const nextC = new Uint8Array(W);
          nextR[index] = 1;
          for (let x = 0; x < W; x++) {
            if (child[base + x] === UNKNOWN) {
              child[base + x] = lineValues[x];
              nextC[x] = 1;
            }
          }
          visit(child, nextR, nextC, d + 1);
        } else {
          for (let y = 0; y < H; y++) {
            const cur = grid[y * W + index];
            if (cur !== UNKNOWN && cur !== lineValues[y]) {
              compatible = false;
              break;
            }
          }
          if (!compatible) continue;

          const child = grid.slice();
          const nextR = new Uint8Array(H);
          const nextC = new Uint8Array(W);
          nextC[index] = 1;
          for (let y = 0; y < H; y++) {
            const idx = y * W + index;
            if (child[idx] === UNKNOWN) {
              child[idx] = lineValues[y];
              nextR[y] = 1;
            }
          }
          visit(child, nextR, nextC, d + 1);
        }

        if (solution !== null || out) return;
      }
      return;
    }

    // Fallback cell branching: prefer unknown cell maximizing min(gainF, gainE), then (gainF + gainE), then lowest index.
    let pickCell = -1;
    if (curGains !== null) {
      const { gainF, gainE } = curGains;
      const N = W * H;
      let bestMin = -1;
      let bestSum = -1;
      for (let i = 0; i < N; i++) {
        if (grid[i] !== UNKNOWN) continue;
        const gf = gainF[i];
        const ge = gainE[i];
        if (gf < 0 || ge < 0) continue;
        const mn = gf < ge ? gf : ge;
        const sm = gf + ge;
        if (mn > bestMin || (mn === bestMin && sm > bestSum)) {
          bestMin = mn;
          bestSum = sm;
          pickCell = i;
        }
      }
    }

    // If no unknown cell has recorded probe gains, fall back to first unknown cell in the most constrained row/col.
    if (pickCell === -1) {
      let bestUnknowns = (W > H ? W : H) + 1;

      for (let y = 0; y < H; y++) {
        const base = y * W;
        let count = 0;
        let firstX = -1;
        for (let x = 0; x < W; x++) {
          if (grid[base + x] === UNKNOWN) {
            if (firstX === -1) firstX = x;
            count++;
          }
        }
        if (count >= 1 && count < bestUnknowns) {
          bestUnknowns = count;
          pickCell = base + firstX;
        }
      }

      for (let x = 0; x < W; x++) {
        let count = 0;
        let firstY = -1;
        for (let y = 0; y < H; y++) {
          if (grid[y * W + x] === UNKNOWN) {
            if (firstY === -1) firstY = y;
            count++;
          }
        }
        if (count >= 1 && count < bestUnknowns) {
          bestUnknowns = count;
          pickCell = firstY * W + x;
        }
      }
    }

    if (pickCell === -1) return;

    const py = (pickCell / W) | 0;
    const px = pickCell - py * W;
    for (let t = 0; t < 2; t++) {
      const child = grid.slice();
      child[pickCell] = t === 0 ? FILLED : EMPTY;
      const nextR = new Uint8Array(H);
      const nextC = new Uint8Array(W);
      nextR[py] = 1;
      nextC[px] = 1;
      visit(child, nextR, nextC, d + 1);
      if (solution !== null || out) return;
    }
  }

  visit(startGrid, null, null, 0);
  return { solution, left: bud.remaining };
}

function baseBudget(side) {
  return side <= 30 ? 40000 : side <= 50 ? 80000 : 100000;
}

function solvePuzzle(puzzle, budgetCap) {
  const W = puzzle.width;
  const H = puzzle.height;
  const side = W > H ? W : H;
  const base = baseBudget(side);
  const initialBudget = budgetCap !== undefined && budgetCap < base ? budgetCap : base;

  const grid = new Int8Array(W * H);
  if (initialBudget <= 0) {
    return { grid, work: 0 };
  }

  let remaining = initialBudget;
  let spent = 0;

  const r1 = lineSolve(puzzle, grid, remaining);
  remaining -= r1.work;
  spent += r1.work;
  if (r1.status === 'solved') return { grid, work: spent };
  if (r1.status === 'contradiction') return { grid: new Int8Array(W * H), work: spent };
  if (r1.exhausted || remaining <= 0) return { grid, work: spent };

  const afterLineSolve = grid.slice();
  const r2 = probe(puzzle, grid, remaining, true);
  remaining -= r2.work;
  spent += r2.work;
  if (r2.status === 'solved') return { grid, work: spent };
  if (r2.status === 'contradiction') return { grid: afterLineSolve, work: spent };
  if (r2.exhausted || remaining <= 0) return { grid, work: spent };

  // Continue to DFS even when r2.capped is true: a capped probe stopped on a barren sweep
  // (or the 95% backstop), so the remaining budget is DFS's to spend.
  const dfs = searchPuzzle(puzzle, grid.slice(), remaining, r2.gains);
  spent += remaining - dfs.left;
  return {
    grid: dfs.solution !== null ? dfs.solution : grid,
    work: spent,
  };
}

function gridText(grid, width, height) {
  const lines = new Array(height);
  for (let y = 0; y < height; y++) {
    const base = y * width;
    let row = '';
    for (let x = 0; x < width; x++) {
      row += grid[base + x] === FILLED ? '#' : '.';
    }
    lines[y] = row + '\n';
  }
  return lines.join('');
}

function main() {
  const inputDir = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

  let names;
  try {
    names = readdirSync(inputDir);
  } catch (err) {
    process.stderr.write(`Failed to read input directory: ${String(err)}\n`);
    process.exitCode = 1;
    return;
  }

  const ids = [];
  for (let i = 0; i < names.length; i++) {
    const name = names[i];
    try {
      if (statSync(join(inputDir, name)).isDirectory()) {
        ids.push(name);
      }
    } catch {
      // Ignore unreadable directory entries.
    }
  }
  // Process smallest puzzles first (deterministic: cell area ascending, then id),
  // so the global 500k cap serves solvable puzzles before the largest ones can
  // consume it. Outputs are written per id, so order never changes any result;
  // it only changes which puzzles get budget when the cap binds.
  const areas = new Map();
  for (const id of ids) {
    try {
      const d = parseDimensions(readFileSync(join(inputDir, id, 'puzzle.txt'), 'utf8'));
      areas.set(id, d === null ? Infinity : d.width * d.height);
    } catch {
      areas.set(id, Infinity);
    }
  }
  ids.sort((a, b) => {
    const aa = areas.get(a);
    const bb = areas.get(b);
    return aa !== bb ? aa - bb : (a < b ? -1 : a > b ? 1 : 0);
  });

  // Deterministic per-set budget of 500,000 work units to bound worst-case wall time, with a 2,000-unit per-puzzle floor.
  const TOTAL_WORK_BUDGET = 500000;
  let globalRemaining = TOTAL_WORK_BUDGET;

  for (let i = 0; i < ids.length; i++) {
    const id = ids[i];
    const puzzlePath = join(inputDir, id, 'puzzle.txt');
    const outInstDir = join(outputDir, id);
    const outPath = join(outInstDir, 'solution.txt');

    let raw = '';
    let dims = null;
    let output = null;

    try {
      raw = readFileSync(puzzlePath, 'utf8');
      dims = parseDimensions(raw);
      const puzzle = parsePuzzle(raw);
      const side = puzzle.width > puzzle.height ? puzzle.width : puzzle.height;
      const cap = Math.min(baseBudget(side), Math.max(globalRemaining, 2000));
      const res = solvePuzzle(puzzle, cap);
      globalRemaining -= res.work;
      output = gridText(res.grid, puzzle.width, puzzle.height);
    } catch {
      if (dims !== null) {
        output = gridText(new Int8Array(dims.width * dims.height), dims.width, dims.height);
      }
    }

    if (output !== null) {
      try {
        mkdirSync(outInstDir, { recursive: true });
        writeFileSync(outPath, output, 'utf8');
      } catch (err) {
        process.stderr.write(`Failed to write solution for ${id}: ${String(err)}\n`);
      }
    }
  }
}

main();
