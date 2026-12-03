import { mkdirSync, readFileSync, readdirSync, statSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0, FILLED = 1, EMPTY = 2;
const BRANCH_CAP = 64;

// Shared scratch (sequential use only, never re-entrant).
let EB = new Int32Array(128), FB = new Int32Array(128), FM = new Int32Array(128);
let CE = new Uint8Array(128), FW = new Uint8Array(8192), BW = new Uint8Array(8192);
let ND = new Int32Array(8192);
let RI = new Int8Array(0), RO = new Int8Array(0), CI = new Int8Array(0), CO = new Int8Array(0);
let RD = new Uint8Array(0), CD = new Uint8Array(0);
let RB = new Int8Array(0), CB = new Int8Array(0);

function ensScr(L, k) {
  if (EB.length < L + 2) {
    const cap = (L + 2) * 2;
    EB = new Int32Array(cap); FB = new Int32Array(cap); FM = new Int32Array(cap); CE = new Uint8Array(cap);
  }
  const need = (k + 1) * (L + 1);
  if (FW.length < need) FW = new Uint8Array(need * 2);
  if (BW.length < (k + 1) * (L + 2)) BW = new Uint8Array((k + 1) * (L + 2) * 2);
  if (ND.length < need) ND = new Int32Array(need * 2);
}

// Prefix counts of EMPTY/FILLED cells (shared by the line DP routines).
function bPrefix(line) {
  const L = line.length;
  EB[0] = 0; FB[0] = 0;
  for (let i = 0; i < L; i++) {
    const c = line[i];
    EB[i + 1] = EB[i] + (c === EMPTY ? 1 : 0);
    FB[i + 1] = FB[i] + (c === FILLED ? 1 : 0);
  }
}

// Suffix feasibility DP into BW: BW[j][i]=1 iff blocks j.. fit in line[i..L). Needs bPrefix first.
function bBwd(line, clue) {
  const L = line.length, k = clue.length, strideB = L + 2, baseK = k * strideB;
  for (let i = 0; i <= L; i++) BW[baseK + i] = noF(i, L) ? 1 : 0;
  BW[baseK + L + 1] = 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j], rowOff = j * strideB, nextOff = (j + 1) * strideB;
    BW[rowOff + L] = 0; BW[rowOff + L + 1] = 0;
    for (let i = L - 1; i >= 0; i--) {
      let ok = 0;
      if (line[i] !== FILLED && BW[rowOff + i + 1] === 1) ok = 1;
      else {
        const e = i + len;
        if (e <= L && noE(i, e)) {
          if (j === k - 1) { if (BW[baseK + e] === 1) ok = 1; }
          else if (e < L && line[e] !== FILLED && BW[nextOff + e + 1] === 1) ok = 1;
        }
      }
      BW[rowOff + i] = ok;
    }
  }
}

function ensLS(W, H) {
  if (RI.length !== W) { RI = new Int8Array(W); RO = new Int8Array(W); CD = new Uint8Array(W); }
  if (CI.length !== H) { CI = new Int8Array(H); CO = new Int8Array(H); RD = new Uint8Array(H); }
}

function noE(a, b) { return EB[b] === EB[a]; }
function noF(a, b) { return FB[b] === FB[a]; }

function parseDims(text) {
  const nl = text.indexOf('\n');
  const firstLine = (nl === -1 ? text : text.slice(0, nl)).trim();
  if (firstLine === '') return null;
  const parts = firstLine.split(/\s+/);
  if (parts.length < 2) return null;
  if (!/^\d+$/.test(parts[0]) || !/^\d+$/.test(parts[1])) return null;
  const width = Number(parts[0]), height = Number(parts[1]);
  if (!Number.isSafeInteger(width) || !Number.isSafeInteger(height) || width <= 0 || height <= 0) return null;
  return { width, height };
}

function parseCl(line) {
  const trimmed = line.trim();
  if (trimmed === '0' || trimmed === '') return [];
  const parts = trimmed.split(/\s+/);
  const clue = new Array(parts.length);
  for (let i = 0; i < parts.length; i++) {
    const tok = parts[i];
    if (!/^\d+$/.test(tok)) throw new Error('bad clue');
    const len = Number(tok);
    if (!Number.isSafeInteger(len) || len <= 0) throw new Error('bad len');
    clue[i] = len;
  }
  return clue;
}

function parsePz(text) {
  if (text.trim() === '') throw new Error('empty');
  const lines = text.split(/\r?\n/);
  const dims = parseDims(lines[0]);
  if (dims === null) throw new Error('bad header');
  const { width, height } = dims;
  const required = 1 + height + width;
  while (lines.length > required && lines[lines.length - 1].trim() === '') lines.pop();
  if (lines.length < required) throw new Error('few lines');
  const rows = new Array(height);
  for (let y = 0; y < height; y++) rows[y] = parseCl(lines[1 + y]);
  const cols = new Array(width);
  for (let x = 0; x < width; x++) cols[x] = parseCl(lines[1 + height + x]);
  return { width, height, rows, cols };
}

// Exact single-line solver: forward/backward feasibility DP + difference-array
// marking. Adjacent blocks need >=1 non-FILLED separator; blocks cannot cover
// EMPTY cells; FILLED cells cannot lie outside blocks.
function sLine(line, clue, out) {
  const L = line.length, k = clue.length;
  ensScr(L, k);
  bPrefix(line);
  const strideF = L + 1;
  for (let i = 0; i <= L; i++) FW[i] = noF(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1], rowOff = j * strideF, prevOff = (j - 1) * strideF;
    FW[rowOff] = 0;
    for (let i = 1; i <= L; i++) {
      let ok = 0;
      if (line[i - 1] !== FILLED && FW[rowOff + i - 1] === 1) ok = 1;
      else {
        const s = i - len;
        if (s >= 0 && noE(s, i)) {
          if (j === 1) { if (FW[s] === 1) ok = 1; }
          else if (s >= 1 && line[s - 1] !== FILLED && FW[prevOff + s - 1] === 1) ok = 1;
        }
      }
      FW[rowOff + i] = ok;
    }
  }
  if (FW[k * strideF + L] !== 1) return false;
  bBwd(line, clue);
  const strideB = L + 2, baseK = k * strideB;
  // Cell c can be EMPTY iff some split j places 0..j-1 before c and j..k-1 after c.
  for (let c = 0; c < L; c++) {
    let e = 0;
    for (let j = 0; j <= k; j++) {
      if (FW[j * strideF + c] === 1 && BW[j * strideB + c + 1] === 1) { e = 1; break; }
    }
    CE[c] = e;
  }
  // Mark ranges [s, s+len) for every block j and start s that is both left- and right-feasible.
  FM.fill(0, 0, L + 1);
  for (let j = 0; j < k; j++) {
    const len = clue[j], fwdOff = j * strideF, bwdNextOff = (j + 1) * strideB, maxS = L - len;
    for (let s = 0; s <= maxS; s++) {
      const leftOk = j === 0 ? FW[s] === 1 : (s >= 1 && line[s - 1] !== FILLED && FW[fwdOff + s - 1] === 1);
      if (!leftOk) continue;
      const end = s + len;
      const rightOk = j === k - 1 ? BW[baseK + end] === 1 : (end < L && line[end] !== FILLED && BW[bwdNextOff + end + 1] === 1);
      if (!rightOk) continue;
      if (!noE(s, end)) continue;
      FM[s] += 1; FM[end] -= 1;
    }
  }
  let cover = 0;
  for (let c = 0; c < L; c++) {
    cover += FM[c];
    if (line[c] === FILLED) { out[c] = FILLED; continue; }
    const f = cover > 0, e = CE[c] === 1;
    if (!f && !e) return false;
    out[c] = (f && e) ? UNKNOWN : f ? FILLED : EMPTY;
  }
  return true;
}

function matchCl(line, clue) {
  const L = line.length, k = clue.length;
  let blockIdx = 0, run = 0;
  for (let i = 0; i < L; i++) {
    if (line[i] === FILLED) run++;
    else if (run > 0) {
      if (blockIdx >= k || clue[blockIdx] !== run) return false;
      blockIdx++; run = 0;
    }
  }
  if (run > 0) {
    if (blockIdx >= k || clue[blockIdx] !== run) return false;
    blockIdx++;
  }
  return blockIdx === k;
}

function verifyG(puzzle, grid) {
  const W = puzzle.width, H = puzzle.height;
  const line = new Int8Array(W > H ? W : H);
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const v = grid[y * W + x];
      if (v === UNKNOWN) return false;
      line[x] = v;
    }
    if (!matchCl(line.subarray(0, W), puzzle.rows[y])) return false;
  }
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) {
      const v = grid[y * W + x];
      if (v === UNKNOWN) return false;
      line[y] = v;
    }
    if (!matchCl(line.subarray(0, H), puzzle.cols[x])) return false;
  }
  return true;
}

function lSolve(puzzle, grid, budget, initRowDirty, initColDirty) {
  const W = puzzle.width, H = puzzle.height;
  ensLS(W, H);
  if (initRowDirty) RD.set(initRowDirty); else RD.fill(1);
  if (initColDirty) CD.set(initColDirty); else CD.fill(1);
  let work = 0, keepGoing = true;
  while (keepGoing) {
    keepGoing = false;
    for (let y = 0; y < H; y++) {
      if (RD[y] === 0) continue;
      RD[y] = 0;
      const rowBase = y * W;
      let unknowns = 0;
      for (let x = 0; x < W; x++) {
        const v = grid[rowBase + x];
        RI[x] = v;
        if (v === UNKNOWN) unknowns++;
      }
      if (unknowns === 0) {
        if (!matchCl(RI, puzzle.rows[y])) return { status: 'contradiction', work, exhausted: false };
        continue;
      }
      if (work >= budget) return { status: 'stuck', work, exhausted: true };
      work++;
      if (!sLine(RI, puzzle.rows[y], RO)) return { status: 'contradiction', work, exhausted: false };
      for (let x = 0; x < W; x++) {
        const nv = RO[x];
        if (nv !== UNKNOWN && grid[rowBase + x] === UNKNOWN) { grid[rowBase + x] = nv; CD[x] = 1; }
      }
    }
    for (let x = 0; x < W; x++) {
      if (CD[x] === 0) continue;
      CD[x] = 0;
      let unknowns = 0;
      for (let y = 0; y < H; y++) {
        const v = grid[y * W + x];
        CI[y] = v;
        if (v === UNKNOWN) unknowns++;
      }
      if (unknowns === 0) {
        if (!matchCl(CI, puzzle.cols[x])) return { status: 'contradiction', work, exhausted: false };
        continue;
      }
      if (work >= budget) return { status: 'stuck', work, exhausted: true };
      work++;
      if (!sLine(CI, puzzle.cols[x], CO)) return { status: 'contradiction', work, exhausted: false };
      for (let y = 0; y < H; y++) {
        const nv = CO[y], idx = y * W + x;
        if (nv !== UNKNOWN && grid[idx] === UNKNOWN) { grid[idx] = nv; RD[y] = 1; keepGoing = true; }
      }
    }
  }
  const N = W * H;
  for (let i = 0; i < N; i++) if (grid[i] === UNKNOWN) return { status: 'stuck', work, exhausted: false };
  return { status: verifyG(puzzle, grid) ? 'solved' : 'contradiction', work, exhausted: false };
}

// Singleton/agreement probing at the search root, yield-capped so DFS is never
// starved by barren sweeps; records per-cell gains for fallback branching.
// BARREN = <1 cell/1000 units; two barren ~4k windows past the 30% floor cut
// the sweep. Backstop 95%, 80% for side>50 (DFS keeps >=20% on big puzzles).
function probe(puzzle, grid, budget, skipInit) {
  const W = puzzle.width, H = puzzle.height, N = W * H, side = W > H ? W : H;
  const pf = Math.floor(budget * 0.30);
  const pc = budget > 0 ? Math.floor(budget * (side > 50 ? 0.80 : 0.95)) : 0;
  let ps = 0;
  function decided() {
    let d = 0;
    for (let i = 0; i < N; i++) if (grid[i] !== UNKNOWN) d++;
    return d;
  }
  // Gains (-1 = not probed with both trials 'stuck'); fresh per sweep.
  const gainF = new Int32Array(N), gainE = new Int32Array(N);
  gainF.fill(-1); gainE.fill(-1);
  const gains = { gainF, gainE };
  if (!skipInit) {
    const init = lSolve(puzzle, grid, pc - ps);
    ps += init.work;
    if (init.exhausted) return { status: 'stuck', work: ps, exhausted: false, capped: true, gains };
    if (init.status !== 'stuck') return { status: init.status, work: ps, exhausted: false, capped: false, gains: null };
  }
  const tF = new Int8Array(N), tE = new Int8Array(N);
  const sRD = new Uint8Array(H), sCD = new Uint8Array(W), mRD = new Uint8Array(H), mCD = new Uint8Array(W);
  const rU = new Int32Array(H), cU = new Int32Array(W);
  let moved = true;
  while (moved) {
    moved = false;
    const sw0 = ps, sd0 = decided();
    gainF.fill(-1); gainE.fill(-1); // grid changed since last sweep: old gains stale
    let lcS = sw0, lcD = sd0, barren = 0;
    rU.fill(0); cU.fill(0);
    const cand = [];
    for (let y = 0; y < H; y++) {
      const base = y * W;
      for (let x = 0; x < W; x++) {
        const idx = base + x;
        if (grid[idx] === UNKNOWN) { rU[y]++; cU[x]++; cand.push(idx); }
      }
    }
    cand.sort((a, b) => {
      const ay = (a / W) | 0, by = (b / W) | 0;
      const sa = rU[ay] + cU[a - ay * W], sb = rU[by] + cU[b - by * W];
      return sa !== sb ? sa - sb : a - b;
    });
    for (let ci = 0; ci < cand.length; ci++) {
      // Rolling yield: markers advance every ~4k units from sweep start, so the first
      // window is ~4k, not the ~30k pre-floor prefix; only windows past the floor count.
      if (ps - lcS >= 4000) {
        const wWork = ps - lcS, wDec = decided(), wYield = wDec - lcD;
        lcS = ps; lcD = wDec;
        if (ps > pf) {
          if (wYield * 1000 < wWork) {
            if (++barren >= 2) return { status: 'stuck', work: ps, exhausted: false, capped: true, gains };
          } else barren = 0;
        }
      }
      const idx = cand[ci];
      if (grid[idx] !== UNKNOWN) continue;
      const y = (idx / W) | 0, x = idx - y * W;
      sRD.fill(0); sCD.fill(0); sRD[y] = 1; sCD[x] = 1;
      tF.set(grid); tF[idx] = FILLED;
      const resF = lSolve(puzzle, tF, pc - ps, sRD, sCD);
      ps += resF.work;
      if (resF.status === 'solved') { grid.set(tF); return { status: 'solved', work: ps, exhausted: false, capped: false, gains: null }; }
      if (resF.exhausted) return { status: 'stuck', work: ps, exhausted: false, capped: true, gains };
      tE.set(grid); tE[idx] = EMPTY;
      const resE = lSolve(puzzle, tE, pc - ps, sRD, sCD);
      ps += resE.work;
      if (resE.status === 'solved') { grid.set(tE); return { status: 'solved', work: ps, exhausted: false, capped: false, gains: null }; }
      if (resE.exhausted) {
        // resF contradiction proves EMPTY even though the EMPTY trial ran out of budget.
        if (resF.status === 'contradiction') grid.set(tE);
        return { status: 'stuck', work: ps, exhausted: false, capped: true, gains };
      }
      const fBad = resF.status === 'contradiction', eBad = resE.status === 'contradiction';
      if (fBad && eBad) return { status: 'contradiction', work: ps, exhausted: false, capped: false, gains: null };
      if (fBad) { grid.set(tE); moved = true; continue; }
      if (eBad) { grid.set(tF); moved = true; continue; }
      // Both trials 'stuck': record gains (discriminating decisions only — agreed
      // cells are merged anyway) and merge agreed cells in one pass.
      let gf = 0, ge = 0;
      mRD.fill(0); mCD.fill(0);
      let anyEqual = false;
      for (let k = 0; k < N; k++) {
        if (grid[k] === UNKNOWN) {
          const vf = tF[k], ve = tE[k];
          const agreed = vf !== UNKNOWN && vf === ve;
          if (vf !== UNKNOWN && !agreed) gf++;
          if (ve !== UNKNOWN && !agreed) ge++;
          if (vf !== UNKNOWN && vf === ve) {
            grid[k] = vf;
            const ry = (k / W) | 0;
            mRD[ry] = 1; mCD[k - ry * W] = 1; anyEqual = true;
          }
        }
      }
      gainF[idx] = gf; gainE[idx] = ge;
      if (anyEqual) {
        moved = true;
        const resM = lSolve(puzzle, grid, pc - ps, mRD, mCD);
        ps += resM.work;
        if (resM.exhausted) return { status: 'stuck', work: ps, exhausted: false, capped: true, gains };
        if (resM.status !== 'stuck') return { status: resM.status, work: ps, exhausted: false, capped: false, gains: null };
      }
    }
    // Sweep-end cutoff: barren sweep past the floor ends probing (a sweep that
    // moved nothing ends naturally: moved stays false).
    if (moved && ps > pf) {
      const sweepWork = ps - sw0, sweepYield = decided() - sd0;
      if (sweepWork > 0 && sweepYield * 1000 < sweepWork) return { status: 'stuck', work: ps, exhausted: false, capped: true, gains };
    }
  }
  return { status: 'stuck', work: ps, exhausted: false, capped: false, gains };
}

function cntPl(line, clue, cap) {
  const L = line.length, k = clue.length, limit = cap + 1;
  ensScr(L, k);
  bPrefix(line);
  const stride = L + 1;
  for (let i = 0; i <= L; i++) ND[i] = noF(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1], rowOff = j * stride, prevOff = (j - 1) * stride;
    ND[rowOff] = 0;
    for (let i = 1; i <= L; i++) {
      let ways = 0;
      if (line[i - 1] !== FILLED) ways += ND[rowOff + i - 1];
      const s = i - len;
      if (s >= 0 && noE(s, i)) {
        if (j === 1) ways += ND[s];
        else if (s >= 1 && line[s - 1] !== FILLED) ways += ND[prevOff + s - 1];
      }
      ND[rowOff + i] = ways > limit ? limit : ways;
    }
  }
  return ND[k * stride + L];
}

function enPl(line, clue) {
  const L = line.length, k = clue.length;
  ensScr(L, k);
  bPrefix(line);
  if (k === 0) return noF(0, L) ? [[]] : [];
  bBwd(line, clue);
  const strideB = L + 2;
  if (BW[0] !== 1) return [];
  const placements = [], chosen = new Array(k);
  function recurse(j, minStart) {
    const len = clue[j], maxS = L - len, nextOff = (j + 1) * strideB;
    for (let s = minStart; s <= maxS; s++) {
      if (s > minStart && line[s - 1] === FILLED) break;
      const end = s + len;
      if (!noE(s, end)) continue;
      if (j === k - 1) {
        if (noF(end, L)) { chosen[j] = s; placements.push(chosen.slice()); }
      } else if (end < L && line[end] !== FILLED && BW[nextOff + end + 1] === 1) {
        chosen[j] = s;
        recurse(j + 1, end + 1);
      }
    }
  }
  recurse(0, 0);
  return placements;
}

function lineEq(a, b) {
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
  return true;
}

// Scan one orientation for the unsettled line with fewest placements in [2, 64]
// (lowest index wins ties; count 2 stops the scan). Counts are cached per line
// (exact line-content key): an unchanged line costs 0 work units. Charges 1
// work unit per cntPl DP scan; aborts when the budget is out.
function scanOr(puzzle, grid, bud, cache, isRow) {
  const W = puzzle.width, H = puzzle.height;
  const n = isRow ? H : W, buf = isRow ? RB : CB;
  let bestCount = BRANCH_CAP + 1, bestIndex = -1;
  for (let i = 0; i < n; i++) {
    let hasUnknown = false;
    if (isRow) {
      const base = i * W;
      for (let x = 0; x < W; x++) {
        const v = grid[base + x];
        buf[x] = v;
        if (v === UNKNOWN) hasUnknown = true;
      }
    } else {
      for (let y = 0; y < H; y++) {
        const v = grid[y * W + i];
        buf[y] = v;
        if (v === UNKNOWN) hasUnknown = true;
      }
    }
    if (!hasUnknown) continue;
    let c;
    const slot = cache ? (isRow ? cache.rows[i] : cache.cols[i]) : null;
    if (slot !== null && slot !== undefined && lineEq(buf, slot.line)) c = slot.count;
    else {
      if (bud.remaining <= 0) return { aborted: true };
      c = cntPl(buf, isRow ? puzzle.rows[i] : puzzle.cols[i], BRANCH_CAP);
      bud.remaining -= 1;
      if (cache) {
        const entry = { line: buf.slice(), count: c };
        if (isRow) cache.rows[i] = entry; else cache.cols[i] = entry;
      }
    }
    if (c >= 2 && c <= BRANCH_CAP && c < bestCount) {
      bestCount = c; bestIndex = i;
      if (bestCount === 2) break;
    }
  }
  return { aborted: false, count: bestCount, index: bestIndex };
}

// Select an unsettled row or column with the fewest placements in [2, 64]
// (rows first; columns only when no row beats 2). Charges 1 work unit for
// enPl; aborts on exhaustion.
function brLine(puzzle, grid, bud, cache) {
  const W = puzzle.width, H = puzzle.height;
  if (RB.length !== W) RB = new Int8Array(W);
  if (CB.length !== H) CB = new Int8Array(H);
  const r = scanOr(puzzle, grid, bud, cache, true);
  if (r.aborted) return { aborted: true };
  let bestCount = r.count, bestIsRow = true, bestIndex = r.index;
  if (bestCount > 2) {
    const c = scanOr(puzzle, grid, bud, cache, false);
    if (c.aborted) return { aborted: true };
    if (c.count < bestCount) { bestCount = c.count; bestIsRow = false; bestIndex = c.index; }
  }
  if (bestIndex === -1) return { aborted: false, branch: null };
  if (bud.remaining <= 0) return { aborted: true };
  bud.remaining -= 1;
  if (bestIsRow) {
    const base = bestIndex * W;
    for (let x = 0; x < W; x++) RB[x] = grid[base + x];
    return { aborted: false, branch: { isRow: true, index: bestIndex, placements: enPl(RB, puzzle.rows[bestIndex]) } };
  }
  for (let y = 0; y < H; y++) CB[y] = grid[y * W + bestIndex];
  return { aborted: false, branch: { isRow: false, index: bestIndex, placements: enPl(CB, puzzle.cols[bestIndex]) } };
}

// DFS: placement branching first, probe-gain-guided fallback cell branching.
// (R3: in-search lookahead deleted — it trapped, overwrote gains with -1,
// and leaked unaccounted work; zero extra solves in three test sets.)
function searchPz(puzzle, startGrid, budget, gains) {
  const W = puzzle.width, H = puzzle.height;
  const bud = { remaining: budget };
  let out = false, solution = null;
  const branchCache = { rows: new Array(H).fill(null), cols: new Array(W).fill(null) };
  function settle(grid, rDirty, cDirty) {
    const res = lSolve(puzzle, grid, bud.remaining, rDirty, cDirty);
    bud.remaining -= res.work;
    if (res.exhausted) out = true;
    return res.status;
  }
  function visit(grid, rDirty, cDirty) {
    if (out || solution !== null) return;
    if (bud.remaining <= 0) { out = true; return; }
    const status = settle(grid, rDirty, cDirty);
    if (status === 'contradiction' || out) return;
    if (status === 'solved') { solution = grid; return; }
    const br = brLine(puzzle, grid, bud, branchCache);
    if (br.aborted || bud.remaining <= 0) { out = true; return; }
    const branch = br.branch;
    if (branch !== null) {
      const { isRow, index, placements } = branch;
      const clue = isRow ? puzzle.rows[index] : puzzle.cols[index];
      const L = isRow ? W : H, lineValues = new Int8Array(L);
      for (let p = 0; p < placements.length; p++) {
        const starts = placements[p];
        lineValues.fill(EMPTY);
        for (let j = 0; j < clue.length; j++) {
          const s = starts[j], end = s + clue[j];
          for (let c = s; c < end; c++) lineValues[c] = FILLED;
        }
        let compatible = true;
        if (isRow) {
          const base = index * W;
          for (let x = 0; x < W; x++) {
            const cur = grid[base + x];
            if (cur !== UNKNOWN && cur !== lineValues[x]) { compatible = false; break; }
          }
          if (!compatible) continue;
          const child = grid.slice(), nextR = new Uint8Array(H), nextC = new Uint8Array(W);
          nextR[index] = 1;
          for (let x = 0; x < W; x++) {
            if (child[base + x] === UNKNOWN) { child[base + x] = lineValues[x]; nextC[x] = 1; }
          }
          visit(child, nextR, nextC);
        } else {
          for (let y = 0; y < H; y++) {
            const cur = grid[y * W + index];
            if (cur !== UNKNOWN && cur !== lineValues[y]) { compatible = false; break; }
          }
          if (!compatible) continue;
          const child = grid.slice(), nextR = new Uint8Array(H), nextC = new Uint8Array(W);
          nextC[index] = 1;
          for (let y = 0; y < H; y++) {
            const idx = y * W + index;
            if (child[idx] === UNKNOWN) { child[idx] = lineValues[y]; nextR[y] = 1; }
          }
          visit(child, nextR, nextC);
        }
        if (solution !== null || out) return;
      }
      return;
    }
    // Fallback cell branching (max min(gainF, gainE), then sum, then index).
    let pickCell = -1;
    if (gains !== null) {
      const { gainF, gainE } = gains, N = W * H;
      let bestMin = -1, bestSum = -1;
      for (let i = 0; i < N; i++) {
        if (grid[i] !== UNKNOWN) continue;
        const gf = gainF[i], ge = gainE[i];
        if (gf < 0 || ge < 0) continue;
        const mn = gf < ge ? gf : ge, sm = gf + ge;
        if (mn > bestMin || (mn === bestMin && sm > bestSum)) { bestMin = mn; bestSum = sm; pickCell = i; }
      }
    }
    if (pickCell === -1) {
      let bestUnknowns = (W > H ? W : H) + 1;
      for (let y = 0; y < H; y++) {
        const base = y * W;
        let count = 0, firstX = -1;
        for (let x = 0; x < W; x++) {
          if (grid[base + x] === UNKNOWN) { if (firstX === -1) firstX = x; count++; }
        }
        if (count >= 1 && count < bestUnknowns) { bestUnknowns = count; pickCell = base + firstX; }
      }
      for (let x = 0; x < W; x++) {
        let count = 0, firstY = -1;
        for (let y = 0; y < H; y++) {
          if (grid[y * W + x] === UNKNOWN) { if (firstY === -1) firstY = y; count++; }
        }
        if (count >= 1 && count < bestUnknowns) { bestUnknowns = count; pickCell = firstY * W + x; }
      }
    }
    if (pickCell === -1) return;
    const py = (pickCell / W) | 0, px = pickCell - py * W;
    for (let t = 0; t < 2; t++) {
      const child = grid.slice();
      child[pickCell] = t === 0 ? FILLED : EMPTY;
      const nextR = new Uint8Array(H), nextC = new Uint8Array(W);
      nextR[py] = 1; nextC[px] = 1;
      visit(child, nextR, nextC);
      if (solution !== null || out) return;
    }
  }
  visit(startGrid, null, null);
  return { solution, left: bud.remaining };
}

function baseB(side) {
  return side <= 30 ? 40000 : side <= 50 ? 80000 : 100000;
}

function solvePz(puzzle, budgetCap) {
  const W = puzzle.width, H = puzzle.height, side = W > H ? W : H;
  const base = baseB(side);
  const initialBudget = budgetCap !== undefined && budgetCap < base ? budgetCap : base;
  const grid = new Int8Array(W * H);
  if (initialBudget <= 0) return { grid, work: 0 };
  let remaining = initialBudget, spent = 0;
  const r1 = lSolve(puzzle, grid, remaining);
  remaining -= r1.work; spent += r1.work;
  if (r1.status === 'solved') return { grid, work: spent };
  if (r1.status === 'contradiction') return { grid: new Int8Array(W * H), work: spent };
  if (r1.exhausted || remaining <= 0) return { grid, work: spent };
  const afterLineSolve = grid.slice();
  const r2 = probe(puzzle, grid, remaining, true);
  remaining -= r2.work; spent += r2.work;
  if (r2.status === 'solved') return { grid, work: spent };
  if (r2.status === 'contradiction') return { grid: afterLineSolve, work: spent };
  if (r2.exhausted || remaining <= 0) return { grid, work: spent };
  const dfs = searchPz(puzzle, grid.slice(), remaining, r2.gains);
  spent += remaining - dfs.left;
  return { grid: dfs.solution !== null ? dfs.solution : grid, work: spent };
}

function gridTx(grid, width, height) {
  const lines = new Array(height);
  for (let y = 0; y < height; y++) {
    const base = y * width;
    let row = '';
    for (let x = 0; x < width; x++) row += grid[base + x] === FILLED ? '#' : '.';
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
    process.stderr.write(`read input: ${String(err)}\n`);
    process.exitCode = 1;
    return;
  }
  const ids = [];
  for (let i = 0; i < names.length; i++) {
    const name = names[i];
    try {
      if (statSync(join(inputDir, name)).isDirectory()) ids.push(name);
    } catch { /* ignore unreadable entries */ }
  }
  // Smallest first (area asc, then id; deterministic): the 500k cap serves
  // solvable puzzles before the largest consume it. Output is per id, so order
  // never changes any result — only which puzzles get budget when the cap binds.
  const areas = new Map();
  for (const id of ids) {
    try {
      const d = parseDims(readFileSync(join(inputDir, id, 'puzzle.txt'), 'utf8'));
      areas.set(id, d === null ? Infinity : d.width * d.height);
    } catch {
      areas.set(id, Infinity);
    }
  }
  ids.sort((a, b) => {
    const aa = areas.get(a), bb = areas.get(b);
    return aa !== bb ? aa - bb : (a < b ? -1 : a > b ? 1 : 0);
  });
  let globalRemaining = 500000;
  for (let i = 0; i < ids.length; i++) {
    const id = ids[i];
    const puzzlePath = join(inputDir, id, 'puzzle.txt');
    const outInstDir = join(outputDir, id);
    const outPath = join(outInstDir, 'solution.txt');
    let raw = '', dims = null, output = null;
    try {
      raw = readFileSync(puzzlePath, 'utf8');
      dims = parseDims(raw);
      const puzzle = parsePz(raw);
      const side = puzzle.width > puzzle.height ? puzzle.width : puzzle.height;
      const cap = Math.min(baseB(side), Math.max(globalRemaining, 2000));
      const res = solvePz(puzzle, cap);
      globalRemaining -= res.work;
      output = gridTx(res.grid, puzzle.width, puzzle.height);
    } catch {
      if (dims !== null) output = gridTx(new Int8Array(dims.width * dims.height), dims.width, dims.height);
    }
    if (output !== null) {
      try {
        mkdirSync(outInstDir, { recursive: true });
        writeFileSync(outPath, output, 'utf8');
      } catch (err) {
        process.stderr.write(`write ${id}: ${String(err)}\n`);
      }
    }
  }
}

main();
