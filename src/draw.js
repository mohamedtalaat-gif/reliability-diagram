/*!
 * reliability-diagram, the drawing. Pure functions from numbers to SVG text: no DOM, so Node can run and check them.
 * Every coordinate comes from numbers the calculation produced, so every number in the markup is finite and inside the plot
 * area. MIT licence.
 */

export const SIZE = 360; // the plot is a square, so that the line of perfect calibration is at 45 degrees
export const M = Object.freeze({ l: 62, r: 24, t: 16, b: 54 });
export const W = M.l + SIZE + M.r, H = M.t + SIZE + M.b;
export const HIST_H = 130; // the strip of a histogram
export const HM = Object.freeze({ l: M.l, r: M.r, t: 10, b: 34 });
export const MAX_VERTICES = 800; // the curve is drawn through at most this many of its corners; the numbers use all of them

export const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[c]);

/** Three significant digits, an exponent for the very small and the very large. */
export function num(v) {
  if (v === null || v === undefined || Number.isNaN(v)) return 'n/a';
  if (v === 0) return '0';
  const a = Math.abs(v);
  if (a < 1e-3 || a >= 1e5) return v.toExponential(2);
  return String(Number(v.toPrecision(3)));
}

export const pct = (v) => (v === null || v === undefined || Number.isNaN(v) ? 'n/a' : `${Number((v * 100).toPrecision(3))}%`);

const f1 = (v) => v.toFixed(1);

function niceStep(span, target = 5) {
  const raw = span / target, mag = 10 ** Math.floor(Math.log10(raw)), f = raw / mag;
  return (f < 1.5 ? 1 : f < 3.5 ? 2 : f < 7.5 ? 5 : 10) * mag;
}

/** Tick values inside [lo, hi], each a multiple of a round step (no drift from adding the step up). */
export function ticks(lo, hi) {
  if (!(hi > lo)) return [lo];
  const step = niceStep(hi - lo);
  const out = [];
  const first = Math.ceil(lo / step - 1e-9);
  for (let k = 0; k < 60; k++) {
    const v = Number(((first + k) * step).toPrecision(12));
    if (v > hi + step * 1e-9) break;
    out.push(Math.abs(v) < step * 1e-9 ? 0 : v);
  }
  return out;
}

const clamp01 = (v) => (v < 0 ? 0 : v > 1 ? 1 : v);
const sx = (v) => M.l + clamp01(v) * SIZE;
const sy = (v) => M.t + SIZE - clamp01(v) * SIZE;

function frame({ xTitle, yTitle }) {
  let s = '';
  for (const t of [0, 0.2, 0.4, 0.6, 0.8, 1]) {
    s += `<line class="grid" x1="${M.l}" x2="${M.l + SIZE}" y1="${f1(sy(t))}" y2="${f1(sy(t))}"/><text x="${M.l - 6}" y="${f1(sy(t) + 4)}" text-anchor="end">${esc(num(t))}</text>`;
    s += `<line class="grid" y1="${M.t}" y2="${M.t + SIZE}" x1="${f1(sx(t))}" x2="${f1(sx(t))}"/><text x="${f1(sx(t))}" y="${M.t + SIZE + 15}" text-anchor="middle">${esc(num(t))}</text>`;
  }
  s += `<line class="axis" x1="${M.l}" x2="${M.l + SIZE}" y1="${M.t + SIZE}" y2="${M.t + SIZE}"/><line class="axis" x1="${M.l}" x2="${M.l}" y1="${M.t}" y2="${M.t + SIZE}"/>`;
  s += `<text class="big" x="${f1(M.l + SIZE / 2)}" y="${H - 8}" text-anchor="middle">${esc(xTitle)}</text>`;
  s += `<text class="big" transform="translate(14 ${f1(M.t + SIZE / 2)}) rotate(-90)" text-anchor="middle">${esc(yTitle)}</text>`;
  s += `<line class="diag" x1="${f1(sx(0))}" y1="${f1(sy(0))}" x2="${f1(sx(1))}" y2="${f1(sy(1))}"/>`;
  return s;
}

/**
 * The corners of the isotonic curve: where it starts and ends each level. A curve with more corners than MAX_VERTICES is
 * thinned to evenly spaced corners (the first and last always kept). Returns [[x, fit], ...] in ascending x.
 */
export function cornerVertices(x, fit) {
  const u = x.length;
  const pts = [];
  const push = (j) => { const last = pts[pts.length - 1]; if (!last || last[0] !== x[j] || last[1] !== fit[j]) pts.push([x[j], fit[j]]); };
  for (let j = 0; j < u; j++) {
    if (j === 0 || fit[j] !== fit[j - 1]) push(j);
    if (j === u - 1 || fit[j] !== fit[j + 1]) push(j);
  }
  if (pts.length <= MAX_VERTICES) return pts;
  const out = [];
  for (let q = 0; q < MAX_VERTICES; q++) out.push(pts[Math.round((q * (pts.length - 1)) / (MAX_VERTICES - 1))]);
  return out;
}

/**
 * The reliability diagram of probability forecasts. `curve` is corp(...) (x, fit), `bins` binned(...) or null, `band` the
 * resampling band or null, `event` the name of the event. Returns { svg, vertices, bins, bandPoints }.
 */
export function probabilitySvg({ curve, bins = null, band = null, event = null }) {
  let svg = frame({ xTitle: `forecast probability${event ? ` of ${event}` : ''}`, yTitle: 'observed frequency' });
  let bandPoints = 0;
  if (band && band.x.length) {
    const up = [], down = [];
    for (let q = 0; q < band.x.length; q++) { up.push(`${f1(sx(band.x[q]))} ${f1(sy(band.hi[q]))}`); down.push(`${f1(sx(band.x[q]))} ${f1(sy(band.lo[q]))}`); }
    svg += `<path class="band" d="M${up.join('L')}L${down.reverse().join('L')}Z"/>`;
    bandPoints = band.x.length;
  }
  const corners = cornerVertices(curve.x, curve.fit);
  svg += `<path class="curve" d="M${corners.map((p) => `${f1(sx(p[0]))} ${f1(sy(p[1]))}`).join('L')}"/>`;
  if (curve.x.length <= 60) svg += `<path class="dots" d="${corners.map((p) => `M${f1(sx(p[0]))} ${f1(sy(p[1]))}h0`).join('')}"/>`;
  let drawnBins = 0;
  if (bins) {
    let w = '';
    for (const r of bins.rows) {
      const x = sx(r.meanForecast);
      w += `M${f1(x)} ${f1(sy(r.wilsonLo))}V${f1(sy(r.wilsonHi))}M${f1(x - 3)} ${f1(sy(r.wilsonLo))}h6M${f1(x - 3)} ${f1(sy(r.wilsonHi))}h6`;
      drawnBins++;
    }
    svg += `<path class="whisk" d="${w}"/>`;
    svg += bins.rows.map((r) => `<circle class="bin" cx="${f1(sx(r.meanForecast))}" cy="${f1(sy(r.observed))}" r="4"><title>${esc(`forecast ${num(r.meanForecast)}, observed ${num(r.observed)} (${r.events} of ${r.n})`)}</title></circle>`).join('');
  }
  return { svg, vertices: corners.length, bins: drawnBins, bandPoints };
}

/** The calibration curve of interval forecasts: for each nominal level the share inside, with its Wilson interval. */
export function calibrationSvg({ curve, highlight = null }) {
  let svg = frame({ xTitle: 'nominal level of the central interval', yTitle: 'share of observed values inside it' });
  const up = [], down = [];
  for (const r of curve) { up.push(`${f1(sx(r.level))} ${f1(sy(r.hi))}`); down.push(`${f1(sx(r.level))} ${f1(sy(r.lo))}`); }
  svg += `<path class="band" d="M${up.join('L')}L${down.reverse().join('L')}Z"/>`;
  svg += `<path class="curve" d="M${curve.map((r) => `${f1(sx(r.level))} ${f1(sy(r.observed))}`).join('L')}"/>`;
  svg += curve.map((r) => `<circle class="${highlight !== null && r.level === highlight ? 'bin hl' : 'bin'}" cx="${f1(sx(r.level))}" cy="${f1(sy(r.observed))}" r="${highlight !== null && r.level === highlight ? 5 : 3.2}"><title>${esc(`nominal ${pct(r.level)}, inside ${pct(r.observed)} (${r.k} of ${r.n})`)}</title></circle>`).join('');
  return { svg, points: curve.length };
}

/**
 * A strip of bars over [0, 1]: the spread of the forecasts, or of the probability integral transform. `expected` draws a dashed
 * line and `bandLo`, `bandHi` a band round it (all counts). Returns { svg, bars }.
 */
export function histogramSvg({ counts, expected = null, bandLo = null, bandHi = null, xTitle }) {
  const h = HIST_H, plotH = h - HM.t - HM.b;
  let top = Math.max(1, ...counts);
  if (expected !== null) top = Math.max(top, expected);
  if (bandHi !== null) top = Math.max(top, bandHi);
  top *= 1.05;
  const y = (v) => HM.t + plotH - (Math.min(v, top) / top) * plotH;
  let svg = '';
  for (const t of ticks(0, top)) svg += `<line class="grid" x1="${M.l}" x2="${M.l + SIZE}" y1="${f1(y(t))}" y2="${f1(y(t))}"/><text x="${M.l - 6}" y="${f1(y(t) + 4)}" text-anchor="end">${esc(num(t))}</text>`;
  if (bandLo !== null && bandHi !== null) svg += `<rect class="band" x="${M.l}" y="${f1(y(bandHi))}" width="${SIZE}" height="${f1(y(bandLo) - y(bandHi))}"/>`;
  const bw = SIZE / counts.length;
  svg += counts.map((c, i) => `<rect class="bar" x="${f1(M.l + i * bw + 1)}" y="${f1(y(c))}" width="${f1(Math.max(0, bw - 2))}" height="${f1(HM.t + plotH - y(c))}"><title>${esc(`${num(i / counts.length)} to ${num((i + 1) / counts.length)}: ${c}`)}</title></rect>`).join('');
  if (expected !== null) svg += `<line class="expect" x1="${M.l}" x2="${M.l + SIZE}" y1="${f1(y(expected))}" y2="${f1(y(expected))}"/>`;
  svg += `<line class="axis" x1="${M.l}" x2="${M.l + SIZE}" y1="${HM.t + plotH}" y2="${HM.t + plotH}"/><line class="axis" x1="${M.l}" x2="${M.l}" y1="${HM.t}" y2="${HM.t + plotH}"/>`;
  for (const t of [0, 0.2, 0.4, 0.6, 0.8, 1]) svg += `<text x="${f1(sx(t))}" y="${HM.t + plotH + 14}" text-anchor="middle">${esc(num(t))}</text>`;
  svg += `<text class="big" x="${f1(M.l + SIZE / 2)}" y="${h - 4}" text-anchor="middle">${esc(xTitle)}</text>`;
  return { svg, bars: counts.length, height: h };
}
