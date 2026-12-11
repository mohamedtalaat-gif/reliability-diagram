/*!
 * reliability-diagram: checks forecasts against what happened. A file of probability forecasts and outcomes gets a reliability
 * diagram (isotonic, so no bin size is chosen), an exact split of the Brier score and a test of calibration; a file of normal
 * forecasts (mean and standard deviation) and observed values gets a calibration curve, coverage with its interval, the
 * probability integral transform, scores, the spread-error correlation and a leave-one-group-out conformal correction. Every
 * number is computed from the file; nothing is fitted or predicted here. The calculation is in core.js, the drawing in draw.js.
 * No dependencies. MIT licence.
 */
import { validateReliability, buildData, corp, binned, forecastHistogram, logScore, bandRunner, coverage, coverageCurve, pit, intervalScores, spreadErrorRunner, leaveOneGroupOut, provenance, verdictProbability, verdictCoverage, describeChart, formatNumber, BIN_MODES, COVERAGE_LEVELS, DEFAULTS, LIMITS } from './core.js';
import { W, H, HIST_H, esc, num, pct, probabilitySvg, calibrationSvg, histogramSvg } from './draw.js';

const REPS = [100, 200, 500, 1000, 2000, 5000];
const LEVELS = [0.5, 0.8, 0.9, 0.95, 0.99];
const SLICE_MS = 25;

const CSS = `
[hidden] { display: none !important; }
:host { display: block; font-family: var(--rd-font, system-ui, sans-serif); color: var(--rd-text, #e1e8f2); --_ac: var(--rd-accent, #6c97ff); --_pt: var(--rd-point, #e8cf5a); --_in: var(--rd-inside, #4cc38a); --_out: var(--rd-outside, #ff7070); }
:host([theme='light']) { color: var(--rd-text, #0e1726); --_ac: var(--rd-accent, #2c54c9); --_pt: var(--rd-point, #8f7a10); --_in: var(--rd-inside, #1a8a55); --_out: var(--rd-outside, #c0392b); }
.card { border: 1px solid var(--rd-rule, #2b3d57); border-radius: 8px; background: var(--rd-bg, #162234); padding: 1rem 1.1rem 0.9rem; }
:host([theme='light']) .card { border-color: var(--rd-rule, #cdd6e3); background: var(--rd-bg, #ffffff); }
header { display: flex; flex-wrap: wrap; align-items: baseline; gap: 0.2rem 1rem; margin-bottom: 0.5rem; }
h3 { margin: 0; font-size: 1.1rem; font-weight: 600; } h4 { margin: 0.9rem 0 0.2rem; font-size: 0.95rem; font-weight: 600; }
.sub, .note, .hint { color: var(--rd-muted, #93a3ba); font-size: 0.85rem; }
:host([theme='light']) .sub, :host([theme='light']) .note, :host([theme='light']) .hint { color: var(--rd-muted, #51627b); }
select, button, input { font: inherit; color: inherit; }
select, input[type=number] { background: transparent; border: 1px solid var(--rd-rule, #2b3d57); border-radius: 5px; padding: 0.2rem 0.4rem; max-width: 100%; min-width: 0; }
input[type=number] { width: 5.5rem; }
select option { color: #0e1726; }
.ctl { display: flex; flex-wrap: wrap; align-items: center; gap: 0.5rem 0.9rem; margin: 0.2rem 0 0.5rem; font-size: 0.9rem; }
.btn { background: transparent; border: 1px solid var(--rd-rule, #2b3d57); border-radius: 5px; padding: 0.15rem 0.7rem; cursor: pointer; }
.btn:focus-visible, select:focus-visible, input:focus-visible { outline: 2px solid var(--_ac); outline-offset: 2px; }
.btn:disabled { opacity: 0.45; cursor: default; }
progress { width: 7rem; height: 0.6rem; accent-color: var(--_ac); }
.chart { overflow-x: auto; } .chart:focus-visible { outline: 2px solid var(--_ac); outline-offset: 2px; }
svg { display: block; width: 100%; min-width: 300px; height: auto; max-width: 560px; }
svg text { font-family: inherit; font-size: 11.5px; fill: var(--rd-muted, #93a3ba); }
:host([theme='light']) svg text { fill: var(--rd-muted, #51627b); }
svg text.big { font-size: 12px; fill: var(--rd-text, #e1e8f2); }
:host([theme='light']) svg text.big { fill: var(--rd-text, #0e1726); }
.grid { stroke: var(--rd-rule, #2b3d57); stroke-opacity: 0.55; } .axis { stroke: var(--rd-muted, #93a3ba); }
.diag { stroke: var(--rd-muted, #93a3ba); stroke-dasharray: 5 4; stroke-opacity: 0.9; }
.band { fill: var(--_ac); fill-opacity: 0.18; stroke: none; }
.curve { fill: none; stroke: var(--_ac); stroke-width: 2.2; stroke-linejoin: round; }
.dots { fill: none; stroke: var(--_ac); stroke-width: 5; stroke-linecap: round; }
.whisk { fill: none; stroke: var(--_pt); stroke-width: 1.4; }
.bin { fill: var(--_pt); stroke: none; } .bin.hl { stroke: var(--rd-text, #e1e8f2); stroke-width: 1.6; }
:host([theme='light']) .bin.hl { stroke: var(--rd-text, #0e1726); }
rect.bar { fill: var(--_ac); fill-opacity: 0.6; }
.expect { stroke: var(--rd-text, #e1e8f2); stroke-dasharray: 4 3; stroke-opacity: 0.8; }
:host([theme='light']) .expect { stroke: var(--rd-text, #0e1726); }
.legend { display: flex; flex-wrap: wrap; gap: 0.2rem 1rem; font-size: 0.85rem; margin: 0.2rem 0 0.3rem; align-items: center; color: var(--rd-muted, #93a3ba); }
.readout { display: grid; grid-template-columns: repeat(auto-fit, minmax(8.5rem, 1fr)); gap: 0.4rem 1rem; margin: 0.6rem 0 0.3rem; }
.readout div { font-size: 0.85rem; color: var(--rd-muted, #93a3ba); }
:host([theme='light']) .readout div { color: var(--rd-muted, #51627b); }
.readout strong { display: block; font-size: 1.1rem; font-weight: 600; color: var(--rd-text, #e1e8f2); font-variant-numeric: tabular-nums; }
:host([theme='light']) .readout strong { color: var(--rd-text, #0e1726); }
.verdict { margin: 0.5rem 0; font-size: 0.92rem; }
details { margin-top: 0.6rem; font-size: 0.85rem; } summary { cursor: pointer; color: var(--rd-muted, #93a3ba); }
table { border-collapse: collapse; margin-top: 0.4rem; font-variant-numeric: tabular-nums; }
th, td { padding: 0.15rem 0.9rem 0.15rem 0; text-align: right; } th:first-child, td:first-child { text-align: left; }
tr.cur td { color: var(--rd-text, #e1e8f2); font-weight: 600; }
.tbl { overflow-x: auto; max-height: 20rem; overflow-y: auto; }
.note { margin: 0.7rem 0 0; } .err { color: var(--_out); font-size: 0.9rem; } .warn { color: var(--rd-muted, #93a3ba); font-size: 0.85rem; }
pre.rec { margin: 0.4rem 0 0; font-size: 0.78rem; white-space: pre-wrap; overflow-wrap: anywhere; color: var(--rd-muted, #93a3ba); }
@media (prefers-reduced-motion: reduce) { * { transition: none !important; } }
`;

class ReliabilityDiagram extends HTMLElement {
  static get observedAttributes() { return ['src', 'group', 'bins', 'mode', 'level', 'reps', 'seed']; }

  constructor() {
    super();
    this.root = this.attachShadow({ mode: 'open' });
    this.doc = null;
    this.data = null;
    this.group = null; // null for all points, else a group number
    this.bins = DEFAULTS.bins;
    this.mode = 'width';
    this.level = DEFAULTS.level;
    this.reps = null; // null: 500 draws for a probability file, 200 resamples for an interval file
    this.seed = DEFAULTS.seed;
    this.error = '';
    this.warnings = [];
    this.attrErrors = [];
    this.built = false;
    this.check = null; // { status: 'running' | 'done' | 'stopped', progress, result, group }
    this.token = 0;
    this._prov = null;
  }

  connectedCallback() {
    this.attrErrors = [];
    const num1 = (name, lo, hi, apply) => {
      const raw = this.getAttribute(name);
      if (raw === null) return;
      const v = Number(raw);
      if (raw.trim() === '' || !Number.isInteger(v) || v < lo || v > hi) this.attrErrors.push(`${name}="${raw}" is not a whole number from ${lo} to ${hi}.`); else apply(v);
    };
    num1('bins', 1, LIMITS.bins, (v) => { this.bins = v; });
    num1('reps', 1, LIMITS.reps, (v) => { this.reps = v; });
    num1('seed', 0, 2 ** 32 - 1, (v) => { this.seed = v; });
    const mode = this.getAttribute('mode');
    if (mode !== null) { if (Object.hasOwn(BIN_MODES, mode)) this.mode = mode; else this.attrErrors.push(`mode="${mode}" is not one of ${Object.keys(BIN_MODES).join(', ')}.`); }
    const level = this.getAttribute('level');
    if (level !== null) { if (LEVELS.includes(Number(level))) this.level = Number(level); else this.attrErrors.push(`level="${level}" is not one of ${LEVELS.join(', ')}.`); }
    this.build();
    this.update();
    if (this.getAttribute('src')) this.loadSrc(this.getAttribute('src'));
  }

  disconnectedCallback() { this.stopCheck(); }

  attributeChangedCallback(name, _old, value) {
    if (!this.built || value === null) return;
    if (name === 'src') return this.loadSrc(value);
    this.attrErrors = this.attrErrors.filter((m) => !m.startsWith(`${name}=`));
    try { this.set({ [name]: name === 'mode' || name === 'group' ? value : Number(value) }); } catch (e) {
      this.attrErrors.push(`${name}="${value}": ${e.message}`);
      this.update();
    }
  }

  async loadSrc(src) {
    try {
      const res = await fetch(src);
      if (!res.ok) throw new Error(`${src} answered ${res.status}`);
      this.setData(await res.json());
    } catch (e) {
      this.error = `The forecasts could not be loaded: ${e.message}`;
      this.update();
    }
  }

  /** Give the component a document (see validateReliability in core.js for the format). A document with problems is refused whole. */
  setData(doc) {
    this.stopCheck();
    this.check = null;
    this._prov = null;
    const v = validateReliability(doc);
    this.warnings = v.warnings;
    this.group = null;
    if (!v.ok) {
      this.doc = null; this.data = null;
      this.error = `The file has problems and was not drawn: ${v.errors.slice(0, 3).join('; ')}${v.errors.length > 3 ? `; and ${v.errors.length - 3} more` : ''}`;
    } else {
      this.error = '';
      this.doc = v.doc;
      this.data = buildData(v.doc);
      const g = this.getAttribute('group');
      if (g !== null) {
        const at = this.data.groups ? this.data.groups.names.indexOf(g) : -1;
        if (at >= 0) this.group = at; else this.attrErrors.push(`group="${g}" is not a group of the file; all points are shown.`);
      }
    }
    this.build();
    this.update();
    if (this.data) this.runCheck();
  }

  /** Change what is shown from script: { group (a name or null), bins, mode, level, reps, seed }. Every value is checked first; one invalid value refuses the whole call with a RangeError and changes nothing. */
  set(values = {}) {
    if (values === null || typeof values !== 'object' || Array.isArray(values)) throw new RangeError('set() takes an object');
    const next = {};
    let rerun = false;
    for (const [k, v] of Object.entries(values)) {
      if (k === 'group') {
        if (v === null || v === 'all') next.group = null;
        else {
          const at = this.data && this.data.groups ? this.data.groups.names.indexOf(v) : -1;
          if (at < 0) throw new RangeError(`group ${JSON.stringify(v)} is not a group of the file`);
          next.group = at;
        }
        rerun = true;
      } else if (k === 'bins') {
        if (!Number.isInteger(v) || v < 1 || v > LIMITS.bins) throw new RangeError(`bins must be a whole number from 1 to ${LIMITS.bins}`);
        next.bins = v;
      } else if (k === 'mode') {
        if (!Object.hasOwn(BIN_MODES, v)) throw new RangeError(`mode must be one of ${Object.keys(BIN_MODES).join(', ')}`);
        next.mode = v;
      } else if (k === 'level') {
        if (!LEVELS.includes(v)) throw new RangeError(`level must be one of ${LEVELS.join(', ')}`);
        next.level = v;
      } else if (k === 'reps') {
        if (!Number.isInteger(v) || v < 1 || v > LIMITS.reps) throw new RangeError(`reps must be a whole number from 1 to ${LIMITS.reps}`);
        next.reps = v; rerun = true;
      } else if (k === 'seed') {
        if (!Number.isInteger(v) || v < 0 || v > 2 ** 32 - 1) throw new RangeError('seed must be a whole number from 0 to 4294967295');
        next.seed = v; rerun = true;
      } else throw new RangeError(`unknown setting "${k}"`);
    }
    Object.assign(this, next);
    this.update();
    if (rerun && this.data) this.runCheck();
  }

  record() {
    if (!this.doc) return null;
    if (!this._prov) this._prov = provenance(this.doc);
    return this._prov;
  }

  getState() {
    return {
      kind: this.data ? this.data.kind : null, group: this.groupName(), bins: this.bins, mode: this.mode, level: this.level, reps: this.effReps(), seed: this.seed,
      summary: this.summary(), check: this.getCheck(), warnings: this.warnings, provenance: this.record(),
    };
  }

  effReps() { return this.reps !== null ? this.reps : this.data && this.data.kind === 'interval' ? DEFAULTS.bootstrap : DEFAULTS.reps; }

  groupName() { return this.group === null || !this.data || !this.data.groups ? null : this.data.groups.names[this.group]; }

  // ---- the slow checks, in slices --------------------------------------------------------------------------------------

  /** Start (or restart) the resampling of the shown group: the test of calibration and band for probabilities, the spread-error bootstrap for intervals. */
  runCheck() {
    if (!this.data) return;
    this.stopCheck(true);
    const token = ++this.token;
    const opts = { group: this.group, reps: this.effReps(), seed: this.seed };
    let runner;
    try {
      runner = this.data.kind === 'probability' ? bandRunner(this.data, opts) : spreadErrorRunner(this.data, opts);
    } catch (e) {
      this.check = { status: 'stopped', progress: { done: 0, total: 0 }, result: null, group: this.group, error: e.message };
      this.update();
      return;
    }
    this.check = { status: 'running', progress: runner.progress(), result: null, group: this.group };
    this.update();
    const tick = () => {
      if (token !== this.token) return;
      const t0 = performance.now();
      while (!runner.done && performance.now() - t0 < SLICE_MS) runner.step(1);
      if (runner.done) {
        this.check = { status: 'done', progress: runner.progress(), result: runner.result(), group: this.group };
        this.update();
        this.dispatchEvent(new CustomEvent('reliability-diagram-check', { detail: this.getCheck() }));
      } else {
        this.check = { status: 'running', progress: runner.progress(), result: null, group: this.group };
        this.drawCheckState();
        setTimeout(tick, 0);
      }
    };
    setTimeout(tick, 0);
  }

  /** Stop a check that is running. What was done is not kept. */
  stopCheck(silent = false) {
    this.token++;
    if (this.check && this.check.status === 'running') { this.check = { ...this.check, status: 'stopped', result: null }; if (!silent && this.built) this.update(); }
  }

  /** The state of the check: { status, progress, result, group } or null. */
  getCheck() {
    if (!this.check) return null;
    return { status: this.check.status, progress: this.check.progress, result: this.check.result, group: this.check.group === null || !this.data.groups ? null : this.data.groups.names[this.check.group] };
  }

  // ---- numbers -----------------------------------------------------------------------------------------------------------

  summary() {
    if (!this.data) return null;
    const d = this.data, g = this.group;
    if (d.kind === 'probability') {
      const c = corp(d, g), b = binned(d, { mode: this.mode, bins: this.bins, group: g }), ls = logScore(d, g);
      return { n: c.n, base: c.base, brier: c.brier, mcb: c.mcb, dsc: c.dsc, unc: c.unc, logScore: ls.mean, certainWrong: ls.certainWrong, ece: b.ece, mce: b.mce };
    }
    const sc = intervalScores(d, g);
    return { ...sc, coverage: LEVELS.map((L) => coverage(d, L, { group: g })) };
  }

  // ---- building and drawing ------------------------------------------------------------------------------------------------

  build() {
    this.built = true;
    const title = this.doc && this.doc.title ? this.doc.title : 'Reliability of forecasts';
    const kind = this.data ? this.data.kind : null;
    const groups = this.data && this.data.groups ? this.data.groups : null;
    this.root.innerHTML = `<style>${CSS}</style>
      <div class="card">
        <header><h3>${esc(title)}</h3><span class="sub" data-sub></span></header>
        <div class="err" role="alert" data-err></div>
        <div class="warn" data-warn></div>
        <div class="ctl" data-controls>
          ${groups ? `<label>${esc(groups.label || 'Group')} <select data-group aria-label="Group of forecasts shown"><option value="all">all</option>${groups.names.map((n, i) => `<option value="${i}">${esc(n)} (${groups.sizes[i]})</option>`).join('')}</select></label>` : ''}
          ${kind === 'probability' ? `<label>Bins <select data-mode aria-label="How the bins are made">${Object.entries(BIN_MODES).map(([k, v]) => `<option value="${k}">${esc(v)}</option>`).join('')}</select></label><label><input type="number" data-bins min="1" max="${LIMITS.bins}" step="1" aria-label="Number of bins"> bins</label>` : ''}
          ${kind === 'interval' ? `<label>Level <select data-level aria-label="Nominal level of the central interval">${LEVELS.map((L) => `<option value="${L}">${L * 100}%</option>`).join('')}</select></label>` : ''}
          <label>Draws <select data-reps aria-label="Number of resamples">${REPS.map((r) => `<option value="${r}">${r}</option>`).join('')}</select></label>
          <label>Seed <input type="number" data-seed min="0" max="4294967295" step="1" aria-label="Seed of the resampling"></label>
          <button type="button" class="btn" data-run>Run again</button>
          <button type="button" class="btn" data-stop>Stop</button>
          <progress data-progress max="1" value="0" aria-label="Progress of the resampling"></progress>
          <span class="hint" data-checkstate aria-live="polite"></span>
        </div>
        <div class="legend" data-legend></div>
        <div class="chart" data-c="a"><svg viewBox="0 0 ${W} ${H}" role="img"></svg></div>
        <div class="chart" data-c="b"><svg viewBox="0 0 ${W} ${HIST_H}" role="img"></svg></div>
        <div class="readout" data-readout></div>
        <p class="verdict" aria-live="polite" data-verdict></p>
        <details data-tabled><summary data-tablesum>The numbers behind the picture</summary><div class="tbl" data-tbl></div></details>
        <details data-recd><summary>Record of what is shown</summary><pre class="rec" data-rec></pre></details>
        <p class="note" data-note></p>
      </div>`;
    const $ = (q) => this.root.querySelector(q);
    this.svgA = $('[data-c=a] svg'); this.svgB = $('[data-c=b] svg');
    const on = (q, ev, fn) => { const el = $(q); if (el) el.addEventListener(ev, fn); };
    const guarded = (fn) => (e) => { try { fn(e); } catch (err) { this.attrErrors.push(err.message); this.update(); } };
    on('[data-group]', 'change', guarded((e) => this.set({ group: e.target.value === 'all' ? null : this.data.groups.names[Number(e.target.value)] })));
    on('[data-mode]', 'change', guarded((e) => this.set({ mode: e.target.value })));
    on('[data-bins]', 'change', guarded((e) => { const v = Number(e.target.value); if (!Number.isInteger(v) || v < 1 || v > LIMITS.bins) { e.target.value = String(this.bins); throw new RangeError(`bins must be a whole number from 1 to ${LIMITS.bins}`); } this.set({ bins: v }); }));
    on('[data-level]', 'change', guarded((e) => this.set({ level: Number(e.target.value) })));
    on('[data-reps]', 'change', guarded((e) => this.set({ reps: Number(e.target.value) })));
    on('[data-seed]', 'change', guarded((e) => { const v = Number(e.target.value); if (e.target.value.trim() === '' || !Number.isInteger(v) || v < 0 || v > 2 ** 32 - 1) { e.target.value = String(this.seed); throw new RangeError('seed must be a whole number from 0 to 4294967295'); } this.set({ seed: v }); }));
    on('[data-run]', 'click', () => this.runCheck());
    on('[data-stop]', 'click', () => this.stopCheck());
    on('[data-recd]', 'toggle', () => this.drawRecord());
  }

  update() {
    if (!this.built) return;
    const $ = (q) => this.root.querySelector(q);
    const errs = [this.error, ...this.attrErrors].filter(Boolean);
    $('[data-err]').innerHTML = errs.map(esc).join('<br>');
    $('[data-warn]').textContent = this.warnings.join(' ');
    const has = !!this.data;
    for (const el of this.root.querySelectorAll('.ctl, .legend, .chart, .readout, details')) el.hidden = !has;
    $('[data-sub]').textContent = has ? `${this.data.n} forecasts, ${this.data.kind === 'probability' ? `probabilities${this.doc.event ? ` of ${this.doc.event}` : ''}` : `normal forecasts${this.doc.unit ? `, values in ${this.doc.unit}` : ''}`}` : '';
    if (!has) { $('[data-verdict]').textContent = ''; $('[data-note]').textContent = ''; return; }
    const sel = (q, v) => { const el = $(q); if (el) el.value = String(v); };
    sel('[data-group]', this.group === null ? 'all' : this.group); sel('[data-mode]', this.mode); sel('[data-bins]', this.bins); sel('[data-level]', this.level); sel('[data-reps]', this.effReps()); sel('[data-seed]', this.seed);
    const bins = $('[data-bins]'); if (bins) bins.disabled = false;
    this.drawCheckState();
    if (this.data.kind === 'probability') this.drawProbability(); else this.drawInterval();
    this.drawRecord();
    this.dispatchEvent(new CustomEvent('reliability-diagram-change', { detail: { kind: this.data.kind, group: this.groupName(), bins: this.bins, mode: this.mode, level: this.level, reps: this.effReps(), seed: this.seed } }));
  }

  drawCheckState() {
    const $ = (q) => this.root.querySelector(q);
    if (!$('[data-progress]')) return;
    const c = this.check;
    const prog = $('[data-progress]');
    prog.max = String(c && c.progress.total ? c.progress.total : 1);
    prog.value = String(c ? c.progress.done : 0);
    $('[data-stop]').disabled = !(c && c.status === 'running');
    $('[data-checkstate]').textContent = !c ? '' : c.status === 'running' ? `${c.progress.done} of ${c.progress.total}` : c.status === 'done' ? `${c.progress.total} draws done` : c.error ? c.error : 'stopped; nothing is shown from it';
  }

  drawProbability() {
    const $ = (q) => this.root.querySelector(q);
    const d = this.data, g = this.group;
    const curve = corp(d, g), bins = binned(d, { mode: this.mode, bins: this.bins, group: g }), hist = forecastHistogram(d, 20, g);
    const run = this.check && this.check.status === 'done' && this.check.group === g ? this.check.result : null;
    const out = probabilitySvg({ curve, bins, band: run, event: this.doc.event });
    this.svgA.innerHTML = out.svg;
    this.svgA.setAttribute('aria-label', describeChart({ kind: 'probability', n: curve.n, group: g, groupName: this.groupName() }));
    this.svgB.innerHTML = histogramSvg({ counts: hist.counts, xTitle: 'forecast probability (how many forecasts fall in each 5% step)' }).svg;
    this.svgB.setAttribute('aria-label', `Number of forecasts in each 5 percent step of the forecast probability, ${curve.n} in all`);
    $('[data-legend]').innerHTML = `<span>solid line: isotonic recalibration of the outcomes on the forecasts</span><span>dashed line: perfect calibration</span>${run ? `<span>shaded: middle ${Number((run.band * 100).toPrecision(3))}% of ${run.reps} draws that assume the forecasts are right</span>` : ''}<span>dots with bars: bins, with the Wilson interval of each</span>`;
    const s = this.summary();
    const card = (label, v) => `<div>${esc(label)}<strong>${esc(v)}</strong></div>`;
    $('[data-readout]').innerHTML = [
      card('forecasts', String(s.n)), card('event rate', pct(s.base)), card('Brier score', formatNumber(s.brier, 4)),
      card('miscalibration (MCB)', formatNumber(s.mcb, 3)), card('discrimination (DSC)', formatNumber(s.dsc, 3)), card('uncertainty (UNC)', formatNumber(s.unc, 3)),
      card('log score', s.logScore === null ? `n/a (${s.certainWrong} certain and wrong)` : formatNumber(s.logScore, 4)),
      card('expected calibration error', formatNumber(s.ece, 3)), card('largest bin gap', formatNumber(s.mce, 3)),
      card('p of the calibration test', run ? formatNumber(run.pValue, 2) : this.check && this.check.status === 'running' ? 'running' : 'n/a'),
    ].join('');
    $('[data-verdict]').textContent = verdictProbability({ test: run, n: s.n });
    $('[data-tablesum]').textContent = `The bins (${BIN_MODES[this.mode]}, ${bins.rows.length} with forecasts)`;
    const f = (v) => esc(num(v));
    $('[data-tbl]').innerHTML = `<table><thead><tr><th>forecasts from</th><th>to</th><th>n</th><th>mean forecast</th><th>observed</th><th>events</th><th>${esc(pct(bins.confidence))} interval</th></tr></thead><tbody>${bins.rows.map((r) => `<tr><td>${f(r.lo)}</td><td>${f(r.hi)}</td><td>${r.n}</td><td>${f(r.meanForecast)}</td><td>${f(r.observed)}</td><td>${r.events}</td><td>${f(r.wilsonLo)} to ${f(r.wilsonHi)}</td></tr>`).join('')}</tbody></table>`;
    $('[data-note]').textContent = 'The page checks the forecasts against the outcomes of the file. A p-value above 0.05 does not show that the forecasts are calibrated, and the band is pointwise: it does not say that the whole curve will lie inside it. The miscalibration and discrimination are parts of the Brier score and say nothing about other scores.';
  }

  drawInterval() {
    const $ = (q) => this.root.querySelector(q);
    const d = this.data, g = this.group;
    const curve = coverageCurve(d, { group: g });
    this.svgA.innerHTML = calibrationSvg({ curve, highlight: this.level }).svg;
    this.svgA.setAttribute('aria-label', describeChart({ kind: 'interval', n: d.groups && g !== null ? d.groups.sizes[g] : d.n, group: g, groupName: this.groupName() }));
    const p = pit(d, { bins: 10, group: g });
    this.svgB.innerHTML = histogramSvg({ counts: p.counts, expected: p.expected, bandLo: p.bandLo, bandHi: p.bandHi, xTitle: 'probability integral transform (flat when the forecast is calibrated)' }).svg;
    this.svgB.setAttribute('aria-label', 'Histogram of the probability integral transform of the observed values; the dashed line is the count a calibrated forecast gives in each bin');
    $('[data-legend]').innerHTML = '<span>solid line: share of observed values inside the central interval, at each nominal level</span><span>dashed line: perfect calibration</span><span>shaded: Wilson interval of each share</span>';
    const s = this.summary();
    const at = s.coverage.find((c) => c.level === this.level);
    const card = (label, v) => `<div>${esc(label)}<strong>${esc(v)}</strong></div>`;
    const sp = this.check && this.check.status === 'done' && this.check.group === g ? this.check.result : null;
    $('[data-readout]').innerHTML = [
      card('forecasts', String(s.n)), card(`inside the ${pct(this.level)} interval`, `${pct(at.observed)} (${at.k} of ${at.n})`), card('Wilson interval of that share', `${pct(at.lo)} to ${pct(at.hi)}`),
      card('mean standardised error', `${formatNumber(s.meanZ, 3)}${s.seZ === null ? '' : ` ± ${formatNumber(s.seZ, 2)}`}`), card('rms standardised error', formatNumber(s.rmsZ, 3)),
      card('mean stated sd', formatNumber(s.meanSd, 3)), card('mean absolute error', formatNumber(s.meanAbsError, 3)), card('mean CRPS', formatNumber(s.crps, 3)),
      card('spread against error (Spearman)', sp ? (sp.rho === null ? 'n/a' : `${formatNumber(sp.rho, 3)} (${formatNumber(sp.lo, 2)} to ${formatNumber(sp.hi, 2)})`) : this.check && this.check.status === 'running' ? 'running' : 'n/a'),
    ].join('');
    $('[data-verdict]').textContent = verdictCoverage(at);
    const f = (v) => esc(pct(v));
    let rows = `<table><thead><tr><th>nominal level</th><th>inside</th><th>n</th><th>share</th><th>${esc(pct(DEFAULTS.confidence))} interval</th></tr></thead><tbody>${s.coverage.map((c) => `<tr${c.level === this.level ? ' class="cur"' : ''}><td>${f(c.level)}</td><td>${c.k}</td><td>${c.n}</td><td>${f(c.observed)}</td><td>${f(c.lo)} to ${f(c.hi)}</td></tr>`).join('')}</tbody></table>`;
    if (d.groups && d.groups.names.length >= 2) {
      const lo = leaveOneGroupOut(d, this.level);
      rows += `<p class="hint">Leave-one-group-out correction at ${esc(pct(this.level))}: each group's interval is widened or narrowed by the quantile of the standardised errors of the other groups only. The correction repairs a spread that is wrong the same way everywhere; it does not repair a group that behaves differently from the others.</p><table><thead><tr><th>group</th><th>n</th><th>factor on sd after</th><th>normal factor (z) before</th><th>inside after</th><th>${esc(pct(DEFAULTS.confidence))} interval</th></tr></thead><tbody>${lo.perGroup.map((r) => `<tr${r.group === g ? ' class="cur"' : ''}><td>${esc(r.name)}</td><td>${r.n}</td><td>${esc(num(r.q))}</td><td>${esc(num(r.z))}</td><td>${f(r.observed)}</td><td>${f(r.lo)} to ${f(r.hi)}</td></tr>`).join('')}<tr><td>all</td><td>${lo.pooled.n}</td><td></td><td></td><td>${f(lo.pooled.observed)}</td><td>${f(lo.pooled.lo)} to ${f(lo.pooled.hi)}</td></tr></tbody></table>`;
    }
    $('[data-tablesum]').textContent = 'Coverage at each level and the conformal correction';
    $('[data-tbl]').innerHTML = rows;
    $('[data-note]').textContent = 'The page checks the stated normal intervals against the observed values of the file. Coverage that matches its level is necessary for a good forecast, not sufficient: a forecast with a very wide spread covers well and says little, which is why the spread, the mean absolute error and the CRPS are given with it. A group of few forecasts has a wide interval and little to say.';
  }

  drawRecord() {
    const d = this.root.querySelector('[data-recd]');
    if (!d || !d.open) return;
    const r = this.record();
    this.root.querySelector('[data-rec]').textContent = r ? JSON.stringify(r, null, 1) : '';
  }
}

if (!customElements.get('reliability-diagram')) customElements.define('reliability-diagram', ReliabilityDiagram);
export { ReliabilityDiagram };
