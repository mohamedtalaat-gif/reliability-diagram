/*
 * Makes the two demo files, demo/probability.json and demo/interval.json, from a fixed seed. Nothing in them is measured or
 * belongs to anyone: the forecasts and the outcomes are drawn here, so that the page has something to check.
 *
 *   node scripts/make-demo.mjs          writes both files
 *   import { makeProbability, makeInterval } from './make-demo.mjs'   returns the documents
 */
import { writeFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { rng } from '../src/core.js';

export const SEED = 20261211;
const round = (v, d) => Number(v.toFixed(d));

/**
 * A classifier that is too sure of itself: the true chance of the event is a smoothed version of the forecast, so that forecasts
 * near 0 and 1 are too extreme. Three batches; the third was made with a forecast that is right.
 */
export function makeProbability() {
  const r = rng(SEED);
  const logit = (p) => Math.log(p / (1 - p));
  const expit = (z) => 1 / (1 + Math.exp(-z));
  const forecast = [], outcome = [], values = [];
  const batches = [['batch A', 520, 0.55], ['batch B', 480, 0.7], ['batch C', 500, 1]];
  for (const [name, n, shrink] of batches) {
    for (let i = 0; i < n; i++) {
      // a latent score with a skewed spread, then the forecast the model states and the chance that is really behind it
      const score = (r() + r() + r() - 1.5) * 3.4 + 0.2;
      const stated = Math.min(0.999, Math.max(0.001, expit(score)));
      const truth = expit(score * shrink);
      forecast.push(round(stated, 4));
      outcome.push(r() < truth ? 1 : 0);
      values.push(name);
    }
  }
  void logit;
  return { kind: 'probability', title: 'A synthetic classifier that is too sure of itself', event: 'the positive class', forecast, outcome, group: { label: 'batch', values } };
}

/**
 * A committee of models: each point has a mean and a standard deviation, and the observed value falls further from the mean than
 * the standard deviation says, by a factor that differs a little between four rounds.
 */
export function makeInterval() {
  const r = rng(SEED + 1);
  const gauss = () => Math.sqrt(-2 * Math.log(1 - r())) * Math.cos(2 * Math.PI * r());
  const mean = [], sd = [], observed = [], values = [];
  const rounds = [['round 1', 70, 1.7], ['round 2', 90, 1.5], ['round 3', 120, 1.45], ['round 4', 140, 1.55]];
  for (const [name, n, factor] of rounds) {
    for (let i = 0; i < n; i++) {
      const m = -1.2 + 1.1 * gauss();
      const s = 0.18 + 0.5 * r() * r();
      mean.push(round(m, 3)); sd.push(round(s, 3));
      observed.push(round(m + factor * s * gauss(), 3));
      values.push(name);
    }
  }
  return { kind: 'interval', title: 'Synthetic committee, intervals that are too narrow', unit: 'log units', mean, sd, observed, group: { label: 'round', values } };
}

const asFile = (doc) => `${JSON.stringify(doc)}\n`;
export const demoFiles = () => ({ 'probability.json': asFile(makeProbability()), 'interval.json': asFile(makeInterval()) });

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  for (const [name, text] of Object.entries(demoFiles())) {
    writeFileSync(new URL(`../demo/${name}`, import.meta.url), text);
    console.log(`${name}: ${text.length} bytes`);
  }
}
